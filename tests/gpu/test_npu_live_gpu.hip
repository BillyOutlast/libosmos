// Live XDNA 2 NPU & 2 MiB THP integration test:
// 1. Verifies host_slots_create(>= 2 MiB) returns 2 MiB-aligned memory backed by AnonHugePages (when host THP allows)
//    with exact OsmosLedger accounting (zero leaks).
// 2. When built with NPU=1 and xclbins are present (OSMOS_TEST_NPU_QWEN), tests npu_open, npu_region, npu_device,
//    async npu_submit + npu_wait, npu_stats, bit-exact repeatability on live XDNA 2, and > 0.9995 correlation vs GPU
//    mm_run on QTYPE_IQ4_NL, with zero ledger leaks.
// 3. When OSMOS_TEST_NPU_E2E=1 (and OSMOS_TEST_NPU_MODEL + OSMOS_TEST_NPU_QWEN are set), runs live end-to-end Q4x
//    prompt prefill verifying 0 differing bits across: repeatability, split-invariance (192 == 130+62 == 37+155,
//    exercising both full 128-token and partial < 128 tail parts), batch-invariance (S=1 == S=2), and zero leaks.
#include <hip/hip_runtime.h>
#include <sys/stat.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/npu_pack.h"
#include "osmos/lfm3/forward.h"
#include "osmos/mem/host_slots.h"
#include "osmos/mem/ledger.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include "osmos/npu/npu.h"
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

static uint32_t rng = 0x12345678u;
static uint32_t nxt() { return rng = rng * 1664525u + 1013904223u; }
static float randf() { return (float) ((nxt() >> 8) & 0xFFFF) / 32768.0f - 1.0f; }

static bool dir_exists(const char* p) {
  struct stat st;
  return p && p[0] && stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

static uint64_t anon_huge_kb_at(void* addr) {
  FILE* f = std::fopen("/proc/self/smaps", "r");
  if (!f) return 0;
  const uintptr_t target = (uintptr_t) addr;
  char line[512];
  bool in_vma = false;
  uint64_t kb = 0;
  while (std::fgets(line, sizeof line, f)) {
    unsigned long long lo = 0, hi = 0;
    if (std::sscanf(line, "%llx-%llx ", &lo, &hi) == 2) {
      in_vma = target >= (uintptr_t) lo && target < (uintptr_t) hi;
    } else if (in_vma && std::strncmp(line, "AnonHugePages:", 14) == 0) {
      unsigned long long v = 0;
      if (std::sscanf(line + 14, "%llu", &v) == 1) kb = (uint64_t) v;
      break;
    }
  }
  std::fclose(f);
  return kb;
}

static bool host_thp_available() {
  FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
  if (!f) return false;
  char buf[128] = "";
  const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
  std::fclose(f);
  buf[n] = '\0';
  return std::strstr(buf, "[never]") == nullptr;
}

static void test_thp_host_slots() {
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);
  const uint64_t bytes = 8ull << 20;
  HostSlots* hs = host_slots_create(l, bytes, true, err);
  CHECK(hs);
  void* base = host_slots_base(hs);
  CHECK(((uintptr_t) base & ((2ull << 20) - 1)) == 0);
  const uint64_t ahp = anon_huge_kb_at(base);
  std::printf("thp host_slots: base=%p bytes=%llu AnonHugePages=%llu kB\n", base,
              (unsigned long long) host_slots_bytes(hs), (unsigned long long) ahp);
  if (host_thp_available()) CHECK(ahp >= 2048);
  CHECK(ledger_taken(l) == host_slots_bytes(hs));
  host_slots_destroy(hs);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
}

static void test_npu_driver_and_kernels(const char* dir) {
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);
  const uint32_t D = 2560, FF = 640, parts = 2;
  Npu* n = npu_open(l, dir, D, FF, parts, err);
  if (!n) {
    std::fprintf(stderr, "npu_open(%s) failed: %s\n", dir, err);
    std::_Exit(1);
  }
  CHECK(npu_has(n, NPU_GATE_UP, QTYPE_IQ3_XXS));
  CHECK(npu_has(n, NPU_GATE_UP, QTYPE_IQ2_S));
  CHECK(npu_has(n, NPU_DOWN, QTYPE_IQ4_NL));

  const QTypeInfo* qi_gu = qtype_info(QTYPE_IQ3_XXS);
  const QTypeInfo* qi_dn = qtype_info(QTYPE_IQ4_NL);
  CHECK(qi_gu && qi_dn);
  const uint64_t w_gu_bytes = (uint64_t) FF * D / qi_gu->values * qi_gu->bytes;
  const uint64_t w_dn_bytes = (uint64_t) D * FF / qi_dn->values * qi_dn->bytes;

  // Allocate weights in 2 MiB THP HostSlots (same path as real expert cache)
  const uint64_t hs_bytes = 8ull << 20;
  HostSlots* hs = host_slots_create(l, hs_bytes, true, err);
  CHECK(hs);
  uint8_t* hbase = (uint8_t*) host_slots_base(hs);
  uint8_t* w_g = hbase;
  uint8_t* w_u = hbase + ((w_gu_bytes + 4095) & ~4095ull);
  uint8_t* w_d = w_u + ((w_gu_bytes + 4095) & ~4095ull);

  // Fill IQ3_XXS gate/up with valid finite scales (f16 ~ 0.01 = 0x211e) and deterministic payloads
  for (uint64_t off = 0; off < w_gu_bytes; off += qi_gu->bytes) {
    const uint16_t d16 = 0x211eu;
    std::memcpy(w_g + off, &d16, 2);
    std::memcpy(w_u + off, &d16, 2);
    for (uint32_t j = 2; j < qi_gu->bytes; j++) {
      w_g[off + j] = (uint8_t) (nxt() >> 24);
      w_u[off + j] = (uint8_t) (nxt() >> 24);
    }
  }
  // Fill IQ4_NL down with valid finite scales (f16 ~ 0.02 = 0x251e) and random nibbles
  for (uint64_t off = 0; off < w_dn_bytes; off += qi_dn->bytes) {
    const uint16_t d16 = (off / qi_dn->bytes) & 1 ? 0x251eu : 0xa51eu;
    std::memcpy(w_d + off, &d16, 2);
    for (uint32_t j = 2; j < qi_dn->bytes; j++) w_d[off + j] = (uint8_t) (nxt() >> 24);
  }
  // Register host region after CPU weight writes so npu_region flushes dirty CPU cachelines
  // (production HostSlots are populated via O_DIRECT DMA, which bypasses CPU caches)
  CHECK(npu_region(n, host_slots_base(hs), host_slots_bytes(hs), err));

  // Device buffers for inputs and outputs
  float *dx_gu = nullptr, *dx_dn = nullptr, *dc0 = nullptr, *dc1 = nullptr, *d_ref = nullptr;
  int32_t *dtok = nullptr, *dovf = nullptr;
  void* dx16 = nullptr;
  const uint64_t out_bytes = (uint64_t) parts * NPU_TOKENS * D * sizeof(float);
  CHECK(ledger_malloc(l, (void**) &dx_gu, (uint64_t) NPU_TOKENS * D * sizeof(float)) == hipSuccess);
  CHECK(ledger_malloc(l, (void**) &dx_dn, (uint64_t) NPU_TOKENS * FF * sizeof(float)) == hipSuccess);
  CHECK(ledger_malloc(l, (void**) &dc0, out_bytes) == hipSuccess);
  CHECK(ledger_malloc(l, (void**) &dc1, out_bytes) == hipSuccess);
  CHECK(ledger_malloc(l, (void**) &d_ref, (uint64_t) NPU_TOKENS * D * sizeof(float)) == hipSuccess);
  CHECK(ledger_malloc(l, (void**) &dtok, (uint64_t) parts * NPU_TOKENS * sizeof(int32_t)) == hipSuccess);
  CHECK(ledger_malloc(l, (void**) &dovf, sizeof(int32_t)) == hipSuccess);
  CHECK(ledger_malloc(l, &dx16, (uint64_t) NPU_TOKENS * FF * sizeof(uint16_t)) == hipSuccess);
  CHECK(npu_device(n, dc0, out_bytes, err) && npu_device(n, dc1, out_bytes, err));

  std::vector<float> hx_gu(NPU_TOKENS * D), hx_dn(NPU_TOKENS * FF);
  for (auto& v : hx_gu) v = randf();
  for (auto& v : hx_dn) v = randf();
  std::vector<int32_t> htok(parts * NPU_TOKENS);
  for (uint32_t p = 0; p < parts; p++)
    for (uint32_t t = 0; t < NPU_TOKENS; t++) htok[p * NPU_TOKENS + t] = (int32_t) t;
  CHECK(hipMemcpy(dx_gu, hx_gu.data(), hx_gu.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dx_dn, hx_dn.data(), hx_dn.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(dtok, htok.data(), htok.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(dovf, 0, sizeof(int32_t)) == hipSuccess);

  // 1) IQ3_XXS gate+up via async npu_submit + npu_wait: check repeatability (0 differing bits)
  CHECK(npu_pack_a(dx_gu, D, dtok, parts, (uint8_t*) npu_a(n), nullptr) && hipDeviceSynchronize() == hipSuccess);
  const void* wg_arr[2] = {w_g, w_g};
  const void* wu_arr[2] = {w_u, w_u};
  void* c0_gu[2] = {dc0, dc0 + NPU_TOKENS * FF};
  void* c1_gu[2] = {dc1, dc1 + NPU_TOKENS * FF};
  CHECK(npu_submit(n, NPU_GATE_UP, QTYPE_IQ3_XXS, parts, wg_arr, wu_arr, w_gu_bytes, c0_gu, c1_gu, err));
  CHECK(npu_wait(n, err));
  std::vector<uint32_t> gu_a(parts * NPU_TOKENS * FF), gu_b(parts * NPU_TOKENS * FF);
  CHECK(hipMemcpy(gu_a.data(), dc0, gu_a.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemset(dc0, 0, out_bytes) == hipSuccess && hipMemset(dc1, 0, out_bytes) == hipSuccess &&
        hipDeviceSynchronize() == hipSuccess);
  CHECK(npu_submit(n, NPU_GATE_UP, QTYPE_IQ3_XXS, parts, wg_arr, wu_arr, w_gu_bytes, c0_gu, c1_gu, err));
  CHECK(npu_wait(n, err));
  CHECK(hipMemcpy(gu_b.data(), dc0, gu_b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  size_t gu_diff = 0;
  for (size_t i = 0; i < gu_a.size(); i++) gu_diff += gu_a[i] != gu_b[i];
  CHECK(gu_diff == 0);
  // Check part 0 == part 1 (identical inputs -> bit-identical outputs)
  for (size_t i = 0; i < NPU_TOKENS * FF; i++) CHECK(gu_a[i] == gu_a[NPU_TOKENS * FF + i]);

  // 2) IQ4_NL down: pack from mm x16, run twice for repeatability AND compare vs GPU mm_run
  CHECK(mm_x16_rows(dx_dn, FF, dtok, NPU_TOKENS, FF, dx16, dovf, nullptr));
  CHECK(npu_pack_a_x16(dx16, FF, dtok, parts, true, (uint8_t*) npu_a(n), nullptr) && hipDeviceSynchronize() == hipSuccess);
  const void* wd_arr[2] = {w_d, w_d};
  void* c0_dn[2] = {dc0, dc0 + NPU_TOKENS * D};
  CHECK(npu_submit(n, NPU_DOWN, QTYPE_IQ4_NL, parts, wd_arr, wd_arr, w_dn_bytes, c0_dn, c0_dn, err));
  CHECK(npu_wait(n, err));
  std::vector<float> dn_a(NPU_TOKENS * D), dn_b(NPU_TOKENS * D), dn_gpu(NPU_TOKENS * D);
  CHECK(hipMemcpy(dn_a.data(), dc0, dn_a.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemset(dc0, 0, out_bytes) == hipSuccess && hipDeviceSynchronize() == hipSuccess);
  CHECK(npu_run(n, NPU_DOWN, QTYPE_IQ4_NL, parts, wd_arr, wd_arr, w_dn_bytes, c0_dn, c0_dn, err));
  CHECK(hipMemcpy(dn_b.data(), dc0, dn_b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(dn_a.data(), dn_b.data(), dn_a.size() * 4) == 0);

  // GPU mm_run reference on the exact same IQ4_NL weights and x16
  CHECK(mm_run(QTYPE_IQ4_NL, w_d, D, FF, dx16, NPU_TOKENS, d_ref, D, nullptr) && hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(dn_gpu.data(), d_ref, dn_gpu.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < dn_a.size(); i++) {
    CHECK(std::isfinite(dn_a[i]) && std::isfinite(dn_gpu[i]));
    dot += (double) dn_a[i] * dn_gpu[i];
    na += (double) dn_a[i] * dn_a[i];
    nb += (double) dn_gpu[i] * dn_gpu[i];
  }
  const double corr = dot / std::sqrt(na * nb);
  const NpuStats st = npu_stats(n);
  std::printf("live npu driver: calls=%llu parts=%llu wait=%.1f ms | IQ3_XXS repeat diff=0 | IQ4_NL vs GPU corr=%.6f\n",
              (unsigned long long) st.calls, (unsigned long long) st.parts, st.wait_us / 1e3, corr);
  CHECK(st.calls == 4 && st.parts == 8);
  CHECK(corr > 0.9995);

  npu_close(n);
  CHECK(ledger_free(l, dx_gu) == hipSuccess && ledger_free(l, dx_dn) == hipSuccess &&
        ledger_free(l, dc0) == hipSuccess && ledger_free(l, dc1) == hipSuccess &&
        ledger_free(l, d_ref) == hipSuccess && ledger_free(l, dtok) == hipSuccess &&
        ledger_free(l, dovf) == hipSuccess && ledger_free(l, dx16) == hipSuccess);
  host_slots_destroy(hs);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
}

static void test_q4x_e2e_determinism(const char* model_path, const char* npu_dir) {
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);
  Gguf* g = gguf_create(model_path, err);
  if (!g) { std::fprintf(stderr, "gguf_create: %s\n", err); std::_Exit(1); }
  Q4xWeights* w = q4x_weights_create(g, nullptr, err);
  if (!w) { std::fprintf(stderr, "q4x_weights_create: %s\n", err); std::_Exit(1); }
  Q4xOptions o = {};
  o.max_ctx = 512, o.max_tokens = 256, o.stream_ngram = true, o.budget = FIT_BUDGET_NOW;
  o.ledger = l, o.npu = npu_dir, o.npu_share = 0.15f, o.kv_tokens = 1024;
  Q4xForward* f = q4x_forward_create_with(w, nullptr, &o, err);
  if (!f) { std::fprintf(stderr, "q4x_forward_create_with: %s\n", err); std::_Exit(1); }

  const uint32_t V = (uint32_t) w->geo.n_vocab;
  const uint32_t N = 192;
  std::vector<int32_t> tokA(N), tokB(96);
  for (uint32_t i = 0; i < N; i++) tokA[i] = (int32_t) ((i * 997 + 42) % (V - 100)) + 10;
  for (uint32_t i = 0; i < 96; i++) tokB[i] = (int32_t) ((i * 577 + 17) % (V - 100)) + 10;

  auto run_split = [&](const std::vector<uint32_t>& chunks) {
    Q4xSeq* s = q4x_seq_create(f, err);
    CHECK(s);
    q4x_forward_reading(f, true);
    uint32_t at = 0, last_row = 0;
    for (uint32_t c : chunks) {
      CHECK(q4x_batch(f, s, tokA.data() + at, c, 0, err));
      at += c, last_row = c - 1;
    }
    q4x_forward_reading(f, false);
    std::vector<uint32_t> out(V);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out.data(), q4x_logits(f) + (size_t) last_row * V, (size_t) V * 4, hipMemcpyDeviceToHost) ==
          hipSuccess);
    q4x_seq_destroy(s);
    return out;
  };

  // 1) Whole 192-token prompt vs repeat
  auto ref = run_split({192});
  auto rep = run_split({192});
  size_t d_rep = 0;
  for (uint32_t i = 0; i < V; i++) d_rep += ref[i] != rep[i];
  CHECK(d_rep == 0);

  // 2) Split invariance: 130 + 62 (chunk 1 has 1 full + 2 tail, chunk 2 is <= 64 tokens!)
  auto sp1 = run_split({130, 62});
  size_t d_sp1 = 0;
  for (uint32_t i = 0; i < V; i++) d_sp1 += ref[i] != sp1[i];
  CHECK(d_sp1 == 0);

  // 3) Split invariance: 37 + 155 (chunk 1 is tiny <= 64, chunk 2 is > 128!)
  auto sp2 = run_split({37, 155});
  size_t d_sp2 = 0;
  for (uint32_t i = 0; i < V; i++) d_sp2 += ref[i] != sp2[i];
  CHECK(d_sp2 == 0);

  // 4) Batch invariance: S=2 (seq A: 192 tokens in 128+64 alongside seq B: 96 tokens in 64+32)
  Q4xSeq* sA = q4x_seq_create(f, err);
  Q4xSeq* sB = q4x_seq_create(f, err);
  CHECK(sA && sB);
  q4x_forward_reading(f, true);
  {
    Q4xSeq* seqs[2] = {sA, sB};
    const uint32_t lens1[2] = {128, 64};
    std::vector<int32_t> batch1;
    batch1.insert(batch1.end(), tokA.begin(), tokA.begin() + 128);
    batch1.insert(batch1.end(), tokB.begin(), tokB.begin() + 64);
    CHECK(q4x_step(f, seqs, lens1, 2, batch1.data(), 0, err));
    const uint32_t lens2[2] = {64, 32};
    std::vector<int32_t> batch2;
    batch2.insert(batch2.end(), tokA.begin() + 128, tokA.begin() + 192);
    batch2.insert(batch2.end(), tokB.begin() + 64, tokB.begin() + 96);
    CHECK(q4x_step(f, seqs, lens2, 2, batch2.data(), 0, err));
  }
  q4x_forward_reading(f, false);
  std::vector<uint32_t> bat(V);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(bat.data(), q4x_logits(f) + (size_t) 63 * V, (size_t) V * 4, hipMemcpyDeviceToHost) == hipSuccess);
  size_t d_bat = 0;
  for (uint32_t i = 0; i < V; i++) d_bat += ref[i] != bat[i];
  CHECK(d_bat == 0);
  q4x_seq_destroy(sA);
  q4x_seq_destroy(sB);

  uint64_t calls = 0, parts = 0, wanted = 0, taken = 0;
  double wait_us = 0;
  q4x_forward_npu_stats(f, &calls, &parts, &wait_us, &wanted, &taken);
  std::printf("q4x e2e live npu: repeat diff=0, split(130+62) diff=0, split(37+155) diff=0, batch(S=2) diff=0 | "
              "calls=%llu parts=%llu taken=%llu wait=%.1f ms\n",
              (unsigned long long) calls, (unsigned long long) parts, (unsigned long long) taken, wait_us / 1e3);
  CHECK(calls > 0 && parts > 0 && taken > 0);

  q4x_forward_destroy(f);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
  q4x_weights_destroy(w);
  gguf_destroy(g);
}

static void test_lfm3_e2e_determinism(const char* model_path, const char* npu_dir) {
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);
  Gguf* g = gguf_create(model_path, err);
  if (!g) { std::fprintf(stderr, "gguf_create: %s\n", err); std::_Exit(1); }
  Lfm3Weights* w = lfm3_weights_create(g, err);
  if (!w) { std::fprintf(stderr, "lfm3_weights_create: %s\n", err); std::_Exit(1); }
  Lfm3Options o = {};
  o.max_tokens = 512, o.max_ctx = 1024, o.logit_rows = 512, o.head = LFM3_HEAD_Q8_0;
  o.ledger = l, o.npu = npu_dir;
  Lfm3Forward* f = lfm3_forward_create(w, &o, err);
  if (!f) { std::fprintf(stderr, "lfm3_forward_create: %s\n", err); std::_Exit(1); }

  const uint32_t V = (uint32_t) w->geo.n_vocab;
  const uint32_t N = 300;  // crosses 256-token slice boundary (1 full + 44 partial)!
  std::vector<int32_t> tokA(N), tokB(140);
  for (uint32_t i = 0; i < N; i++) tokA[i] = (int32_t) ((i * 997 + 42) % (V - 100)) + 10;
  for (uint32_t i = 0; i < 140; i++) tokB[i] = (int32_t) ((i * 577 + 17) % (V - 100)) + 10;

  auto read_row = [&](uint32_t row) {
    KeptView kv;
    lfm3_kept(f, &kv);
    CHECK(kv.logits && row < kv.rows && kv.slot[row] >= 0);
    std::vector<uint32_t> out(V);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out.data(), kv.logits + (size_t) kv.slot[row] * V, (size_t) V * 4, hipMemcpyDeviceToHost) ==
          hipSuccess);
    uint32_t nz = 0;
    for (uint32_t i = 0; i < V; i++) nz += out[i] != 0;
    CHECK(nz > V / 2);  // guard against reading an uncopied zero buffer
    return out;
  };

  auto run_split = [&](const std::vector<uint32_t>& chunks) {
    Lfm3Seq* s = lfm3_seq_create(f, err);
    CHECK(s);
    uint32_t at = 0, last_row = 0;
    for (uint32_t c : chunks) {
      Lfm3Seq* seqs[1] = {s};
      CHECK(lfm3_step_read(f, seqs, &c, 1, tokA.data() + at, err));
      at += c, last_row = c - 1;
    }
    auto out = read_row(last_row);
    lfm3_seq_destroy(s);
    return out;
  };

  auto ref = run_split({300});
  auto rep = run_split({300});
  auto sp1 = run_split({130, 170});
  auto sp2 = run_split({37, 263});
  for (uint32_t i = 0; i < V; i++) CHECK(ref[i] == rep[i] && ref[i] == sp1[i] && ref[i] == sp2[i]);

  // Batch invariance: S=2 (seq A: 300 tokens in 200+100 alongside seq B: 140 tokens in 100+40)
  Lfm3Seq *sA = lfm3_seq_create(f, err), *sB = lfm3_seq_create(f, err);
  CHECK(sA && sB);
  Lfm3Seq* seqs[2] = {sA, sB};
  {
    const uint32_t lens1[2] = {200, 100};
    std::vector<int32_t> b1;
    b1.insert(b1.end(), tokA.begin(), tokA.begin() + 200);
    b1.insert(b1.end(), tokB.begin(), tokB.begin() + 100);
    CHECK(lfm3_step_read(f, seqs, lens1, 2, b1.data(), err));
    const uint32_t lens2[2] = {100, 40};
    std::vector<int32_t> b2;
    b2.insert(b2.end(), tokA.begin() + 200, tokA.begin() + 300);
    b2.insert(b2.end(), tokB.begin() + 100, tokB.begin() + 140);
    CHECK(lfm3_step_read(f, seqs, lens2, 2, b2.data(), err));
  }
  auto bat = read_row(99);
  for (uint32_t i = 0; i < V; i++) CHECK(ref[i] == bat[i]);
  lfm3_seq_destroy(sA);
  lfm3_seq_destroy(sB);

  uint64_t calls = 0, parts = 0;
  double wait_us = 0;
  lfm3_forward_npu_stats(f, &calls, &parts, &wait_us);
  CHECK(calls > 0 && parts > 0);

  // Small max_tokens=128 exercises ROCm suballocated (<2 MiB) dmabuf offsets (off != 0) + cross-max_tokens invariance
  void* bump = nullptr;
  CHECK(hipMalloc(&bump, 65536) == hipSuccess);
  Lfm3Options os = o;
  os.max_tokens = 128, os.logit_rows = 128;
  Lfm3Forward* fs = lfm3_forward_create(w, &os, err);
  if (!fs) { std::fprintf(stderr, "lfm3_forward_create(128): %s\n", err); std::_Exit(1); }
  {
    Lfm3Seq* s = lfm3_seq_create(fs, err);
    CHECK(s);
    const uint32_t chunks[3] = {128, 128, 44};
    uint32_t at = 0;
    for (uint32_t c : chunks) {
      Lfm3Seq* sq[1] = {s};
      CHECK(lfm3_step_read(fs, sq, &c, 1, tokA.data() + at, err));
      at += c;
    }
    KeptView kv;
    lfm3_kept(fs, &kv);
    CHECK(kv.logits && 43 < kv.rows && kv.slot[43] >= 0);
    std::vector<uint32_t> sm(V);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(sm.data(), kv.logits + (size_t) kv.slot[43] * V, (size_t) V * 4, hipMemcpyDeviceToHost) ==
          hipSuccess);
    for (uint32_t i = 0; i < V; i++) CHECK(ref[i] == sm[i]);
    lfm3_seq_destroy(s);
  }
  lfm3_forward_destroy(fs);
  CHECK(hipFree(bump) == hipSuccess);

  std::printf("lfm3 e2e live npu: repeat diff=0, split(130+170) diff=0, split(37+263) diff=0, batch(S=2) diff=0, "
              "suballoc(max=128) diff=0 | calls=%llu parts=%llu wait=%.1f ms\n",
              (unsigned long long) calls, (unsigned long long) parts, wait_us / 1e3);

  lfm3_forward_destroy(f);
  CHECK(ledger_taken(l) == 0);
  ledger_destroy(l);
  lfm3_weights_destroy(w);
  gguf_destroy(g);
}

int main() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n == 0) return std::printf("no GPU: skipped\n"), 77;
  test_thp_host_slots();
  const char* qdir = std::getenv("OSMOS_TEST_NPU_QWEN");
  if (!dir_exists(qdir)) qdir = "/home/sirg/Models/osmos/qwen38-ud-iq3_xxs/npu";
  const char* ldir = std::getenv("OSMOS_TEST_NPU_LFM3");
  if (!dir_exists(ldir)) ldir = "/home/sirg/Models/osmos/osmos1.7b/npu";
  if (!npu_built() || (!dir_exists(qdir) && !dir_exists(ldir))) {
    std::printf("live npu skipped (npu_built=%d)\n", (int) npu_built());
    std::printf("ok\n");
    return 0;
  }
  if (dir_exists(qdir)) {
    test_npu_driver_and_kernels(qdir);
    const char* e2e = std::getenv("OSMOS_TEST_NPU_E2E");
    const char* mpath = std::getenv("OSMOS_TEST_NPU_MODEL");
    if (e2e && e2e[0] == '1' && mpath && mpath[0]) test_q4x_e2e_determinism(mpath, qdir);
  }
  if (dir_exists(ldir)) {
    const char* lm = std::getenv("OSMOS_TEST_NPU_LFM3_MODEL");
    if (!lm || !lm[0]) lm = "/home/sirg/Models/osmos/osmos1.7b/osmos1.7b-Q8_0.gguf";
    struct stat st;
    if (stat(lm, &st) == 0) test_lfm3_e2e_determinism(lm, ldir);
  }
  std::printf("ok\n");
  return 0;
}
