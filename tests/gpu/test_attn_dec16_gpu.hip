// the attention core's G == 16 decode / verify (attn_core_dec16.h: MiniCPM5's shape - 32 heads over 2 KV heads, dim
// 128, the Q8_0 cache paged, the value gate) against an F64 reference on the cache's own dequantized rows, at the
// chunk schedule's edges (128-key chunks to 4,096, 512-key past it); then its bits a token's own: a verify of 8 tokens
// across each edge the bits of 8 one-token decodes, steps of several sequences in one launch each the bits of its own,
// the pages shuffled the bits of the cache in order. every query aimed at the key just past it (a key it must not
// see: a mask one key late moves its output far past the tolerance). seeded inputs
#include "attn_core_test.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

constexpr uint32_t H = 32, KV = 2, D = 128, G = H / KV, kPage = 512;
constexpr uint32_t kRows = 5002;          // the cache's keys: past the 4,096 edge and two 512-key chunks
constexpr float kScale = 0.08838834764831845f;  // 128^-0.5
constexpr float kAim = 3.0f;              // a query's pull toward the next key (its score ~34 against ~3 for the rest)
constexpr double kTol = 2e-2;             // f16 Q, K, P and V on the matrix cores against F64: a row's worst |error|
                                          // over its largest |value|
constexpr uint32_t kSingles[] = {0, 1, 127, 128, 129, 4095, 4096, 4097, 4607, 4608, 4609, 5000};

static AttnCoreDesc desc() {
  AttnCoreDesc d{};
  d.heads = H, d.kv_heads = KV, d.dk = D, d.dv = D, d.k_rows = ATTN_ROWS_Q8_0, d.v_rows = ATTN_ROWS_Q8_0;
  d.scaling = kScale, d.term = ATTN_TERM_NONE, d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_VALUE;
  d.block = ATTN_BLOCK_HEADS, d.unit = 128, d.apart = false, d.max_tokens = 8, d.max_keys = 8192, d.page_size = kPage;
  return d;
}

// a Q8_0 row's value i (ggml's block: f16 d, 32 int8)
static float q8_at(const uint8_t* row, uint32_t i) {
  const uint8_t* b = row + (i / 32) * 34;
  _Float16 d;
  std::memcpy(&d, b, 2);
  return (float) d * (float) (int8_t) b[2 + i % 32];
}

// the cache's rows as pages in order (logical page i at physical i): the shuffled pages' bits must be these
static PagedCopy in_order(const void* src, uint64_t rb) {
  const uint32_t n = (kRows + kPage - 1) / kPage;
  std::vector<int32_t> id(n);
  for (uint32_t i = 0; i < n; i++) id[i] = (int32_t) i;
  std::vector<uint8_t> b = down(src, (size_t) kRows * rb);
  b.resize((size_t) n * kPage * rb, 0x5a);
  uint8_t* pool = dev<uint8_t>(b.size());
  int32_t* dp = dev<int32_t>(n);
  HIP_OK(hipMemcpy(pool, b.data(), b.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dp, id.data(), n * 4, hipMemcpyHostToDevice));
  return {pool, dp, id};
}

int main() {
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || !devs) return std::printf("[test_attn_dec16_gpu] skipped: no GPU\n"), 77;
  const uint64_t rb = q4x_kv_row_bytes(KV * D);
  const std::vector<float> hk = rnd((size_t) kRows * KV * D, 1.0f), hv = rnd((size_t) kRows * KV * D, 1.0f);
  std::vector<float> hq = rnd((size_t) kRows * H * D, 0.3f);
  const std::vector<float> hg = rnd((size_t) kRows * H * D, 1.0f);
  for (uint32_t p = 0; p + 1 < kRows; p++)  // query p aimed at key p + 1 (past it: never seen)
    for (uint32_t h = 0; h < H; h++)
      for (uint32_t i = 0; i < D; i++)
        hq[((size_t) p * H + h) * D + i] += kAim * hk[((size_t) (p + 1) * KV + h / G) * D + i];
  float *k = up(hk), *v = up(hv), *q = up(hq), *gate = up(hg);
  uint8_t *kc = dev<uint8_t>(kRows * rb), *vc = dev<uint8_t>(kRows * rb);
  HIP_OK(hipDeviceSynchronize());
  check(q4x_kv_put(k, v, kRows, KV * D, kc, vc, nullptr), "the cache put");
  PagedCopy pk = make_paged(kc, 0, kRows, rb, kPage, 3), pv = make_paged(vc, 0, kRows, rb, kPage, 3);
  PagedCopy fk = in_order(kc, rb), fv = in_order(vc, rb);
  const std::vector<uint8_t> kbytes = down(kc, kRows * rb), vbytes = down(vc, kRows * rb);

  const AttnCoreDesc d = desc();
  const uint64_t sb = attn_core_scratch(&d);
  float* scratch = dev<float>(sb / 4 + 1);
  char err[256] = "";
  AttnCore* c = attn_core_create(&d, scratch, sb, err);
  if (!c) std::printf("  refused: %s\n", err);
  check(c, "the core made");
  if (!c) return 1;
  float* out = dev<float>((size_t) 8 * 4 * H * D);

  // a step: n tokens from pos0, the shuffled pages (or in order), its output's bytes
  auto step = [&](uint32_t pos0, uint32_t n, bool shuffled, float* o) {
    AttnStep st{};
    st.q = q + (size_t) pos0 * H * D, st.n_tok = n, st.pos0 = pos0, st.gate = gate + (size_t) pos0 * H * D, st.out = o;
    st.keys.k = shuffled ? pk.pool : fk.pool, st.keys.v = shuffled ? pv.pool : fv.pool, st.keys.n_keys = d.max_keys;
    st.keys.block_table = shuffled ? pk.d_pages : fk.d_pages;
    return st;
  };
  auto run = [&](uint32_t pos0, uint32_t n, bool shuffled) {
    AttnStep st = step(pos0, n, shuffled, out);
    HIP_OK(hipMemset(out, 0xff, (size_t) n * H * D * 4));
    const bool ok = attn_core_run(c, &st, nullptr);
    check(ok, "a step at " + std::to_string(pos0) + " run");
    return down(out, (size_t) n * H * D * 4);
  };

  // 1. against the reference: each position's every head, a row's worst error over its largest value
  double worst = 0;
  for (uint32_t p : kSingles) {
    const std::vector<uint8_t> got = run(p, 1, true);
    const float* g = (const float*) got.data();
    double e = 0;
    for (uint32_t h = 0; h < H; h++) {
      const uint32_t kh = h / G;
      std::vector<double> s(p + 1);
      double mx = -1e300, sum = 0;
      for (uint32_t j = 0; j <= p; j++) {
        double a = 0;
        for (uint32_t i = 0; i < D; i++)
          a += (double) hq[((size_t) p * H + h) * D + i] * q8_at(kbytes.data() + j * rb, kh * D + i);
        s[j] = a * kScale, mx = std::fmax(mx, s[j]);
      }
      for (uint32_t j = 0; j <= p; j++) s[j] = std::exp(s[j] - mx), sum += s[j];
      double big = 0, bad = 0;
      for (uint32_t i = 0; i < D; i++) {
        double o = 0;
        for (uint32_t j = 0; j <= p; j++) o += s[j] * q8_at(vbytes.data() + j * rb, kh * D + i);
        const double gv = hg[((size_t) p * H + h) * D + i];
        o = o / sum / (1.0 + std::exp(-gv));
        big = std::fmax(big, std::fabs(o)), bad = std::fmax(bad, std::fabs(o - g[h * D + i]));
      }
      e = std::fmax(e, bad / big);
    }
    check(e <= kTol, "position " + std::to_string(p) + " against the reference (" + std::to_string(e) + ")");
    worst = std::fmax(worst, e);
  }
  std::printf("  %zu positions (0 .. 5,000, every chunk edge) against F64: worst %.3g of a row's largest\n",
              sizeof kSingles / sizeof *kSingles, worst);

  // 2. a verify's 8 tokens across each edge: the bits of 8 one-token decodes; the pages in order the same bits
  const uint32_t groups[][2] = {{120, 8}, {4090, 8}, {4093, 4}, {4604, 8}, {4999, 2}};
  for (const auto& gr : groups) {
    const std::vector<uint8_t> all = run(gr[0], gr[1], true), flat = run(gr[0], gr[1], false);
    std::vector<uint8_t> ones;
    for (uint32_t t = 0; t < gr[1]; t++) {
      const std::vector<uint8_t> one = run(gr[0] + t, 1, true);
      ones.insert(ones.end(), one.begin(), one.end());
    }
    const std::string at = std::to_string(gr[0]) + " x" + std::to_string(gr[1]);
    check(same(all, ones), "verify at " + at + ": the bits of one-token decodes");
    check(same(all, flat), "verify at " + at + ": shuffled pages the bits of pages in order");
  }
  std::printf("  verifies across the 128, 4,096 and 4,608 edges: the bits of one-token decodes, pages in any order\n");

  // 3. several sequences' steps in one launch: each the bits of its own
  {
    const uint32_t ss[][2] = {{4096, 1}, {4600, 8}, {130, 1}, {4090, 3}};
    AttnStep st[4];
    for (uint32_t i = 0; i < 4; i++) st[i] = step(ss[i][0], ss[i][1], true, out + (size_t) i * 8 * H * D);
    HIP_OK(hipMemset(out, 0xff, (size_t) 4 * 8 * H * D * 4));
    check(attn_core_run_many(c, st, 4, nullptr), "four steps in one launch run");
    const std::vector<uint8_t> many = down(out, (size_t) 4 * 8 * H * D * 4);
    for (uint32_t i = 0; i < 4; i++) {
      const std::vector<uint8_t> own = run(ss[i][0], ss[i][1], true);
      check(!std::memcmp(many.data() + (size_t) i * 8 * H * D * 4, own.data(), own.size()),
            "step " + std::to_string(i) + " of four in one launch: its own bits");
    }
  }
  std::printf("  four sequences' steps in one launch: each its own bits\n");

  attn_core_destroy(c);
  free_paged(pk), free_paged(pv), free_paged(fk), free_paged(fv);
  (void) hipFree(k), (void) hipFree(v), (void) hipFree(q), (void) hipFree(gate), (void) hipFree(kc), (void) hipFree(vc);
  (void) hipFree(scratch), (void) hipFree(out);
  std::printf("[test_attn_dec16_gpu] %d checks, %d failed\n", g_pass + g_fail, g_fail);
  return g_fail ? 1 : 0;
}
