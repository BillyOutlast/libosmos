// the attention core's G == 16 prompt read (attn_core_heads.h's transposed spans, fa_span_t_kernel<128, 16>: MiniCPM5's
// shape - 32 heads over 2 KV heads, dim 128, the Q8_0 cache paged, the value gate) at depth against an F64 reference on
// the cache's own dequantized rows: steps of the engine's 2,048 tokens and of 1,024 ending past 8K, 16K, 32K keys (the
// 8,192-key spans' edges), a step's first, middle and last rows. every query aimed at the key just past it (a key it
// must not see). seeded inputs
#include "attn_core_test.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

constexpr uint32_t H = 32, KV = 2, D = 128, G = H / KV, kPage = 512;
constexpr uint32_t kRows = 41000;         // the cache's keys: five 8,192-key spans
constexpr uint32_t kStep = 2048;          // a prompt step's tokens (the engine's MM_MAX_TOKENS)
constexpr float kScale = 0.08838834764831845f;  // 128^-0.5
constexpr float kAim = 3.0f;              // a query's pull toward the next key (its score ~34 against ~3 for the rest)
constexpr double kTol = 2e-2;             // f16 Q, K, P and V on the matrix cores against F64: a row's worst |error|
                                          // over its largest |value|

static AttnCoreDesc desc() {
  AttnCoreDesc d{};
  d.heads = H, d.kv_heads = KV, d.dk = D, d.dv = D, d.k_rows = ATTN_ROWS_Q8_0, d.v_rows = ATTN_ROWS_Q8_0;
  d.scaling = kScale, d.term = ATTN_TERM_NONE, d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_VALUE;
  d.block = ATTN_BLOCK_HEADS, d.unit = 128, d.apart = false, d.max_tokens = kStep, d.max_keys = 65536, d.page_size = kPage;
  return d;
}

// a Q8_0 row's value i (ggml's block: f16 d, 32 int8)
static float q8_at(const uint8_t* row, uint32_t i) {
  const uint8_t* b = row + (i / 32) * 34;
  _Float16 d;
  std::memcpy(&d, b, 2);
  return (float) d * (float) (int8_t) b[2 + i % 32];
}

int main() {
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || !devs) return std::printf("[test_attn_span16_gpu] skipped: no GPU\n"), 77;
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
  const std::vector<uint8_t> kbytes = down(kc, kRows * rb), vbytes = down(vc, kRows * rb);
  const AttnCoreDesc d = desc();
  const uint64_t sb = attn_core_scratch(&d);
  float* scratch = dev<float>(sb / 4 + 1);
  char err[256] = "";
  AttnCore* c = attn_core_create(&d, scratch, sb, err);
  if (!c) std::printf("  refused: %s\n", err);
  check(c, "the core made");
  if (!c) return 1;
  float* out = dev<float>((size_t) kStep * H * D);
  const uint32_t steps[][2] = {{0, kStep}, {6144, kStep}, {7680, kStep / 2}, {14336, kStep}, {31744, kStep}, {38952, kStep}};  // first position, tokens
  double worst = 0;
  for (const auto& sp : steps) {
    const uint32_t pos0 = sp[0], n = sp[1];
    AttnStep st{};
    st.q = q + (size_t) pos0 * H * D, st.n_tok = n, st.pos0 = pos0, st.gate = gate + (size_t) pos0 * H * D, st.out = out;
    st.keys.k = pk.pool, st.keys.v = pv.pool, st.keys.n_keys = d.max_keys, st.keys.block_table = pk.d_pages;
    st.read = true;
    HIP_OK(hipMemset(out, 0xff, (size_t) n * H * D * 4));
    check(attn_core_run(c, &st, nullptr), "a read at " + std::to_string(pos0) + " run");
    const std::vector<uint8_t> got = down(out, (size_t) n * H * D * 4);
    for (uint32_t t : {0u, 1u, n / 2, n - 2, n - 1}) {
      const uint32_t p = pos0 + t;
      const float* g = (const float*) got.data() + (size_t) t * H * D;
      double e = 0;
      for (uint32_t h = 0; h < H; h++) {
        const uint32_t kh = h / G;
        std::vector<double> s(p + 1);
        double mx = -1e300, sum = 0;
        for (uint32_t j = 0; j <= p; j++) {
          double a = 0;
          for (uint32_t i = 0; i < D; i++)
            a += (double) hq[((size_t) p * H + h) * D + i] * q8_at(kbytes.data() + (size_t) j * rb, kh * D + i);
          s[j] = a * kScale, mx = std::fmax(mx, s[j]);
        }
        for (uint32_t j = 0; j <= p; j++) s[j] = std::exp(s[j] - mx), sum += s[j];
        double big = 0, bad = 0;
        for (uint32_t i = 0; i < D; i++) {
          double o = 0;
          for (uint32_t j = 0; j <= p; j++) o += s[j] * q8_at(vbytes.data() + (size_t) j * rb, kh * D + i);
          const double gv = hg[((size_t) p * H + h) * D + i];
          o = o / sum / (1.0 + std::exp(-gv));
          big = std::fmax(big, std::fabs(o)), bad = std::fmax(bad, std::fabs(o - g[h * D + i]));
        }
        e = std::fmax(e, bad / big);
      }
      check(e <= kTol, "read row " + std::to_string(p) + " against the reference (" + std::to_string(e) + ")");
      std::printf("    row %u: %.3g\n", p, e);
      worst = std::fmax(worst, e);
    }
  }
  std::printf("  reads to 41K keys against F64: worst %.3g of a row's largest\n", worst);
  attn_core_destroy(c);
  free_paged(pk), free_paged(pv);
  (void) hipFree(k), (void) hipFree(v), (void) hipFree(q), (void) hipFree(gate), (void) hipFree(kc), (void) hipFree(vc);
  (void) hipFree(scratch), (void) hipFree(out);
  std::printf("[test_attn_span16_gpu] %d checks, %d failed\n", g_pass + g_fail, g_fail);
  return g_fail ? 1 : 0;
}
