// the attention core's G == 16 at a 512K context's depth (MiniCPM5's shape - 32 heads over 2 KV heads, dim 128, the
// Q8_0 cache paged, the value gate): prompt reads of the engine's 2,048 tokens (fa_span_t_kernel<128, 16>) ending past
// 131K, 262K, 393K and 501K keys, a step's first, middle and last rows against an F64 reference on the cache's own
// dequantized rows; each step's last token again as a one-token decode (attn_core_dec16.h), its output near the read's.
// every query aimed at one key far back (key p / 7: a peaked softmax across the whole depth). seeded inputs; ~3 min
#include "attn_core_test.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

constexpr uint32_t H = 32, KV = 2, D = 128, G = H / KV, kPage = 512;
constexpr uint32_t kRows = 501200;        // the cache's keys: a 512K context's
constexpr float kScale = 0.08838834764831845f;  // 128^-0.5
constexpr uint32_t kStep = 2048;          // a prompt step's tokens (the engine's MM_MAX_TOKENS)
constexpr uint32_t kBack = 7;             // a query at position p aimed at key p / kBack
constexpr float kAim = 3.0f;              // a query's pull toward its key (its score ~34 against ~3 for the rest)
constexpr double kTol = 2e-2;             // f16 Q, K, P and V on the matrix cores against F64: a row's worst |error|
                                          // over its largest |value|

static AttnCoreDesc desc() {
  AttnCoreDesc d{};
  d.heads = H, d.kv_heads = KV, d.dk = D, d.dv = D, d.k_rows = ATTN_ROWS_Q8_0, d.v_rows = ATTN_ROWS_Q8_0;
  d.scaling = kScale, d.term = ATTN_TERM_NONE, d.sink = ATTN_SINK_NONE, d.gate = ATTN_GATE_VALUE;
  d.block = ATTN_BLOCK_HEADS, d.unit = 128, d.apart = false, d.max_tokens = kStep, d.max_keys = 524288, d.page_size = kPage;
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
  if (hipGetDeviceCount(&devs) != hipSuccess || !devs) return std::printf("[test_attn_deep16_gpu] skipped: no GPU\n"), 77;
  const uint64_t rb = q4x_kv_row_bytes(KV * D);
  const std::vector<float> hk = rnd((size_t) kRows * KV * D, 1.0f), hv = rnd((size_t) kRows * KV * D, 1.0f);
  float *k = up(hk), *v = up(hv);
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
  const uint32_t steps[] = {131072, 262144, 393216, 499000};  // each step's first position
  double worst = 0;
  for (const uint32_t pos0 : steps) {
    const uint32_t n = kStep;
    std::vector<float> hq = rnd((size_t) n * H * D, 0.3f), hg = rnd((size_t) n * H * D, 1.0f);
    for (uint32_t t = 1; t < n; t++)  // the step's token at p aimed at key p / kBack: one visible key far back
      for (uint32_t h = 0; h < H; h++)
        for (uint32_t i = 0; i < D; i++)
          hq[((size_t) t * H + h) * D + i] += kAim * hk[((size_t) ((pos0 + t) / kBack) * KV + h / G) * D + i];
    float *q = up(hq), *gate = up(hg);
    AttnStep st{};
    st.q = q, st.n_tok = n, st.pos0 = pos0, st.gate = gate, st.out = out;
    st.keys.k = pk.pool, st.keys.v = pv.pool, st.keys.n_keys = d.max_keys, st.keys.block_table = pk.d_pages;
    st.read = true;
    HIP_OK(hipMemset(out, 0xff, (size_t) n * H * D * 4));
    check(attn_core_run(c, &st, nullptr), "a read at " + std::to_string(pos0) + " run");
    const std::vector<uint8_t> got = down(out, (size_t) n * H * D * 4);
    {  // the step's last token as a decode (dec16): its output near the read's
      AttnStep dd = st;
      dd.q = q + (size_t) (n - 1) * H * D, dd.gate = gate + (size_t) (n - 1) * H * D, dd.n_tok = 1, dd.pos0 = pos0 + n - 1;
      dd.read = false, dd.out = out;
      check(attn_core_run(c, &dd, nullptr), "a decode at depth run");
      const std::vector<uint8_t> dec = down(out, (size_t) H * D * 4);
      const float *a = (const float*) dec.data(), *r = (const float*) got.data() + (size_t) (n - 1) * H * D;
      double big = 0, bad = 0;
      for (uint32_t i = 0; i < H * D; i++) big = std::fmax(big, std::fabs(r[i])), bad = std::fmax(bad, std::fabs(a[i] - r[i]));
      std::printf("    decode at %u vs its read: %.3g\n", pos0 + n - 1, bad / big);
      check(bad / big <= kTol, "decode at depth near its read");
    }
    for (uint32_t t : {1u, n / 2, n - 1}) {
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
            a += (double) hq[((size_t) t * H + h) * D + i] * q8_at(kbytes.data() + (size_t) j * rb, kh * D + i);
          s[j] = a * kScale, mx = std::fmax(mx, s[j]);
        }
        for (uint32_t j = 0; j <= p; j++) s[j] = std::exp(s[j] - mx), sum += s[j];
        double big = 0, bad = 0;
        for (uint32_t i = 0; i < D; i++) {
          double o = 0;
          for (uint32_t j = 0; j <= p; j++) o += s[j] * q8_at(vbytes.data() + (size_t) j * rb, kh * D + i);
          const double gv = hg[((size_t) t * H + h) * D + i];
          o = o / sum / (1.0 + std::exp(-gv));
          big = std::fmax(big, std::fabs(o)), bad = std::fmax(bad, std::fabs(o - g[h * D + i]));
        }
        e = std::fmax(e, bad / big);
      }
      check(e <= kTol, "read row " + std::to_string(p) + " against the reference (" + std::to_string(e) + ")");
      std::printf("    row %u: %.3g\n", p, e);
      worst = std::fmax(worst, e);
    }
    (void) hipFree(q), (void) hipFree(gate);
  }
  std::printf("  reads to 501K keys against F64: worst %.3g of a row's largest\n", worst);
  attn_core_destroy(c);
  free_paged(pk), free_paged(pv);
  (void) hipFree(k), (void) hipFree(v), (void) hipFree(kc), (void) hipFree(vc);
  (void) hipFree(scratch), (void) hipFree(out);
  std::printf("[test_attn_deep16_gpu] %d checks, %d failed\n", g_pass + g_fail, g_fail);
  return g_fail ? 1 : 0;
}
