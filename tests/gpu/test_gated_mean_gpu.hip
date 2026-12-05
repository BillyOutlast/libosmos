// mm_run_gated_mean (the mixer's up with the gated mean as its epilogue) against the two calls it stands for, mm_run
// then q4x_hc_gated_mean: the mean's F32 and its f16 copy the same bytes, the overflow flag the same - on random Q8_0
// weights at Qwen3.8's mixer shape (4 streams of 2,560, rank 320) and a smaller one, at token counts across every
// column-tile count; the refusals (out16 = x16, a matrix the gemm takes, a type without the epilogue). needs a GPU;
// skipped (77) without one.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q4x_ops.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr uint32_t kQ8Values = 32, kQ8Bytes = 34, kQ8_0 = 8;
constexpr uint8_t kFill = 0x5A;  // the outputs' bytes before a call

static uint32_t rng = 1017;
static uint32_t next() { return rng = rng * 1664525u + 1013904223u; }
static float uniform() { return (float) (next() >> 8) / (float) (1 << 23) - 1.0f; }  // [-1, 1)

template <class V>
static V* dev(const std::vector<V>& h) {
  V* d = nullptr;
  CHECK(hipMalloc(&d, h.size() * sizeof(V)) == hipSuccess);
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(V), hipMemcpyHostToDevice) == hipSuccess);
  return d;
}
static std::vector<uint8_t> host(const void* d, size_t bytes) {
  std::vector<uint8_t> h(bytes);
  CHECK(hipMemcpy(h.data(), d, bytes, hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}

// one shape: hc streams of dim (the up's hc dim rows), rank r (its columns), n tokens
static void run(uint32_t hc, uint32_t dim, uint32_t r, uint32_t n, bool per_token = false) {
  const uint32_t rows = hc * dim, tiles = (n + MM_TILE - 1) / MM_TILE * MM_TILE;
  std::vector<uint8_t> wh((size_t) rows * (r / kQ8Values) * kQ8Bytes);
  for (size_t b = 0; b < wh.size(); b += kQ8Bytes) {
    const _Float16 d = (_Float16) (std::ldexp(1.0f, -(int) (next() % 8) - 3) * (next() & 1 ? -1.0f : 1.0f));
    std::memcpy(&wh[b], &d, 2);
    for (uint32_t i = 2; i < kQ8Bytes; i++) wh[b + i] = (uint8_t) (next() >> 24);
  }
  std::vector<float> lo((size_t) n * r), xn((size_t) n * rows);
  for (float& v : lo) v = uniform();
  for (float& v : xn) v = 3.0f * uniform();
  if (n > 3) xn[(size_t) 2 * rows + 5] = 1e30f;  // one token's mean past f16's range: the flag set, the same way
  uint8_t* w = dev(wh);
  float *dlo = dev(lo), *dxn = dev(xn);
  float *y = nullptr, *outa = nullptr, *outb = nullptr;
  void *x16 = nullptr, *ha = nullptr, *hb = nullptr;
  int32_t *ova = nullptr, *ovb = nullptr;
  const size_t yb = (size_t) n * rows * 4, ob = (size_t) n * dim * 4, h16 = (size_t) tiles * dim * 2;
  CHECK(hipMalloc(&y, yb) == hipSuccess && hipMalloc(&outa, ob) == hipSuccess && hipMalloc(&outb, ob) == hipSuccess);
  CHECK(hipMalloc(&x16, (size_t) tiles * r * 2) == hipSuccess && hipMalloc(&ha, h16) == hipSuccess &&
        hipMalloc(&hb, h16) == hipSuccess);
  CHECK(hipMalloc(&ova, 4) == hipSuccess && hipMalloc(&ovb, 4) == hipSuccess);
  CHECK(hipMemset(outa, kFill, ob) == hipSuccess && hipMemset(outb, kFill, ob) == hipSuccess);
  CHECK(hipMemset(ha, kFill, h16) == hipSuccess && hipMemset(hb, kFill, h16) == hipSuccess);
  CHECK(hipMemset(ova, 0, 4) == hipSuccess && hipMemset(ovb, 0, 4) == hipSuccess);
  CHECK(mm_x16(dlo, r, n, r, x16, ova, nullptr) && hipMemset(ova, 0, 4) == hipSuccess);
  // the two calls: the up's F32 out, then the gated mean (its f16 beside)
  const Q4xX16 side = {hb, ovb, dim, 0};
  CHECK(mm_run(kQ8_0, w, rows, r, x16, n, y, rows, nullptr));
  if (per_token) {  // the up at n tokens (the gemm past MM_BATCH_TOKENS) each token the bits of n = 1 (the tile)
    const std::vector<uint8_t> all = host(y, yb);
    float* y1 = nullptr;
    void* x1 = nullptr;
    CHECK(hipMalloc(&y1, (size_t) rows * 4) == hipSuccess && hipMalloc(&x1, (size_t) MM_TILE * r * 2) == hipSuccess);
    for (uint32_t t = 0; t < n; t++) {
      CHECK(mm_x16(dlo + (size_t) t * r, r, 1, r, x1, ovb, nullptr));
      CHECK(mm_run(kQ8_0, w, rows, r, x1, 1, y1, rows, nullptr));
      CHECK(host(y1, (size_t) rows * 4) == std::vector<uint8_t>(all.begin() + (size_t) t * rows * 4,
                                                                all.begin() + (size_t) (t + 1) * rows * 4));
    }
    CHECK(hipFree(y1) == hipSuccess && hipFree(x1) == hipSuccess && hipMemset(ovb, 0, 4) == hipSuccess);
  }
  CHECK(q4x_hc_gated_mean(dxn, y, n, hc, dim, outb, &side, nullptr));
  CHECK(mm_run_gated_mean(kQ8_0, w, hc, dim, r, x16, n, dxn, outa, ha, 0, ova, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  const std::vector<uint8_t> oa = host(outa, ob), obv = host(outb, ob), a16 = host(ha, h16), b16 = host(hb, h16);
  const std::vector<uint8_t> fa = host(ova, 4), fb = host(ovb, 4);
  size_t bad = 0, bad16 = 0;
  for (size_t i = 0; i < ob; i++) bad += oa[i] != obv[i];
  for (size_t i = 0; i < h16; i++) bad16 += a16[i] != b16[i];
  if (bad || bad16) std::fprintf(stderr, "  %u x %u, rank %u, %u tokens: %zu F32 bytes, %zu f16 bytes differ\n", hc, dim, r, n, bad, bad16);
  CHECK(bad == 0 && bad16 == 0 && std::memcmp(fa.data(), fb.data(), 4) == 0);
  // without the f16 copy: the F32 alone, the same
  CHECK(hipMemset(outa, kFill, ob) == hipSuccess);
  CHECK(mm_run_gated_mean(kQ8_0, w, hc, dim, r, x16, n, dxn, outa, nullptr, 0, nullptr, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess && host(outa, ob) == obv);
  int32_t flag = 0;
  std::memcpy(&flag, fa.data(), 4);
  std::printf("  %u streams x %u, rank %u, %4u tokens: the two calls' bytes (F32, f16), overflow %s\n", hc, dim, r, n,
              flag ? "set alike" : "clear");
  CHECK(hipFree(w) == hipSuccess && hipFree(dlo) == hipSuccess && hipFree(dxn) == hipSuccess && hipFree(y) == hipSuccess);
  CHECK(hipFree(outa) == hipSuccess && hipFree(outb) == hipSuccess && hipFree(x16) == hipSuccess);
  CHECK(hipFree(ha) == hipSuccess && hipFree(hb) == hipSuccess && hipFree(ova) == hipSuccess && hipFree(ovb) == hipSuccess);
}

int main() {
  std::printf("[test_gated_mean_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_gated_mean_gpu] skipped: no GPU\n");
    return 77;
  }
  for (uint32_t n : {1u, 5u, 16u, 17u, 37u, 64u, 100u, 2048u}) run(4, 2560, 320, n);  // Qwen3.8's mixers
  for (uint32_t n : {1u, 3u, 16u, 24u, 64u, 65u, 128u, 256u, 2048u}) run(4, 2048, 256, n);  // Qwen4's mixers (short-K Q8_0)
  for (uint32_t n : {1u, 17u, 128u}) run(4, 128, 512, n);   // Q8_0 cols=512 (W=4)
  for (uint32_t n : {1u, 17u, 128u}) run(4, 128, 768, n);   // Q8_0 cols=768 (W=6)
  run(4, 64, 4096, 128);  // Q8_0 gemm-eligible wide K
  for (uint32_t n : {3u, 33u}) run(2, 64, 64, n);
  for (uint32_t dim : {80u, 144u, 176u})  // a stream's last row block part full (dim % 64: 16, 16, 48)
    for (uint32_t n : {1u, 70u, 130u}) run(4, dim, 256, n, true);
  {  // short-K Q8_0 gemm eligibility + 0-ULP batch invariance (token 0 all-zero input, so its sign too, vs n = 1)
    CHECK(mm_gemm(kQ8_0, 8192, 256, 128) && !mm_gemm(kQ8_0, 8192, 256, 64));
    CHECK(mm_gemm(kQ8_0, 2048, 512, 128) && !mm_gemm(kQ8_0, 2048, 512, 64));
    CHECK(mm_gemm(kQ8_0, 2048, 768, 128) && !mm_gemm(kQ8_0, 2048, 768, 64));
    for (uint32_t cols : {256u, 512u, 768u}) {
      const uint32_t rows = 128, n = 130, tiles = (n + MM_TILE - 1) / MM_TILE * MM_TILE;
      std::vector<uint8_t> wh((size_t) rows * (cols / kQ8Values) * kQ8Bytes);
      for (size_t b = 0; b < wh.size(); b += kQ8Bytes) {
        const _Float16 d = (_Float16) (-1.0f);  // negative weights, token 0's +0.0f input
        std::memcpy(&wh[b], &d, 2);
        for (uint32_t i = 2; i < kQ8Bytes; i++) wh[b + i] = (uint8_t) (i == 2 ? 1 : (int8_t) ((next() >> 24) - 128));
      }
      std::vector<float> xh((size_t) n * cols);
      for (uint32_t c = 0; c < cols; c++) xh[c] = 0.0f;  // token 0 all +0.0f
      for (size_t i = cols; i < xh.size(); i++) xh[i] = uniform();
      uint8_t* w = dev(wh);
      float *dx = dev(xh), *ya = nullptr, *y1 = nullptr;
      void* x16 = nullptr;
      int32_t* ov = nullptr;
      CHECK(hipMalloc(&ya, (size_t) n * rows * 4) == hipSuccess && hipMalloc(&y1, (size_t) rows * 4) == hipSuccess);
      CHECK(hipMalloc(&x16, (size_t) tiles * cols * 2) == hipSuccess && hipMalloc(&ov, 4) == hipSuccess &&
            hipMemset(ov, 0, 4) == hipSuccess);
      CHECK(mm_x16(dx, cols, n, cols, x16, ov, nullptr));
      CHECK(mm_run(kQ8_0, w, rows, cols, x16, n, ya, rows, nullptr));  // gemm path (n > 64)
      CHECK(mm_run(kQ8_0, w, rows, cols, x16, 1, y1, rows, nullptr));  // tile CT=1 path (n == 1)
      CHECK(hipDeviceSynchronize() == hipSuccess);
      const std::vector<uint8_t> ba = host(ya, (size_t) rows * 4), b1 = host(y1, (size_t) rows * 4);
      CHECK(ba == b1);
      // also check a non-zero token (token 129, last tile) bit-exact against n=1
      void* x16_1 = nullptr;
      CHECK(hipMalloc(&x16_1, (size_t) MM_TILE * cols * 2) == hipSuccess);
      CHECK(mm_x16(dx + (size_t) (n - 1) * cols, cols, 1, cols, x16_1, ov, nullptr));
      CHECK(mm_run(kQ8_0, w, rows, cols, x16_1, 1, y1, rows, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      CHECK(host(ya + (size_t) (n - 1) * rows, (size_t) rows * 4) == host(y1, (size_t) rows * 4));
      CHECK(hipFree(w) == hipSuccess && hipFree(dx) == hipSuccess && hipFree(ya) == hipSuccess &&
            hipFree(y1) == hipSuccess && hipFree(x16) == hipSuccess && hipFree(x16_1) == hipSuccess &&
            hipFree(ov) == hipSuccess);
    }
    std::printf("  short-K Q8_0 (256/512/768): gemm enabled, tokens 0 and n-1 the bits of n = 1\n");
  }
  {  // short-K Q6_K (one 256-value block a row; the Short shape's 64-value slabs): past MM_BATCH_TOKENS the gemm, every
     // token the bits of n = 1 (the tile)
    constexpr uint32_t kQ6K = 14, kQ6KBytes = 210, rows = 128, cols = 256, n = 130;
    CHECK(mm_gemm(kQ6K, rows, cols, n) && !mm_gemm(kQ6K, rows, cols, MM_BATCH_TOKENS));
    std::vector<uint8_t> wh((size_t) rows * kQ6KBytes);
    for (size_t i = 0; i < wh.size(); i++) wh[i] = (uint8_t) (next() >> 24);
    for (size_t b = 0; b < wh.size(); b += kQ6KBytes) {  // the block's f16 scale (its last 2 bytes) finite
      const _Float16 d = (_Float16) (std::ldexp(1.0f, -(int) (next() % 8) - 6) * (next() & 1 ? -1.0f : 1.0f));
      std::memcpy(&wh[b + kQ6KBytes - 2], &d, 2);
    }
    std::vector<float> xh((size_t) n * cols);
    for (float& v : xh) v = uniform();
    uint8_t* w = dev(wh);
    float *dx = dev(xh), *ya = nullptr, *y1 = nullptr;
    void *x16 = nullptr, *x1 = nullptr;
    int32_t* ov = nullptr;
    const uint32_t tiles = (n + MM_TILE - 1) / MM_TILE * MM_TILE;
    CHECK(hipMalloc(&ya, (size_t) n * rows * 4) == hipSuccess && hipMalloc(&y1, (size_t) rows * 4) == hipSuccess);
    CHECK(hipMalloc(&x16, (size_t) tiles * cols * 2) == hipSuccess && hipMalloc(&x1, (size_t) MM_TILE * cols * 2) == hipSuccess);
    CHECK(hipMalloc(&ov, 4) == hipSuccess && hipMemset(ov, 0, 4) == hipSuccess);
    CHECK(mm_x16(dx, cols, n, cols, x16, ov, nullptr) && mm_run(kQ6K, w, rows, cols, x16, n, ya, rows, nullptr));
    const std::vector<uint8_t> all = host(ya, (size_t) n * rows * 4);
    for (uint32_t t = 0; t < n; t++) {
      CHECK(mm_x16(dx + (size_t) t * cols, cols, 1, cols, x1, ov, nullptr));
      CHECK(mm_run(kQ6K, w, rows, cols, x1, 1, y1, rows, nullptr));
      CHECK(host(y1, (size_t) rows * 4) ==
            std::vector<uint8_t>(all.begin() + (size_t) t * rows * 4, all.begin() + (size_t) (t + 1) * rows * 4));
    }
    CHECK(hipFree(w) == hipSuccess && hipFree(dx) == hipSuccess && hipFree(ya) == hipSuccess && hipFree(y1) == hipSuccess &&
          hipFree(x16) == hipSuccess && hipFree(x1) == hipSuccess && hipFree(ov) == hipSuccess);
    std::printf("  short-K Q6_K (%u x %u, %u tokens): the gemm, every token the bits of n = 1\n", rows, cols, n);
  }
  {  // refusals: nothing launched
    void* p = nullptr;
    CHECK(hipMalloc(&p, 1 << 20) == hipSuccess);
    float* f = (float*) p;
    CHECK(!mm_run_gated_mean(kQ8_0, p, 4, 64, 64, p, 8, f, f, p, 0, (int32_t*) p, nullptr));   // out16 = x16
    CHECK(!mm_run_gated_mean(14, p, 4, 64, 256, p, 8, f, f, nullptr, 0, nullptr, nullptr));    // Q6_K: no epilogue
    CHECK(!mm_run_gated_mean(kQ8_0, p, 4, 40, 64, p, 8, f, f, nullptr, 0, nullptr, nullptr));  // dim not 16s
    CHECK(!mm_run_gated_mean(kQ8_0, p, MM_GATED_MEAN_MAX_HC + 1, 64, 64, p, 8, f, f, nullptr, 0, nullptr, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess && hipFree(p) == hipSuccess);
    std::printf("  refusals: out16 the input, Q6_K, dim not 16s, %d streams\n", MM_GATED_MEAN_MAX_HC + 1);
  }
  std::printf("[test_gated_mean_gpu] ok\n");
  return 0;
}
