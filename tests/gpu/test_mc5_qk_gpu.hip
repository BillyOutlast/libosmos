// MiniCPM5's q and k (DESIGN.md, "0.23.0"): q4x_qk at its shape - head 128, no gate in q (attn_gate its own matrix),
// NO q/k norm (both NULL), the rope over the whole head (64 pairs, NeoX's (i, i + 64)), base 5e6 - against
// transformers' modeling_minicpm5_moe.py computed as it computes: inv_freq base^(-2i / 128) in float32, angle
// position x inv_freq, q' = q cos + rotate_half(q) sin (no norm before it). at a position past 8K and at the native
// context's end (524,288: the angles' largest). then the refusal: one norm without the other.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr uint32_t kHeads = 32, kKv = 2, kDim = 128, kPairs = 64, kTok = 64;
constexpr uint32_t kNative = 524288;
constexpr float kBase = 5e6f;

static void reference(const std::vector<float>& x, uint32_t rows, int32_t pos0, std::vector<float>& out) {
  std::vector<float> f(kDim / 2);
  for (uint32_t i = 0; i < kDim / 2; i++) f[i] = 1.0f / std::pow(kBase, (float) (2 * i) / (float) kDim);
  out.resize(x.size());
  const uint32_t heads = (uint32_t) (x.size() / kDim / kTok);
  for (uint32_t r = 0; r < rows; r++) {
    const uint32_t t = r / heads;
    const float* v = &x[(size_t) r * kDim];
    for (uint32_t i = 0; i < kDim / 2; i++) {
      const float a = (float) (pos0 + (int32_t) t) * f[i], c = std::cos(a), s = std::sin(a);
      out[(size_t) r * kDim + i] = v[i] * c - v[i + kDim / 2] * s;
      out[(size_t) r * kDim + i + kDim / 2] = v[i + kDim / 2] * c + v[i] * s;
    }
  }
}

template <class T>
static T* dev(const std::vector<T>& h) {
  T* p = nullptr;
  CHECK(hipMalloc((void**) &p, h.size() * sizeof(T)) == hipSuccess);
  CHECK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return p;
}

static std::vector<float> host(const float* p, size_t n) {
  std::vector<float> h(n);
  CHECK(hipMemcpy(h.data(), p, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}

static void run(int32_t pos0) {
  std::mt19937 rng(5023 + pos0);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> hq((size_t) kTok * kHeads * kDim), hk((size_t) kTok * kKv * kDim);
  for (auto& v : hq) v = 3.0f * nd(rng);  // unnormed: a projection's scale, not a unit RMS
  for (auto& v : hk) v = 3.0f * nd(rng);
  Q4xRope rope;
  CHECK(q4x_rope(kDim, kPairs, kBase, kNative, kNative, Q4X_THETA_HF, &rope));
  float *dq = dev(hq), *dk = dev(hk), *oq, *ok;
  CHECK(hipMalloc((void**) &oq, hq.size() * 4) == hipSuccess && hipMalloc((void**) &ok, hk.size() * 4) == hipSuccess);
  CHECK(q4x_qk(dq, dk, kTok, kHeads, kKv, kDim, &rope, nullptr, nullptr, 0.0f, pos0, oq, nullptr, ok, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> rq, rk;
  reference(hq, kTok * kHeads, pos0, rq);
  reference(hk, kTok * kKv, pos0, rk);
  const std::vector<float> gq = host(oq, hq.size()), gk = host(ok, hk.size());
  double worst = 0, unnormed = 0;
  for (size_t i = 0; i < gq.size(); i++) worst = std::max(worst, (double) std::fabs(gq[i] - rq[i]));
  for (size_t i = 0; i < gk.size(); i++) worst = std::max(worst, (double) std::fabs(gk[i] - rk[i]));
  // the rotation keeps each pair's length: no norm means q's own scale, not a unit RMS
  for (size_t r = 0; r < gq.size() / kDim; r++) {
    double a = 0, b = 0;
    for (uint32_t d = 0; d < kDim; d++) a += (double) gq[r * kDim + d] * gq[r * kDim + d], b += (double) hq[r * kDim + d] * hq[r * kDim + d];
    unnormed = std::max(unnormed, std::fabs(std::sqrt(a) - std::sqrt(b)) / std::sqrt(b));
  }
  std::printf("  positions %d..: q and k against transformers', max |d| %.2e, a row's length kept within %.1e\n", pos0,
              worst, unnormed);
  CHECK(worst < 2e-4 * 3.0 && unnormed < 1e-5);  // test_lfm3_rope_gpu's bound at unit-RMS rows, times this scale
  CHECK(hipFree(dq) == hipSuccess && hipFree(dk) == hipSuccess && hipFree(oq) == hipSuccess && hipFree(ok) == hipSuccess);
}

int main() {
  std::printf("[test_mc5_qk_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_mc5_qk_gpu] skipped: no GPU\n");
    return 77;
  }
  // one norm without the other: refused (the contract's "both, never one")
  Q4xRope rope;
  CHECK(q4x_rope(kDim, kPairs, kBase, kNative, kNative, Q4X_THETA_HF, &rope));
  std::vector<float> one(kDim, 1.0f), x((size_t) kHeads * kDim, 0.5f);
  float *w = dev(one), *dx = dev(x), *o;
  CHECK(hipMalloc((void**) &o, x.size() * 4) == hipSuccess);
  CHECK(!q4x_qk(dx, dx, 1, kKv, kKv, kDim, &rope, w, nullptr, 1e-6f, 0, o, nullptr, o, nullptr));
  CHECK(!q4x_qk(dx, dx, 1, kKv, kKv, kDim, &rope, nullptr, w, 1e-6f, 0, o, nullptr, o, nullptr));
  std::printf("  refused: a q norm without a k norm, and the other way\n");
  CHECK(hipFree(w) == hipSuccess && hipFree(dx) == hipSuccess && hipFree(o) == hipSuccess);
  run(8192 - (int32_t) kTok);
  run((int32_t) kNative - (int32_t) kTok);
  std::printf("[test_mc5_qk_gpu] ok\n");
  return 0;
}
