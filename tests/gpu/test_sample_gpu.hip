// a sampled token (ops_sample, ops_draw_uniform: 0.14.0's sampling, top-k 0.15.2's) against the definition on the host
// in double: temperature's softmax, top-k's kept set (the k most likely, ties to the k-th kept), top-p's within it (every token at least the threshold whose kept mass reaches top_p, ties
// kept), the inverse CDF in id order at u - on random rows at Qwen's and Inkling's vocabularies and small ones, at
// temperatures 0.5 to 1.5 and top_p 0.05 to 1 (a draw near a CDF or kept-set edge, within the F32 sums' rounding,
// not judged); the same row and u the same token every launch; a small row's tokens at N evenly spaced u each its
// probability's share to within 1 / N (the draw's distribution, deterministically); NaN rows -1; refusals; the
// uniform a function of (seed, position) alone, in [0, 1)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
#include "osmos/gpu/ops.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static uint64_t g_rng = 1017;
static double unit() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (double) (g_rng >> 11) / 9007199254740992.0;
}
static double gauss() { return std::sqrt(-2 * std::log(unit() + 1e-300)) * std::cos(6.283185307179586 * unit()); }

// the definition at a cut: the token for kept set p >= tau, or -2 when u's point lies within `eps` of a CDF edge
static int32_t at_cut(const std::vector<double>& p, double tau, double u, double eps) {
  double kept = 0;
  for (double v : p)
    if (v >= tau) kept += v;
  const double r = u * kept;
  double c = 0;
  for (size_t i = 0; i < p.size(); i++)
    if (p[i] >= tau) {
      if (std::fabs(c + p[i] - r) <= eps * kept) return -2;  // r at an edge
      if ((c += p[i]) > r) return (int32_t) i;
    }
  return -2;
}

// the definition: the token, or -2 when the F32 sums' rounding could decide it (within 1e-6 of the mass: probed, no
// mismatch down to it) - u at a CDF edge, or the top-p cut (the fewest greatest reaching top_p of the mass, ties
// kept) within rounding of the target and one place either way giving another token
static int32_t reference(const std::vector<float>& x, double T, double top_p, uint32_t top_k, double u, double eps) {
  const size_t n = x.size();
  double m = -INFINITY;
  for (float v : x) m = std::max(m, (double) v);
  std::vector<double> p(n);
  for (size_t i = 0; i < n; i++) p[i] = std::exp(((double) x[i] - m) / T);
  std::vector<double> s(p);
  std::sort(s.begin(), s.end(), std::greater<double>());
  // top-k: the k greatest kept, every token tied with the k-th; its edge within rounding of the next: not judged
  double tk = 0;
  if (top_k && top_k < n) {
    tk = s[top_k - 1];
    if (s[top_k] >= tk * (1 - eps)) return -2;
  }
  double z = 0;
  for (double v : p) z += v >= tk ? v : 0;
  if (top_p >= 1) return at_cut(p, tk, u, eps);
  while (!s.empty() && s.back() < tk) s.pop_back();  // top-p over the top-k's kept alone, its mass their sum
  const double target = top_p * z;
  double before = 0;  // the mass of s[0 .. k), short of the target
  size_t k = 0;
  const size_t ns = s.size();
  while (k + 1 < ns && before + s[k] < target) before += s[k++];
  const int32_t want = at_cut(p, s[k], u, eps);
  if (want == -2) return -2;
  // the cut moved by the sums' rounding: one place in (its mass short of the target within it), or one out
  if (k && before >= target - eps * z && at_cut(p, s[k - 1], u, eps) != want) return -2;
  if (k + 1 < ns && before + s[k] < target + eps * z && at_cut(p, s[k + 1], u, eps) != want) return -2;
  return want;
}

static int32_t draw(const float* dx, uint32_t n, float T, float top_p, uint32_t top_k, float u, int32_t* dout) {
  CHECK(ops_sample(dx, n, T, top_p, top_k, u, dout, nullptr));
  int32_t t = 0;
  CHECK(hipMemcpy(&t, dout, 4, hipMemcpyDeviceToHost) == hipSuccess);
  return t;
}

int main() {
  std::printf("[test_sample_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_sample_gpu] skipped: no GPU\n");
    return 77;
  }
  int32_t* dout;
  CHECK(hipMalloc(&dout, 4) == hipSuccess);
  // the definition's token, and the same token every launch
  int judged = 0, edges = 0;
  for (uint32_t n : {5u, 300u, 151936u, 200064u, 248320u}) {
    std::vector<float> x(n);
    float* dx;
    CHECK(hipMalloc(&dx, (size_t) n * 4) == hipSuccess);
    for (int row = 0; row < 4; row++) {
      const double spread = 1.0 + 3.0 * row;  // flat to peaked rows
      for (float& v : x) v = (float) (spread * gauss());
      CHECK(hipMemcpy(dx, x.data(), (size_t) n * 4, hipMemcpyHostToDevice) == hipSuccess);
      for (float T : {0.5f, 0.7f, 1.0f, 1.5f})
        for (float top_p : {0.05f, 0.5f, 0.9f, 0.95f, 1.0f})
          for (uint32_t top_k : {0u, 1u, 20u, 50u})  // (0.15.2: Qwen's 20, osmos1.7b's 50; 1 the greedy pick)
            for (int k = 0; k < 3; k++) {
              const float u = (float) unit();
              const int32_t want = reference(x, T, top_p, top_k, u, 1e-6), got = draw(dx, n, T, top_p, top_k, u, dout);
              CHECK(got >= 0 && (uint32_t) got < n && got == draw(dx, n, T, top_p, top_k, u, dout));
              if (want == -2) {
                edges++;
                continue;
              }
              if (got != want)
                std::fprintf(stderr, "  n %u T %g top_p %g top_k %u u %.7f: %d, the definition's %d\n", n, T, top_p,
                             top_k, u, got, want);
              CHECK(got == want);
              judged++;
            }
    }
    CHECK(hipFree(dx) == hipSuccess);
  }
  std::printf("  %d draws the definition's (%d at an edge within the sums' rounding, not judged); each the same "
              "token at every launch\n", judged, edges);
  // the distribution: a small row, N evenly spaced u - each token's share its probability's to within 1 / N
  {
    const std::vector<float> x = {0.0f, 1.0f, -0.5f, 2.0f, 0.25f, -3.0f, 1.5f, 0.0f};
    const uint32_t n = (uint32_t) x.size(), N = 4096;
    float* dx;
    CHECK(hipMalloc(&dx, n * 4) == hipSuccess && hipMemcpy(dx, x.data(), n * 4, hipMemcpyHostToDevice) == hipSuccess);
    for (float T : {0.6f, 1.0f})
      for (float top_p : {1.0f, 0.8f})
        for (uint32_t top_k : {0u, 3u}) {
        std::vector<int> count(n, 0);
        for (uint32_t k = 0; k < N; k++) count[(size_t) draw(dx, n, T, top_p, top_k, (k + 0.5f) / N, dout)]++;
        double m = -INFINITY, z = 0;
        for (float v : x) m = std::max(m, (double) v);
        std::vector<double> p(n);
        for (uint32_t i = 0; i < n; i++) p[i] = std::exp(((double) x[i] - m) / T);
        std::vector<double> s(p);
        std::sort(s.begin(), s.end(), std::greater<double>());
        if (top_k && top_k < n) s.resize(top_k);  // the top-k's kept (no ties in this row), then top-p within them
        for (double v : s) z += v;
        double tau = 0, acc = 0;
        for (double v : s)
          if ((acc += v) >= top_p * z) {
            tau = v;
            break;
          }
        double kept = 0;
        for (double v : p) kept += v >= tau ? v : 0;
        for (uint32_t i = 0; i < n; i++) {
          const double want = p[i] >= tau ? p[i] / kept : 0, got = (double) count[i] / N;
          CHECK(std::fabs(got - want) <= 1.0 / N + 1e-6);
        }
      }
    CHECK(hipFree(dx) == hipSuccess);
    std::printf("  a row's tokens at %u evenly spaced u: each its probability's share within 1 / %u (T 0.6, 1; top_p "
                "1, 0.8; top_k 0, 3: the cut tokens never)\n", N, N);
  }
  // a NaN or an inf: -1; refusals
  {
    std::vector<float> x(100, 0.5f);
    x[37] = NAN;
    float* dx;
    CHECK(hipMalloc(&dx, 400) == hipSuccess && hipMemcpy(dx, x.data(), 400, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(draw(dx, 100, 1.0f, 1.0f, 0, 0.5f, dout) == -1);
    x[37] = INFINITY;
    CHECK(hipMemcpy(dx, x.data(), 400, hipMemcpyHostToDevice) == hipSuccess && draw(dx, 100, 1.0f, 1.0f, 0, 0.5f, dout) == -1);
    CHECK(!ops_sample(nullptr, 100, 1, 1, 0, 0.5f, dout, nullptr) && !ops_sample(dx, 0, 1, 1, 0, 0.5f, dout, nullptr) &&
          !ops_sample(dx, 100, 0, 1, 0, 0.5f, dout, nullptr) && !ops_sample(dx, 100, INFINITY, 1, 0, 0.5f, dout, nullptr) &&
          !ops_sample(dx, 100, 1, 0, 0, 0.5f, dout, nullptr) &&
          !ops_sample(dx, 100, 1, 1.5f, 0, 0.5f, dout, nullptr) && !ops_sample(dx, 100, 1, 1, 0, 1.0f, dout, nullptr) &&
          !ops_sample(dx, 100, 1, 1, 0, -0.1f, dout, nullptr));
    CHECK(hipFree(dx) == hipSuccess);
    std::printf("  a NaN or an inf: -1; no row, temperature 0, top_p 0 or past 1, u past [0, 1): refused\n");
  }
  // the uniform: (seed, position) alone, in [0, 1)
  {
    double mean = 0;
    for (uint64_t pos = 0; pos < 10000; pos++) {
      const float u = ops_draw_uniform(42, pos);
      CHECK(u >= 0.0f && u < 1.0f && u == ops_draw_uniform(42, pos));
      mean += u;
    }
    CHECK(std::fabs(mean / 10000 - 0.5) < 0.01);
    CHECK(ops_draw_uniform(42, 7) != ops_draw_uniform(43, 7) && ops_draw_uniform(42, 7) != ops_draw_uniform(42, 8));
    std::printf("  the uniform: a function of (seed, position), in [0, 1), mean %.4f over 10,000 positions\n", mean / 10000);
  }
  // ops_sample_batch: bit-exact with ops_sample across vocabs, strides, top_k, top_p=1, multi-row; matches double
  // reference for top_p < 1; NaN/+inf per-row -1; refusals
  {
    constexpr uint32_t kMaxRows = 9;
    void* scr = nullptr;
    int32_t* dbatch = nullptr;
    const uint64_t sbytes = ops_sample_scratch(kMaxRows);
    CHECK(sbytes > 0 && hipMalloc(&scr, sbytes) == hipSuccess && hipMalloc(&dbatch, kMaxRows * 4) == hipSuccess);
    int exact = 0, topp_judged = 0;
    for (uint32_t n : {5u, 300u, 4096u, 128000u, 200064u, 248320u}) {
      const uint32_t stride = n + 32;  // non-trivial row stride
      const uint32_t rows = n <= 4096 ? 9u : 6u;
      std::vector<float> x((size_t) rows * stride, 0.0f);
      for (uint32_t r = 0; r < rows; r++) {
        const double spread = 1.0 + 2.5 * (r % 4);
        for (uint32_t i = 0; i < n; i++) x[(size_t) r * stride + i] = (float) (spread * gauss());
        if (n >= 100 && r == 1) {  // inject -0.0f and exact ties
          x[(size_t) r * stride + 10] = -0.0f;
          x[(size_t) r * stride + 11] = 0.0f;
          x[(size_t) r * stride + 12] = x[(size_t) r * stride + 5];
        }
      }
      float* dx = nullptr;
      CHECK(hipMalloc(&dx, x.size() * 4) == hipSuccess &&
            hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      std::vector<float> u(rows);
      std::vector<int32_t> got(rows), got2(rows);
      // top_p = 1.0: bit-exact match with single-row ops_sample for every T and top_k
      for (float T : {0.1f, 0.7f, 1.0f, 1.5f})
        for (uint32_t top_k : {0u, 1u, 20u, 50u}) {
          for (uint32_t r = 0; r < rows; r++) u[r] = (float) unit();
          CHECK(ops_sample_batch(dx, n, rows, stride, T, 1.0f, top_k, u.data(), dbatch, scr, nullptr));
          CHECK(hipMemcpy(got.data(), dbatch, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
          CHECK(ops_sample_batch(dx, n, rows, stride, T, 1.0f, top_k, u.data(), dbatch, scr, nullptr));
          CHECK(hipMemcpy(got2.data(), dbatch, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
          for (uint32_t r = 0; r < rows; r++) {
            const int32_t one = draw(dx + (size_t) r * stride, n, T, 1.0f, top_k, u[r], dout);
            if (got[r] != one || got2[r] != got[r])
              std::fprintf(stderr, "  batch mismatch n=%u r=%u T=%g k=%u u=%.7f: batch=%d repeat=%d one=%d\n", n, r,
                           T, top_k, u[r], got[r], got2[r], one);
            CHECK(got[r] == one && got2[r] == got[r]);
            exact++;
          }
        }
      // top_p < 1.0: deterministic and matches double reference
      for (float T : {0.6f, 1.0f})
        for (float top_p : {0.05f, 0.5f, 0.9f, 0.95f})
          for (uint32_t top_k : {0u, 50u}) {
            for (uint32_t r = 0; r < rows; r++) u[r] = (float) unit();
            CHECK(ops_sample_batch(dx, n, rows, stride, T, top_p, top_k, u.data(), dbatch, scr, nullptr));
            CHECK(hipMemcpy(got.data(), dbatch, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(ops_sample_batch(dx, n, rows, stride, T, top_p, top_k, u.data(), dbatch, scr, nullptr));
            CHECK(hipMemcpy(got2.data(), dbatch, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
            for (uint32_t r = 0; r < rows; r++) {
              CHECK(got[r] >= 0 && (uint32_t) got[r] < n && got[r] == got2[r]);
              std::vector<float> rowv(x.begin() + (size_t) r * stride, x.begin() + (size_t) r * stride + n);
              const int32_t want = reference(rowv, T, top_p, top_k, u[r], 1e-6);
              if (want != -2) {
                if (got[r] != want)
                  std::fprintf(stderr, "  batch top_p mismatch n=%u r=%u T=%g p=%g k=%u u=%.7f: got=%d want=%d\n", n,
                               r, T, top_p, top_k, u[r], got[r], want);
                CHECK(got[r] == want);
                topp_judged++;
              }
            }
          }
      CHECK(hipFree(dx) == hipSuccess);
    }
    // per-row NaN/+inf in a multi-row batch: bad row gets -1, good rows still draw their exact tokens
    {
      constexpr uint32_t n = 128000, rows = 3;
      std::vector<float> x((size_t) rows * n, 0.25f);
      x[0 * n + 42] = 5.0f;
      x[1 * n + 9999] = NAN;
      x[2 * n + 100] = 4.0f;
      float* dx = nullptr;
      CHECK(hipMalloc(&dx, x.size() * 4) == hipSuccess &&
            hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      const float u[rows] = {0.3f, 0.5f, 0.7f};
      int32_t got[rows] = {};
      CHECK(ops_sample_batch(dx, n, rows, n, 0.1f, 1.0f, 50, u, dbatch, scr, nullptr));
      CHECK(hipMemcpy(got, dbatch, rows * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(got[0] == draw(dx, n, 0.1f, 1.0f, 50, u[0], dout));
      CHECK(got[1] == -1);
      CHECK(got[2] == draw(dx + 2 * n, n, 0.1f, 1.0f, 50, u[2], dout));
      // refusals
      const float ubad[rows] = {0.3f, 1.0f, 0.7f};
      CHECK(!ops_sample_batch(dx, n, 0, n, 1.0f, 1.0f, 0, u, dbatch, scr, nullptr));
      CHECK(!ops_sample_batch(dx, n, rows, n - 1, 1.0f, 1.0f, 0, u, dbatch, scr, nullptr));
      CHECK(!ops_sample_batch(dx, n, rows, n, 1.0f, 1.0f, 0, ubad, dbatch, scr, nullptr));
      CHECK(!ops_sample_batch(dx, n, rows, n, 1.0f, 1.0f, 0, u, dbatch, nullptr, nullptr));
      CHECK(!ops_sample_batch(dx, n, rows, n, INFINITY, 1.0f, 0, u, dbatch, scr, nullptr));
      CHECK(hipFree(dx) == hipSuccess);
    }
    CHECK(hipFree(scr) == hipSuccess && hipFree(dbatch) == hipSuccess);
    std::printf("  ops_sample_batch: %d bit-exact draws vs ops_sample, %d top_p draws vs double ref, NaN/refusals ok\n",
                exact, topp_judged);
  }
  CHECK(hipFree(dout) == hipSuccess);
  std::printf("[test_sample_gpu] ok\n");
  return 0;
}
