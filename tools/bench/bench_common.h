// tools/bench/bench_common.h - what the bench tools share, once
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// the reference's file: this header, then a row of vocab F32 log-probabilities for each scored row, in order
struct BenchRefHead {
  char magic[8];  // "osmosref"
  uint32_t vocab, n, step, rows;
};

struct BenchRec {
  float kl, nll;
  int32_t top, ref_top;
};

// the q-quantile of sorted values as numpy's np.quantile (its default, "linear") gives it - kld_compare.py's - so a
// run's median and p99 are the same digits whichever tool printed them
static inline double bench_quantile(const std::vector<double>& sorted, double q) {
  if (sorted.empty()) return NAN;
  const double at = q * (double) (sorted.size() - 1);
  const size_t lo = (size_t) std::floor(at), hi = lo + 1 < sorted.size() ? lo + 1 : lo;
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (at - (double) lo);
}

static inline bool bench_read_list(const char* path, std::vector<int32_t>& out, size_t limit = 0) {
  out.clear();
  FILE* f = std::fopen(path, "r");
  if (!f) return false;
  for (long x; (!limit || out.size() < limit) && std::fscanf(f, "%ld,", &x) == 1;) out.push_back((int32_t) x);
  std::fclose(f);
  return true;
}

// F64 log-softmax of x[0..V) into lp[0..V); returns argmax (lowest id among equals), or -1 if non-finite
static inline int32_t bench_log_softmax(const float* x, uint32_t V, double* lp) {
  int32_t top = 0;
  for (uint32_t v = 1; v < V; v++)
    if (x[v] > x[top]) top = (int32_t) v;
  const double mx = x[top];
  double sum = 0.0;
  for (uint32_t v = 0; v < V; v++) sum += std::exp((double) x[v] - mx);
  if (!std::isfinite(sum)) return -1;
  const double lse = mx + std::log(sum);
  for (uint32_t v = 0; v < V; v++) lp[v] = (double) x[v] - lse;
  return top;
}

// KL(ref || cand) in F64 given ref F32 log-probs and cand F64 log-probs; outputs ref argmax in *ref_top
static inline double bench_kl_row(const float* ref_lp, const double* cand_lp, uint32_t V, int32_t* ref_top) {
  double kl = 0.0;
  int32_t rt = 0;
  for (uint32_t v = 0; v < V; v++) {
    if (ref_lp[v] > ref_lp[rt]) rt = (int32_t) v;
    const double p = std::exp((double) ref_lp[v]);
    if (p > 0.0) kl += p * ((double) ref_lp[v] - cand_lp[v]);
  }
  if (ref_top) *ref_top = rt;
  return kl > 0.0 ? kl : 0.0;
}

static inline void bench_print_kld(const std::vector<float>& kls, uint32_t agree) {
  if (kls.empty()) return;
  double m = 0.0;
  for (float v : kls) m += v;
  m /= (double) kls.size();
  std::vector<double> sorted(kls.begin(), kls.end());
  std::sort(sorted.begin(), sorted.end());
  std::printf("kld mean %.6f median %.6f p99 %.6f, top-1 agreement %.2f%%\n", m, bench_quantile(sorted, 0.5),
              bench_quantile(sorted, 0.99), 100.0 * agree / (double) kls.size());
}
