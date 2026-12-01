// DFlash2's drafter's own steps (include/osmos/gpu/q4x_ops.h's q4x_df_*), F32: its rope, its grouped dynamic
// convolution, its context ring, its windowed attention, its top-k and its candidate selector
#pragma clang fp contract(off) /* each sum in the order its contract writes: the references' bits */
#include <hip/hip_fp16.h>

#include "block.h"
#include "launch.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

constexpr uint32_t kHalf = Q4X_DF_HEAD / 2;
constexpr uint32_t kQ8Block = 32, kQ8Bytes = 34; /* ggml's Q8_0: an f16 scale, then 32 int8 */


__global__ void rope_kernel(float* x, uint32_t n_tok, uint32_t heads, uint32_t stride, const int32_t* pos,
                            int32_t pos0, float base) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * heads * kHalf) return;
  const uint32_t d = (uint32_t) (i % kHalf), h = (uint32_t) (i / kHalf % heads), t = (uint32_t) (i / kHalf / heads);
  float* v = x + (uint64_t) t * stride + (uint64_t) h * Q4X_DF_HEAD;
  const int32_t p = pos ? pos[t] : pos0 + (int32_t) t;
  const float a = (float) p * (float) (1.0 / pow((double) base, 2.0 * d / Q4X_DF_HEAD)); /* its frequency rounded once */
  const float c = cosf(a), s = sinf(a), x1 = v[d], x2 = v[d + kHalf];
  v[d] = x1 * c - x2 * s, v[d + kHalf] = x2 * c + x1 * s;
}

__global__ void conv_kernel(const float* x, uint32_t n_tok, uint32_t dim, uint32_t group, const float* base,
                            const float* dyn, uint32_t dyn_stride, float* y) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * dim) return;
  const uint32_t c = (uint32_t) (i % dim), t = (uint32_t) (i / dim), groups = dim / group;
  float z = 0.0f;
  for (uint32_t off = 0; off < 2; off++) {
    const float v = t >= off ? x[(uint64_t) (t - off) * dim + c] : 0.0f;
    z = z + base[off * dim + c] * v;
    z = z + dyn[(uint64_t) t * dyn_stride + off * groups + c / group] * v;
  }
  y[i] = z;
}

__global__ void ring_kernel(float* ring, uint32_t ring_rows, const float* x, uint32_t n, uint32_t row, int32_t pos0) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * row) return;
  const uint64_t t = i / row, d = i % row;
  if (n > ring_rows && t < n - ring_rows) return; /* its slot a newer row's: written once, by the newest */
  ring[(uint64_t) (((uint64_t) pos0 + t) % ring_rows) * row + d] = x[i];
}

__device__ inline bool better(float a, int32_t ia, float b, int32_t ib) { return a > b || (a == b && ia < ib); }

// a block a row: each thread its strided values' k best (insertion), then 3-stage parallel tree merge (256 -> 32 -> 4 -> 1)
__global__ void topk_kernel(const float* logits, uint32_t vocab, uint32_t k, float* val, int32_t* idx) {
  __shared__ float sv[kThreads * Q4X_DF_TOPK];
  __shared__ int32_t si[kThreads * Q4X_DF_TOPK];
  const float* row = logits + (uint64_t) blockIdx.x * vocab;
  float v[Q4X_DF_TOPK];
  int32_t id[Q4X_DF_TOPK];
  for (uint32_t j = 0; j < k; j++) v[j] = -INFINITY, id[j] = INT32_MAX;
  for (uint32_t i = threadIdx.x; i < vocab; i += kThreads) {
    const float x = row[i];
    if (!better(x, (int32_t) i, v[k - 1], id[k - 1])) continue; /* a NaN never better: its compares false */
    uint32_t j = k - 1;
    for (; j > 0 && better(x, (int32_t) i, v[j - 1], id[j - 1]); j--) v[j] = v[j - 1], id[j] = id[j - 1];
    v[j] = x, id[j] = (int32_t) i;
  }
  for (uint32_t j = 0; j < k; j++) sv[threadIdx.x * k + j] = v[j], si[threadIdx.x * k + j] = id[j];
  __syncthreads();
  auto merge_lists = [&](uint32_t first_list, uint32_t n_lists) {
    for (uint32_t j = 0; j < k; j++) v[j] = sv[first_list * k + j], id[j] = si[first_list * k + j];
    for (uint32_t l = 1; l < n_lists; l++) {
      const uint32_t base = (first_list + l) * k;
      for (uint32_t m = 0; m < k; m++) {
        const float x = sv[base + m];
        const int32_t ii = si[base + m];
        if (!better(x, ii, v[k - 1], id[k - 1])) break; /* sorted descending: rest cannot beat v[k - 1] */
        uint32_t j = k - 1;
        for (; j > 0 && better(x, ii, v[j - 1], id[j - 1]); j--) v[j] = v[j - 1], id[j] = id[j - 1];
        v[j] = x, id[j] = ii;
      }
    }
  };
  // Stage 1: 32 threads merge 8 sorted lists each (256 -> 32)
  if (threadIdx.x < 32) merge_lists(threadIdx.x * 8u, 8u);
  __syncthreads();
  if (threadIdx.x < 32)
    for (uint32_t j = 0; j < k; j++) sv[threadIdx.x * k + j] = v[j], si[threadIdx.x * k + j] = id[j];
  __syncthreads();
  // Stage 2: 4 threads merge 8 sorted lists each (32 -> 4)
  if (threadIdx.x < 4) merge_lists(threadIdx.x * 8u, 8u);
  __syncthreads();
  if (threadIdx.x < 4)
    for (uint32_t j = 0; j < k; j++) sv[threadIdx.x * k + j] = v[j], si[threadIdx.x * k + j] = id[j];
  __syncthreads();
  // Stage 3: thread 0 merges 4 sorted lists (4 -> 1)
  if (threadIdx.x) return;
  merge_lists(0u, 4u);
  for (uint32_t j = 0; j < k; j++) val[blockIdx.x * k + j] = v[j], idx[blockIdx.x * k + j] = id[j];
}

__device__ inline float q8(const uint8_t* rows, uint64_t row_bytes, int32_t t, uint32_t r) {
  const uint8_t* b = rows + (uint64_t) t * row_bytes + (uint64_t) (r / kQ8Block) * kQ8Bytes;
  return __half2float(*(const __half*) b) * (float) (int8_t) b[2 + r % kQ8Block];
}

// one block: a thread a candidate, its score's sum over the rank in order; thread 0 the row's pick
__global__ void select_kernel(const float* val, const int32_t* idx, uint32_t rows, uint32_t k, const float* hp,
                              uint32_t rank, const uint8_t* pred, const uint8_t* succ, uint32_t vocab, int32_t anchor,
                              float post_softcap, int32_t* path) {
  __shared__ float score[Q4X_DF_TOPK];
  __shared__ int32_t prev;
  const uint64_t rb = (uint64_t) rank / kQ8Block * kQ8Bytes;
  if (threadIdx.x == 0) prev = anchor;
  __syncthreads();
  for (uint32_t j = 0; j < rows; j++) {
    const uint32_t c = threadIdx.x;
    if (c < k) {
      const int32_t cand = idx[j * k + c];
      if (prev >= 0 && (uint32_t) prev < vocab && cand >= 0 && (uint32_t) cand < vocab) {
        float s = 0.0f;
        for (uint32_t r = 0; r < rank; r++) s = s + q8(pred, rb, prev, r) * hp[(uint64_t) j * rank + r] * q8(succ, rb, cand, r);
        float sc = val[j * k + c] + s;
        if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
        score[c] = sc;
      } else {
        score[c] = -INFINITY;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int32_t pick = -1;
      float best = -INFINITY;
      bool have = false;
      if (prev >= 0 && (uint32_t) prev < vocab) {
        for (uint32_t i = 0; i < k; i++) {
          const int32_t cand = idx[j * k + i];
          if (cand >= 0 && (uint32_t) cand < vocab && !isnan(score[i]) && (!have || score[i] > best))
            have = true, best = score[i], pick = cand;
        }
      }
      prev = path[j] = pick;
    }
    __syncthreads();
  }
}

}  // namespace

extern "C" bool q4x_df_rope(float* x, uint32_t n_tok, uint32_t heads, uint32_t stride, const int32_t* pos, float base,
                            void* stream) {
  if (!x || !pos || !n_tok || !heads || stride < heads * Q4X_DF_HEAD || !(base > 0)) return false;
  rope_kernel<<<grid((uint64_t) n_tok * heads * kHalf), kThreads, 0, st(stream)>>>(x, n_tok, heads, stride, pos, 0, base);
  return ok();
}

extern "C" bool q4x_df_rope_from(float* x, uint32_t n_tok, uint32_t heads, uint32_t stride, int32_t pos0, float base,
                                 void* stream) {
  if (!x || !n_tok || !heads || stride < heads * Q4X_DF_HEAD || pos0 < 0 || !(base > 0)) return false;
  rope_kernel<<<grid((uint64_t) n_tok * heads * kHalf), kThreads, 0, st(stream)>>>(x, n_tok, heads, stride, nullptr,
                                                                                   pos0, base);
  return ok();
}

extern "C" bool q4x_df_conv(const float* x, uint32_t n_tok, uint32_t dim, uint32_t group, const float* base,
                            const float* dyn, uint32_t dyn_stride, float* y, void* stream) {
  if (!x || !base || !dyn || !y || !n_tok || !group || dim % group || dyn_stride < 2 * dim / group) return false;
  conv_kernel<<<grid((uint64_t) n_tok * dim), kThreads, 0, st(stream)>>>(x, n_tok, dim, group, base, dyn, dyn_stride, y);
  return ok();
}

extern "C" bool q4x_df_ring(float* ring, uint32_t ring_rows, const float* x, uint32_t n, uint32_t row, int32_t pos0,
                            void* stream) {
  if (!ring || !x || !ring_rows || !row || pos0 < 0) return false;
  if (!n) return true;
  ring_kernel<<<grid((uint64_t) n * row), kThreads, 0, st(stream)>>>(ring, ring_rows, x, n, row, pos0);
  return ok();
}

extern "C" bool q4x_df_topk(const float* logits, uint32_t rows, uint32_t vocab, uint32_t k, float* val, int32_t* idx,
                            void* stream) {
  if (!logits || !val || !idx || !rows || !k || k > Q4X_DF_TOPK || vocab < k) return false;
  topk_kernel<<<rows, kThreads, 0, st(stream)>>>(logits, vocab, k, val, idx);
  return ok();
}

extern "C" bool q4x_df_select(const float* val, const int32_t* idx, uint32_t rows, uint32_t k, const float* hp,
                              uint32_t rank, const void* pred, const void* succ, uint32_t vocab, int32_t anchor,
                              float post_softcap, int32_t* path, void* stream) {
  if (!val || !idx || !hp || !pred || !succ || !path || !rows || !k || k > Q4X_DF_TOPK || !rank || rank % kQ8Block ||
      !vocab || anchor < 0 || (uint32_t) anchor >= vocab || !(post_softcap >= 0.0f))
    return false;
  select_kernel<<<1, Q4X_DF_TOPK, 0, st(stream)>>>(val, idx, rows, k, hp, rank, (const uint8_t*) pred,
                                                   (const uint8_t*) succ, vocab, anchor, post_softcap, path);
  return ok();
}
