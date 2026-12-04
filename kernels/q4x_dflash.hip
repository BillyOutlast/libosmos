// DFlash2's drafter's own steps (include/osmos/gpu/q4x_ops.h's q4x_df_*), F32: its rope, its grouped dynamic
// convolution, its context ring, its windowed attention, its top-k and its candidate selector
#pragma clang fp contract(off) /* each sum in the order its contract writes: the references' bits */
#include <hip/hip_fp16.h>

#include "block.h"
#include "launch.h"
#include "quant.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/qtype.h"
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

struct RingRuns {
  Q4xDfRingRun r[Q4X_DF_RING_RUNS];
  uint32_t n;
};

__global__ void ring_runs_kernel(RingRuns rr, const float* k, const float* v, uint32_t row) {
  const Q4xDfRingRun& rn = rr.r[blockIdx.y];
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) rn.n * row) return;
  const uint64_t t = i / row, d = i % row;
  if (rn.n > rn.ring_rows && t < rn.n - rn.ring_rows) return;
  const uint64_t dst = (uint64_t) (((uint64_t) rn.pos0 + t) % rn.ring_rows) * row + d;
  const uint64_t src = (uint64_t) (rn.t0 + t) * row + d;
  rn.rk[dst] = k[src];
  rn.rv[dst] = v[src];
}

// fused DSpark Markov head: half-wave (16 lanes) per vocabulary row over cols <= 128 (<= 16 chunks of 8 values),
// matching mv::rows_of<T> + ops_add_strided + ops_argmax bit for bit without writing mlog or logits.
constexpr int kMarkovThreads = 256;
constexpr int kHalfWave = 16;
constexpr int kHalfWaves = kMarkovThreads / kHalfWave;
constexpr int kMarkovTile = 4 * kHalfWaves;  // 64 rows per coalesced logits tile
constexpr int kMarkovSplit = 160;            // 4 blocks/CU on 40-CU gfx1151
constexpr int kMarkovMerge = 256;            // power of 2 >= kMarkovSplit for block_argmax
constexpr int kMarkovNone = INT32_MAX;

template <quant::Type T, int NT>
__global__ __launch_bounds__(kMarkovThreads) void markov_part_kernel(const uint8_t* __restrict__ w,
                                                                     const float* __restrict__ x,
                                                                     const float* __restrict__ logits,
                                                                     uint32_t logits_stride, uint32_t rows,
                                                                     uint32_t cols, float* __restrict__ pv,
                                                                     int* __restrict__ pi) {
  __shared__ float lg[NT][kMarkovTile];
  __shared__ float sv[kHalfWaves];
  __shared__ int si[kHalfWaves];
  const uint32_t tid = threadIdx.x;
  const uint32_t hw = tid / kHalfWave, ll = tid % kHalfWave;
  const uint32_t chunks = cols / quant::kChunk;
  float4 xa[NT], xb[NT];
  if (ll < chunks) {
#pragma unroll
    for (int t = 0; t < NT; t++) {
      const float4* xp = (const float4*) (x + (uint64_t) t * cols + ll * quant::kChunk);
      xa[t] = xp[0], xb[t] = xp[1];
    }
  }
  const uint32_t per = (rows + kMarkovSplit - 1) / kMarkovSplit;
  const uint32_t lo = blockIdx.x * per, hi = lo + per < rows ? lo + per : rows;
  float bv[NT];
  int bi[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) bv[t] = -INFINITY, bi[t] = kMarkovNone;
  for (uint32_t r0 = lo; r0 < hi; r0 += kMarkovTile) {
    const uint32_t nr = hi - r0 < kMarkovTile ? hi - r0 : kMarkovTile;
    for (uint32_t i = tid; i < (uint32_t) NT * kMarkovTile; i += kMarkovThreads) {
      const uint32_t t = i / kMarkovTile, off = i % kMarkovTile;
      if (off < nr) lg[t][off] = logits[(uint64_t) t * logits_stride + r0 + off];
    }
    __syncthreads();
#pragma unroll
    for (uint32_t u = 0; u < 4; u++) {
      const uint32_t off = u * kHalfWaves + hw;
      if (off >= nr) break;
      const uint32_t r = r0 + off;
      float vv[quant::kChunk];
      if (ll < chunks) {
        const uint8_t* base = quant::row_base<T>(w, r, cols);
        int k;
        const uint8_t* b = quant::chunk_at<T>(base, r, ll, &k);
        quant::decode<T>(b, k, vv);
      }
#pragma unroll
      for (int t = 0; t < NT; t++) {
        float s = 0.0f;
        if (ll < chunks) {
          const float4 a = xa[t], b = xb[t];
          s = fmaf(vv[0], a.x, s);
          s = fmaf(vv[1], a.y, s);
          s = fmaf(vv[2], a.z, s);
          s = fmaf(vv[3], a.w, s);
          s = fmaf(vv[4], b.x, s);
          s = fmaf(vv[5], b.y, s);
          s = fmaf(vv[6], b.z, s);
          s = fmaf(vv[7], b.w, s);
        }
        // exact parity with mv::rows_of's o=16 shuffle against idle lane (ll + 16)'s +0.0f (-0.0f -> +0.0f)
        s = s + 0.0f;
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (ll == 0) {
          const float c = lg[t][off] + s;
          if (c != c)
            bv[t] = INFINITY, bi[t] = -1;
          else if (bi[t] != -1 && (bi[t] == kMarkovNone || c > bv[t]))
            bv[t] = c, bi[t] = (int) r;
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int t = 0; t < NT; t++) {
    if (ll == 0) sv[hw] = bv[t], si[hw] = bi[t];
    __syncthreads();
    if (tid < kHalfWaves) {
      float v = sv[tid];
      int idx = si[tid];
      for (int o = kHalfWaves / 2; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, o, 32);
        const int oi = __shfl_xor(idx, o, 32);
        if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
      }
      if (tid == 0) pv[(uint64_t) t * kMarkovSplit + blockIdx.x] = v, pi[(uint64_t) t * kMarkovSplit + blockIdx.x] = idx;
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(kMarkovMerge) void markov_merge_kernel(const float* __restrict__ pv,
                                                                    const int* __restrict__ pi,
                                                                    int32_t* __restrict__ out) {
  __shared__ float lds[kMarkovMerge];
  __shared__ int ldi[kMarkovMerge];
  const uint32_t tid = threadIdx.x;
  float v = tid < kMarkovSplit ? pv[(uint64_t) blockIdx.x * kMarkovSplit + tid] : -INFINITY;
  const int idx = tid < kMarkovSplit ? pi[(uint64_t) blockIdx.x * kMarkovSplit + tid] : kMarkovNone;
  const int best = block_argmax<kMarkovMerge>(&v, idx, lds, ldi);
  if (!tid) out[blockIdx.x] = best;
}

template <quant::Type T>
bool launch_markov(const void* w, const float* x, const float* logits, uint32_t logits_stride, uint32_t rows,
                   uint32_t cols, uint32_t n_tok, int32_t* out, void* scratch, hipStream_t s) {
  float* pv = (float*) scratch;
  int* pi = (int*) (pv + (uint64_t) n_tok * kMarkovSplit);
  switch (n_tok) {
#define MK(nt)                                                                                                      \
  case nt:                                                                                                          \
    markov_part_kernel<T, nt><<<kMarkovSplit, kMarkovThreads, 0, s>>>((const uint8_t*) w, x, logits, logits_stride, \
                                                                      rows, cols, pv, pi);                          \
    break;
    MK(1) MK(2) MK(3) MK(4) MK(5) MK(6) MK(7) MK(8)
#undef MK
    default: return false;
  }
  if (!ok()) return false;
  markov_merge_kernel<<<n_tok, kMarkovMerge, 0, s>>>(pv, pi, out);
  return ok();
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

extern "C" bool q4x_df_ring_runs(const Q4xDfRingRun* runs, uint32_t n_runs, const float* k, const float* v,
                                 uint32_t row, void* stream) {
  if (!runs || !k || !v || !n_runs || !row) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].rk || !runs[i].rv || !runs[i].ring_rows || runs[i].pos0 < 0) return false;
  for (uint32_t at = 0; at < n_runs; at += Q4X_DF_RING_RUNS) {
    RingRuns rr = {};
    uint32_t max_n = 0;
    const uint32_t cnt = n_runs - at < Q4X_DF_RING_RUNS ? n_runs - at : Q4X_DF_RING_RUNS;
    for (uint32_t j = 0; j < cnt; j++) {
      rr.r[j] = runs[at + j];
      if (rr.r[j].n > max_n) max_n = rr.r[j].n;
    }
    rr.n = cnt;
    if (!max_n) continue;
    ring_runs_kernel<<<dim3(grid((uint64_t) max_n * row), cnt), kThreads, 0, st(stream)>>>(rr, k, v, row);
    if (!ok()) return false;
  }
  return true;
}

extern "C" uint64_t q4x_df_markov_scratch(uint32_t n_tok) {
  return (uint64_t) n_tok * kMarkovSplit * (sizeof(float) + sizeof(int));
}

extern "C" bool q4x_df_markov_takes(uint32_t type, uint32_t cols, uint32_t n_tok) {
  return (type == QTYPE_Q8_0 || type == QTYPE_BF16) && cols && cols <= Q4X_DF_MARKOV_MAX_COLS && cols % 32 == 0 &&
         n_tok && n_tok <= Q4X_DF_MARKOV_MAX_TOK;
}

extern "C" bool q4x_df_markov_pick(uint32_t type, const void* w, const float* x, const float* logits,
                                   uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok, int32_t* out,
                                   void* scratch, void* stream) {
  if (!q4x_df_markov_takes(type, cols, n_tok) || !w || !x || !logits || !out || !scratch || !rows ||
      rows >= (uint32_t) kMarkovNone || logits_stride < rows)
    return false;
  if (type == QTYPE_Q8_0)
    return launch_markov<quant::kQ8_0>(w, x, logits, logits_stride, rows, cols, n_tok, out, scratch, st(stream));
  return launch_markov<quant::kBF16>(w, x, logits, logits_stride, rows, cols, n_tok, out, scratch, st(stream));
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
