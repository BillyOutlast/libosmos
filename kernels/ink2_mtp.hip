// Inkling-2's drafter (DSpark, the RNN Markov head; src/ink2/hip_ink2_draft.c, tools/convert/ink2_mtp_oracle.py): its taps'
// mixtures, its context caches (f16), its attention over a context and a block, its Markov steps. F32 math.
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>

#include "block.h"
#include "launch.h"

extern "C" {
#include "osmos/gpu/ink2_ops.h"
#include "osmos/ink2/mtp.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

__global__ void mix_kernel(const float* taps, uint32_t n_taps, const float* alpha, uint64_t n, uint32_t dim, float* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= n * dim) return;
  const uint64_t t = i / dim, c = i % dim;
  float v = 0.0f;
  for (uint32_t k = 0; k < n_taps; k++) v += alpha[k] * taps[(t * n_taps + k) * dim + c];
  out[i] = v;
}

struct MixPtrs {
  const float* taps[INK2_RUNS_MAX];
};
__global__ void mix_ptrs_kernel(MixPtrs p, uint32_t n_taps, const float* alpha, uint32_t dim, float* out) {
  const uint32_t lane = blockIdx.y, c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const float* t = p.taps[lane];
  float v = 0.0f;
  for (uint32_t k = 0; k < n_taps; k++) v += alpha[k] * t[(uint64_t) k * dim + c];
  out[(uint64_t) lane * dim + c] = v;
}

__global__ void fill_mask_kernel(float* x, const float* mask, uint32_t lanes, uint32_t block, uint32_t dim) {
  const uint32_t m = block - 1;
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) lanes * m * dim) return;
  const uint32_t row = (uint32_t) (i / dim), c = (uint32_t) (i % dim);
  const uint32_t lane = row / m, r = row % m + 1;
  x[((uint64_t) lane * block + r) * dim + c] = mask[c];
}

__global__ void pack_hf_kernel(const float* nrm, const float* f_rnn, uint32_t lanes, uint32_t block, uint32_t steps,
                               uint32_t dim, float* hf, float* head_in) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) lanes * steps * dim) return;
  const uint32_t row = (uint32_t) (i / dim), c = (uint32_t) (i % dim);
  const uint32_t lane = row / steps, r = row % steps;
  const float hv = nrm[((uint64_t) lane * block + r + 1) * dim + c];
  const uint64_t hfo = (uint64_t) row * 2 * dim;
  hf[hfo + c] = hv;
  hf[hfo + dim + c] = f_rnn[(uint64_t) lane * dim + c];
  if (head_in) head_in[(uint64_t) row * dim + c] = hv;
}

__global__ void kv_put_kernel(_Float16* ring, uint32_t ring_rows, const float* x, uint32_t n, uint32_t row, int32_t pos0) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * row) return;
  const uint32_t t = (uint32_t) (i / row), c = (uint32_t) (i % row);
  if (n > ring_rows && t < n - ring_rows) return; /* its slot a newer row's: written once, by the newest */
  ring[(uint64_t) ((uint32_t) (pos0 + (int32_t) t) % ring_rows) * row + c] = (_Float16) x[i];
}

// [state | markov_w1[prev]]: the Markov step's own input (prev on the device: the last step's pick, or the anchor)
__global__ void markov_in_kernel(const float* state, const uint16_t* w1, const int32_t* prev, uint32_t rank, float* vec) {
  const uint32_t i = threadIdx.x + blockIdx.x * kThreads;
  if (i >= 2 * rank) return;
  if (i < rank) {
    vec[i] = state[i];
  } else {
    const uint32_t b = (uint32_t) w1[(uint64_t) (*prev) * rank + (i - rank)] << 16;
    float f;
    __builtin_memcpy(&f, &b, 4);
    vec[i] = f;
  }
}

// the GRU-like step: g, c, o from the step's two projections and the bias; state <- g state + (1 - g) tanh(c)
__global__ void markov_gru_kernel(const float* p, const float* inv, const float* bias, uint32_t rank, float* state,
                                  float* latent) {
  const uint32_t i = threadIdx.x + blockIdx.x * kThreads;
  if (i >= rank) return;
  const float g = sigmoid(p[i] + inv[i] + bias[i]);
  const float c = p[rank + i] + inv[rank + i] + bias[rank + i], o = p[2 * rank + i] + inv[2 * rank + i] + bias[2 * rank + i];
  state[i] = g * state[i] + (1.0f - g) * tanhf(c);
  latent[i] = tanhf(o);
}

// a block's slice of the step's logits (cap tanh((base + corr + fold_b) / cap)): its greatest (the lowest id among
// equals), and the sum of exp(x - that) - each thread's running (its max, its sum rescaled as the max grows), then the
// block's - into part[block] = {max, id's bits, sum}
__global__ void pick_part_kernel(const float* base, const float* corr, const float* fold_b, float cap, uint32_t n,
                                 float* part) {
  __shared__ float lds[kThreads];
  __shared__ int ldi[kThreads];
  const uint32_t per = (n + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * per, hi = lo + per < n ? lo + per : n;
  float m = -INFINITY, sum = 0.0f;
  int id = INT_MAX;
  for (uint32_t i = lo + threadIdx.x; i < hi; i += kThreads) {
    const float x = cap * tanhf((base[i] + corr[i] + fold_b[i]) / cap);
    if (x > m)
      sum = sum * expf(m - x) + 1.0f, m = x, id = (int) i;
    else
      sum += expf(x - m);
  }
  float bm = m;
  const int bid = block_argmax<kThreads>(&bm, id, lds, ldi);
  sum = block_sum<kThreads>(m == -INFINITY ? 0.0f : sum * expf(m - bm), lds);
  if (!threadIdx.x) {
    part[3 * blockIdx.x] = bm, part[3 * blockIdx.x + 2] = sum;
    __builtin_memcpy(&part[3 * blockIdx.x + 1], &bid, 4);
  }
}

// the blocks' parts merged: the greatest (the lowest id among equals) and its probability, 1 / sum exp(x - max)
constexpr uint32_t kPickBlocks = 80;  // gfx1151's 40 CUs, two blocks each: every CU's bandwidth on the logits
__global__ void pick_merge_kernel(const float* part, uint32_t blocks, int32_t* id, float* p) {
  __shared__ float lds[kThreads];
  __shared__ int ldi[kThreads];
  const uint32_t b = threadIdx.x;
  float m = b < blocks ? part[3 * b] : -INFINITY, s = b < blocks ? part[3 * b + 2] : 0.0f;
  int i = INT_MAX;
  if (b < blocks) __builtin_memcpy(&i, &part[3 * b + 1], 4);
  float bm = m;
  const int best = block_argmax<kThreads>(&bm, i, lds, ldi);
  const float sum = block_sum<kThreads>(m == -INFINITY ? 0.0f : s * expf(m - bm), lds);
  if (!threadIdx.x) *id = best, *p = 1.0f / sum;
}
static_assert(kPickBlocks <= kThreads, "a merge thread a block");

// an output row's block of 32 (row c, values r0 .. r0 + 31 of in's column c) as ggml's Q8_0 reference quantizes it:
// d = amax / 127 (f16), q = round(x / d) (half away from zero)
constexpr uint32_t kQ8 = 32, kQ8Bytes = 34;
__global__ void transpose_q8_0_kernel(const float* in, uint32_t rows, uint32_t cols, uint8_t* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x, blocks = rows / kQ8;
  if (i >= blocks * cols) return;
  const uint32_t c = (uint32_t) (i / blocks), r0 = (uint32_t) (i % blocks) * kQ8;
  uint8_t* b = out + i * kQ8Bytes;
  const _Float16 dh = (_Float16) q8_0_block<kQ8>(in + (uint64_t) r0 * cols + c, cols, b + 2);
  __builtin_memcpy(b, &dh, 2);
}

__global__ void markov_in_many_kernel(const float* state, const uint16_t* w1, const int32_t* prev, uint32_t prev_stride,
                                      uint32_t rank, float* vec) {
  const uint32_t lane = blockIdx.y, i = threadIdx.x + blockIdx.x * kThreads;
  if (i >= 2 * rank) return;
  float* vo = vec + (uint64_t) lane * 2 * rank;
  if (i < rank) {
    vo[i] = state[(uint64_t) lane * rank + i];
  } else {
    const int32_t tok = prev[(uint64_t) lane * prev_stride];
    const uint32_t b = (uint32_t) w1[(uint64_t) tok * rank + (i - rank)] << 16;
    float f;
    __builtin_memcpy(&f, &b, 4);
    vo[i] = f;
  }
}

__global__ void markov_gru_many_kernel(const float* p, const float* inv, uint32_t inv_stride, const float* bias,
                                       uint32_t rank, float* state, float* latent) {
  const uint32_t lane = blockIdx.y, i = threadIdx.x + blockIdx.x * kThreads;
  if (i >= rank) return;
  const float* pl = p + (uint64_t) lane * 3 * rank;
  const float* il = inv + (uint64_t) lane * inv_stride;
  float* sl = state + (uint64_t) lane * rank;
  const float g = sigmoid(pl[i] + il[i] + bias[i]);
  const float c = pl[rank + i] + il[rank + i] + bias[rank + i],
              o = pl[2 * rank + i] + il[2 * rank + i] + bias[2 * rank + i];
  sl[i] = g * sl[i] + (1.0f - g) * tanhf(c);
  latent[(uint64_t) lane * rank + i] = tanhf(o);
}

__global__ void pick_part_many_kernel(const float* base, uint32_t base_stride, const float* corr, uint32_t corr_stride,
                                      const float* fold_b, float cap, uint32_t n, float* part) {
  __shared__ float lds[kThreads];
  __shared__ int ldi[kThreads];
  const uint32_t lane = blockIdx.y;
  const float* bl = base + (uint64_t) lane * base_stride;
  const float* cl = corr + (uint64_t) lane * corr_stride;
  float* pl = part + (uint64_t) lane * 3 * gridDim.x;
  const uint32_t per = (n + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * per, hi = lo + per < n ? lo + per : n;
  float m = -INFINITY, sum = 0.0f;
  int id = INT_MAX;
  for (uint32_t i = lo + threadIdx.x; i < hi; i += kThreads) {
    const float x = cap * tanhf((bl[i] + cl[i] + fold_b[i]) / cap);
    if (x > m)
      sum = sum * expf(m - x) + 1.0f, m = x, id = (int) i;
    else
      sum += expf(x - m);
  }
  float bm = m;
  const int bid = block_argmax<kThreads>(&bm, id, lds, ldi);
  sum = block_sum<kThreads>(m == -INFINITY ? 0.0f : sum * expf(m - bm), lds);
  if (!threadIdx.x) {
    pl[3 * blockIdx.x] = bm, pl[3 * blockIdx.x + 2] = sum;
    __builtin_memcpy(&pl[3 * blockIdx.x + 1], &bid, 4);
  }
}

__global__ void pick_merge_many_kernel(const float* part, uint32_t blocks, int32_t* id, uint32_t id_stride, float* p,
                                       uint32_t p_stride) {
  __shared__ float lds[kThreads];
  __shared__ int ldi[kThreads];
  const uint32_t lane = blockIdx.x, b = threadIdx.x;
  const float* pl = part + (uint64_t) lane * 3 * blocks;
  float m = b < blocks ? pl[3 * b] : -INFINITY, s = b < blocks ? pl[3 * b + 2] : 0.0f;
  int i = INT_MAX;
  if (b < blocks) __builtin_memcpy(&i, &pl[3 * b + 1], 4);
  float bm = m;
  const int best = block_argmax<kThreads>(&bm, i, lds, ldi);
  const float sum = block_sum<kThreads>(m == -INFINITY ? 0.0f : s * expf(m - bm), lds);
  if (!threadIdx.x) id[(uint64_t) lane * id_stride] = best, p[(uint64_t) lane * p_stride] = 1.0f / sum;
}

}  // namespace

extern "C" bool ink2_mtp_mix(const float* taps, uint32_t n_taps, const float* alpha, uint32_t n, uint32_t dim, float* out,
                             void* stream) {
  if (!taps || !alpha || !out || !n || !dim || !n_taps) return false;
  mix_kernel<<<grid((uint64_t) n * dim), kThreads, 0, st(stream)>>>(taps, n_taps, alpha, n, dim, out);
  return ok();
}

extern "C" bool ink2_mtp_mix_ptrs(const float* const* taps, uint32_t lanes, uint32_t n_taps, const float* alpha,
                                  uint32_t dim, float* out, void* stream) {
  if (!taps || !lanes || !n_taps || !alpha || !dim || !out) return false;
  for (uint32_t i = 0; i < lanes; i++)
    if (!taps[i]) return false;
  if (lanes == 1) return ink2_mtp_mix(taps[0], n_taps, alpha, 1, dim, out, stream);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < lanes; a += INK2_RUNS_MAX) {
    const uint32_t c = lanes - a < INK2_RUNS_MAX ? lanes - a : INK2_RUNS_MAX;
    MixPtrs p{};
    for (uint32_t i = 0; i < c; i++) p.taps[i] = taps[a + i];
    mix_ptrs_kernel<<<dim3(grid(dim), c), kThreads, 0, ss>>>(p, n_taps, alpha, dim, out + (uint64_t) a * dim);
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool ink2_mtp_fill_mask(float* x, const float* mask, uint32_t lanes, uint32_t block, uint32_t dim,
                                   void* stream) {
  if (!x || !mask || !lanes || block < 2 || !dim) return false;
  fill_mask_kernel<<<grid((uint64_t) lanes * (block - 1) * dim), kThreads, 0, st(stream)>>>(x, mask, lanes, block, dim);
  return ok();
}

extern "C" bool ink2_mtp_pack_hf(const float* nrm, const float* f_rnn, uint32_t lanes, uint32_t block, uint32_t steps,
                                 uint32_t dim, float* hf, float* head_in, void* stream) {
  if (!nrm || !f_rnn || !lanes || !steps || steps + 1 > block || !dim || !hf) return false;
  pack_hf_kernel<<<grid((uint64_t) lanes * steps * dim), kThreads, 0, st(stream)>>>(nrm, f_rnn, lanes, block, steps,
                                                                                     dim, hf, head_in);
  return ok();
}

extern "C" bool ink2_mtp_kv_put(uint16_t* ring, uint32_t ring_rows, const float* x, uint32_t n, uint32_t row, int32_t pos0,
                                void* stream) {
  if (!ring || !x || !n || !row || !ring_rows) return false;
  kv_put_kernel<<<grid((uint64_t) n * row), kThreads, 0, st(stream)>>>((_Float16*) ring, ring_rows, x, n, row, pos0);
  return ok();
}

extern "C" bool ink2_mtp_markov_in(const float* state, const uint16_t* w1, const int32_t* prev, uint32_t rank, float* vec,
                                   void* stream) {
  markov_in_kernel<<<grid(2 * rank), kThreads, 0, st(stream)>>>(state, w1, prev, rank, vec);
  return ok();
}

extern "C" bool ink2_mtp_markov_in_many(const float* state, const uint16_t* w1, const int32_t* prev,
                                        uint32_t prev_stride, uint32_t lanes, uint32_t rank, float* vec, void* stream) {
  if (!state || !w1 || !prev || !lanes || !rank || !vec) return false;
  if (lanes == 1) return ink2_mtp_markov_in(state, w1, prev, rank, vec, stream);
  markov_in_many_kernel<<<dim3(grid(2 * rank), lanes), kThreads, 0, st(stream)>>>(state, w1, prev, prev_stride, rank, vec);
  return ok();
}

extern "C" bool ink2_mtp_markov_gru(const float* p, const float* inv, const float* bias, uint32_t rank, float* state,
                                    float* latent, void* stream) {
  markov_gru_kernel<<<grid(rank), kThreads, 0, st(stream)>>>(p, inv, bias, rank, state, latent);
  return ok();
}

extern "C" bool ink2_mtp_markov_gru_many(const float* p, const float* inv, uint32_t inv_stride, const float* bias,
                                         uint32_t lanes, uint32_t rank, float* state, float* latent, void* stream) {
  if (!p || !inv || !bias || !lanes || !rank || !state || !latent || inv_stride < 3 * rank) return false;
  if (lanes == 1) return ink2_mtp_markov_gru(p, inv, bias, rank, state, latent, stream);
  markov_gru_many_kernel<<<dim3(grid(rank), lanes), kThreads, 0, st(stream)>>>(p, inv, inv_stride, bias, rank, state,
                                                                               latent);
  return ok();
}

extern "C" uint64_t ink2_mtp_pick_scratch(void) { return 3ull * kPickBlocks * sizeof(float); }

extern "C" bool ink2_mtp_markov_pick(const float* base, const float* corr, const float* fold_b, float cap, uint32_t n,
                                     float* scratch, int32_t* id, float* p, void* stream) {
  if (!base || !corr || !fold_b || !scratch || !id || !p || !n || n > (uint32_t) INT_MAX || !(cap > 0)) return false;
  pick_part_kernel<<<kPickBlocks, kThreads, 0, st(stream)>>>(base, corr, fold_b, cap, n, scratch);
  pick_merge_kernel<<<1, kThreads, 0, st(stream)>>>(scratch, kPickBlocks, id, p);
  return ok();
}

extern "C" bool ink2_mtp_markov_pick_many(const float* base, uint32_t base_stride, const float* corr,
                                          uint32_t corr_stride, const float* fold_b, float cap, uint32_t n,
                                          uint32_t lanes, float* scratch, int32_t* id, uint32_t id_stride, float* p,
                                          uint32_t p_stride, void* stream) {
  if (!base || !corr || !fold_b || !scratch || !id || !p || !n || n > (uint32_t) INT_MAX || !(cap > 0) || !lanes ||
      base_stride < n || corr_stride < n)
    return false;
  if (lanes == 1) return ink2_mtp_markov_pick(base, corr, fold_b, cap, n, scratch, id, p, stream);
  pick_part_many_kernel<<<dim3(kPickBlocks, lanes), kThreads, 0, st(stream)>>>(base, base_stride, corr, corr_stride,
                                                                               fold_b, cap, n, scratch);
  if (!ok()) return false;
  pick_merge_many_kernel<<<lanes, kThreads, 0, st(stream)>>>(scratch, kPickBlocks, id, id_stride, p, p_stride);
  return ok();
}

extern "C" bool ink2_transpose_q8_0(const float* in, uint32_t rows, uint32_t cols, void* out, void* stream) {
  if (!in || !out || !rows || rows % kQ8 || !cols) return false;
  transpose_q8_0_kernel<<<grid((uint64_t) rows / kQ8 * cols), kThreads, 0, st(stream)>>>(in, rows, cols, (uint8_t*) out);
  return ok();
}
