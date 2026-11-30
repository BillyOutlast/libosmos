/* the NPU's routed-expert kernel's input and output on the GPU's side (kernels/npu_pack.hip): an expert's part of
   NPU_TOKENS tokens in, its gate and up out. the layouts are the kernel's (spikes/npu/fused/fused_ds.py) */
#ifndef OSMOS_GPU_NPU_PACK_H
#define OSMOS_GPU_NPU_PACK_H

#include <stdbool.h>
#include <stdint.h>

#define NPU_TOKENS 128u /* a part's tokens: two 64-row halves */
#define NPU_CORES 32u

/* a part's A stream: [K-step of 256][64-row half][K half of 128], each piece 64 x 128 values as bfp16ebs8 (blocks of
   8: an exponent byte, 8 int8 mantissas) in the mmul's sub-tile order (8 rows x 8 values, raster); K * 9 bytes */
static inline uint64_t npu_a_bytes(uint32_t K) { return (uint64_t)NPU_TOKENS * K * 9 / 8; }

/* parts' A streams, one after another: part p's token t the row tok[p * NPU_TOKENS + t] of x (f32, K wide; -1 a zero
   row). each block of 8 rounded to nearest, ties to even, at its largest value's exponent, the exponent raised by
   one where a mantissa would round past 127 (as the core converts) */
bool npu_pack_a(const float *x, uint32_t K, const int32_t *tok, uint32_t parts, uint8_t *dst, void *stream);

/* parts' A from mm's f16 activations (tiled as WMMA reads them, mm.h's x16_at: Qwen's swiglu output, its down's input -
   x16 slots, rows[] each part's), halves: the pieces in 128-value K halves ([K half][token half]: its down's K 640 no
   whole 256), else as npu_pack_a's */
bool npu_pack_a_x16(const void *x16, uint32_t K, const int32_t *rows, uint32_t parts, bool halves, uint8_t *dst,
                    void *stream);

/* Qwen's NPU parts (src/q4x: its tables built on the GPU, q4x_expert_tiles): a taken entry's weights (gate, up, down),
   where its rows go (ga / up at yg floats, y at yd), and how many valid rows it holds in [1, NPU_TOKENS] */
typedef struct NpuPart
{
  const void *gate, *up, *down;
  uint32_t yg, yd, valid;
} NpuPart;
#define NPU_SELECT_MAX 1024u /* a layer's most static-assigned parts across a 4,096-token step (never overflows) */

/* A partial (< NPU_TOKENS) NPU part's safe tail copy: copies `rows` contiguous rows of width `cols` from
   the NPU tail staging slot src0 -> dst0 (and src1 -> dst1 when non-NULL, for gate + up) without clobbering
   adjacent rows in ga/upr/ye. */
typedef struct NpuTailCopy
{
  const float *src0, *src1;
  float *dst0, *dst1;
  uint32_t rows;
} NpuTailCopy;

bool npu_copy_tail(const NpuTailCopy *copies, uint32_t n_copies, uint32_t cols, void *stream);

/* Dense Q8_0 NPU input pack (spikes/npu/fused/fused_q8.py): packs n contiguous rows of x (f32, K wide, K % 128 == 0)
   into ceil(n / 256) slices of 256 x K bfp16ebs8 (rows >= n padded with 0.0f), with [K/128][256/m_tile] pieces of
   m_tile x 128 in 8x8 sub-tile raster order. */
bool npu_pack_a_dense(const float *x, uint32_t n, uint32_t K, uint32_t m_tile, uint8_t *dst, void *stream);

/* Legacy whole-128 selection (kept for unit test compatibility) */
bool npu_select_q4x(int32_t *cnt, uint32_t first, uint32_t count, uint32_t want, const void *const *ptr,
                    uint32_t entries, const uint32_t *xg, const uint32_t *yg, const uint32_t *xd, const uint32_t *yd,
                    const int32_t *gidx, uint32_t D, uint32_t ff, NpuPart *sel, uint32_t *n_sel, int32_t *tok,
                    int32_t *slot, void *stream);

/* Deterministic static expert-ID selection over ALL entries [0, entries) of Qwen's expert tables:
   takes every live entry (cnt[en] > 0, whether full 128 or partial < 128) belonging to an expert e in [0, n_exp)
   satisfying ((e + 1) * k) / n_exp > (e * k) / n_exp (using off[0..3*n_exp-1] from q4x_expert_tiles to map yg -> e).
   Zeroes cnt[en] so mm_group skips it, records NpuPart with exact valid count, fills tok/slot padded with -1 up to
   max(n_sel, pad_parts) parts (capped at cap parts). Pure function of (e, n_exp, k) — 100% split & batch invariant! */
bool npu_select_q4x_static(int32_t *cnt, uint32_t entries, const int32_t *off, uint32_t n_exp, uint32_t k,
                           uint32_t pad_parts, uint32_t cap, const void *const *ptr, const uint32_t *xg,
                           const uint32_t *yg, const uint32_t *xd, const uint32_t *yd, const int32_t *gidx, uint32_t D,
                           uint32_t ff, NpuPart *sel, uint32_t *n_sel, int32_t *tok, int32_t *slot, void *stream);

#endif
