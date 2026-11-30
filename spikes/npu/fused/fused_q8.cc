// 32-core dense Q8_0 -> BFP16 gate+up kernel for AMD XDNA 2 (osmos1.7b / LFM3 & Hy4 dense Q8_0):
// Reads raw GGUF Q8_0 weights directly in place (NO host repacking), decodes Q8_0 -> bfp16ebs8 under conv_even,
// computes 8x8 bfp16 block MACs via mm_f32acc, converts C to row-major in place, and drains directly into
// Y_gate[:, 0:N_MAT] and Y_up[:, 0:N_MAT] with full output stride (zero unpack / zero merge copy).
#include <aie_api/aie.hpp>
#include <cstdint>
#include "aie_kernel_utils.h"
#include "../common/fp16.h"
#include "../common/mm_f32.h"

#ifndef N_ROWS
#define N_ROWS 32
#endif
#ifndef M_TILE
#define M_TILE 32
#endif
#ifndef HALVES
#define HALVES 8
#endif
#ifndef K_STEP
#define K_STEP 128
#endif
#ifndef ROWMAJOR
#define ROWMAJOR 0
#endif

constexpr int G_STEP = K_STEP / 32;
constexpr int W_BLK = 34;
constexpr int RS = G_STEP * W_BLK;
constexpr int NB = N_ROWS / 8;
constexpr int ROW_A = M_TILE / 8;
constexpr int COL_A = K_STEP / 8;

alignas(64) static uint8_t Bm[NB * COL_A * 72];

static inline aie::vector<bfloat16, 64> i8_to_bf16_64(const aie::vector<int8, 64> &v,
                                                      const aie::accum<acc32, 64> &magic_i,
                                                      const aie::accum<accfloat, 64> &magic_f) {
  aie::accum<acc32, 64> a;
  a.from_vector(v);
  const aie::accum<acc32, 64> biased = aie::add(a, magic_i);
  return aie::sub(biased.template cast_to<accfloat>(), magic_f).template to_vector<bfloat16>();
}

static void decode_q8_bfp16(const uint8_t *__restrict w_in) {
  const aie::vector<bfloat16, 64> magic_bf = aie::broadcast<int16, 64>((int16)0x4b40).cast_to<bfloat16>();
  aie::accum<accfloat, 64> magic_f;
  magic_f.from_vector(magic_bf);
  const aie::accum<acc32, 64> magic_i = magic_f.template cast_to<acc32>();

  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8 *)Bm);

  AIE_LOOP_MIN_ITERATION_COUNT(2)
  for (int j = 0; j < NB; j++) {
    const uint8_t *w_band = w_in + (j * 8) * RS;
    AIE_LOOP_MIN_ITERATION_COUNT(4)
    for (int g = 0; g < G_STEP; g++) {
#define D(r) aie::broadcast<bfloat16, 8>(fp16_to_bf16_shift((uint16_t)(w_band[(r) * RS + g * W_BLK] | ((uint16_t)w_band[(r) * RS + g * W_BLK + 1] << 8)), 0))
      const aie::vector<bfloat16, 16> d01 = aie::concat(D(0), D(1));
      const aie::vector<bfloat16, 16> d23 = aie::concat(D(2), D(3));
      const aie::vector<bfloat16, 16> d45 = aie::concat(D(4), D(5));
      const aie::vector<bfloat16, 16> d67 = aie::concat(D(6), D(7));
      const aie::vector<bfloat16, 64> dv = aie::concat(aie::concat(d01, d23), aie::concat(d45, d67));
#undef D

      const int off = g * W_BLK + 2;
      const aie::vector<int32, 8> r0 = aie::load_unaligned_v<32>((const int8_t *)(w_band + 0 * RS + off)).cast_to<int32>();
      const aie::vector<int32, 8> r1 = aie::load_unaligned_v<32>((const int8_t *)(w_band + 1 * RS + off)).cast_to<int32>();
      const aie::vector<int32, 8> r2 = aie::load_unaligned_v<32>((const int8_t *)(w_band + 2 * RS + off)).cast_to<int32>();
      const aie::vector<int32, 8> r3 = aie::load_unaligned_v<32>((const int8_t *)(w_band + 3 * RS + off)).cast_to<int32>();
      const aie::vector<int32, 8> r4 = aie::load_unaligned_v<32>((const int8_t *)(w_band + 4 * RS + off)).cast_to<int32>();
      const aie::vector<int32, 8> r5 = aie::load_unaligned_v<32>((const int8_t *)(w_band + 5 * RS + off)).cast_to<int32>();
      const aie::vector<int32, 8> r6 = aie::load_unaligned_v<32>((const int8_t *)(w_band + 6 * RS + off)).cast_to<int32>();
      const aie::vector<int32, 8> r7 = aie::load_unaligned_v<32>((const int8_t *)(w_band + 7 * RS + off)).cast_to<int32>();

      auto [a01, b01] = aie::interleave_zip(r0, r1, 2);
      auto [a23, b23] = aie::interleave_zip(r2, r3, 2);
      auto [a45, b45] = aie::interleave_zip(r4, r5, 2);
      auto [a67, b67] = aie::interleave_zip(r6, r7, 2);

      auto [o0l, o1l] = aie::interleave_zip(a01, a23, 4);
      auto [o0h, o1h] = aie::interleave_zip(a45, a67, 4);
      auto [o2l, o3l] = aie::interleave_zip(b01, b23, 4);
      auto [o2h, o3h] = aie::interleave_zip(b45, b67, 4);

      const aie::vector<bfloat16, 64> f0 = i8_to_bf16_64(aie::concat(o0l, o0h).cast_to<int8>(), magic_i, magic_f);
      const aie::vector<bfloat16, 64> f1 = i8_to_bf16_64(aie::concat(o1l, o1h).cast_to<int8>(), magic_i, magic_f);
      const aie::vector<bfloat16, 64> f2 = i8_to_bf16_64(aie::concat(o2l, o2h).cast_to<int8>(), magic_i, magic_f);
      const aie::vector<bfloat16, 64> f3 = i8_to_bf16_64(aie::concat(o3l, o3h).cast_to<int8>(), magic_i, magic_f);

      out.push(aie::mul(f0, dv).template to_vector<bfp16ebs8>());
      out.push(aie::mul(f1, dv).template to_vector<bfp16ebs8>());
      out.push(aie::mul(f2, dv).template to_vector<bfp16ebs8>());
      out.push(aie::mul(f3, dv).template to_vector<bfp16ebs8>());
    }
  }
}

#if ROWMAJOR
static void c_all_to_rowmajor(float *__restrict C) {
  float *tmp = (float *)Bm;
  constexpr int Z_ALL = (M_TILE * HALVES) / 8;
  for (int z = 0; z < Z_ALL; z++) {
    float *base = C + z * 8 * N_ROWS;
    for (int j = 0; j < NB; j++) {
      const float *src = base + j * 64;
      for (int r = 0; r < 8; r++) {
        aie::store_v(tmp + r * N_ROWS + j * 8, aie::load_v<8>(src + r * 8));
      }
    }
    for (int i = 0; i < 8 * N_ROWS; i += 16) {
      aie::store_v(base + i, aie::load_v<16>(tmp + i));
    }
  }
}
#endif

extern "C" {

void fused_q8_step(const uint8_t *__restrict w_in,
                   const uint8_t *__restrict a_in,
                   float *__restrict c_io,
                   int32_t step_idx,
                   int32_t h_idx) {
  const aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  if (h_idx == 0)
    decode_q8_bfp16(w_in);

  float *c_half = c_io + h_idx * (M_TILE * N_ROWS);
  if (step_idx == 0) {
    const aie::vector<float, 16> z = aie::zeros<float, 16>();
    for (int i = 0; i < M_TILE * N_ROWS; i += 16)
      aie::store_v(c_half + i, z);
  }

  mm_f32acc<ROW_A, COL_A, NB>((const bfp16ebs8 *)a_in, (const bfp16ebs8 *)Bm, c_half);

#if ROWMAJOR
  if (step_idx == ROWMAJOR - 1 && h_idx == HALVES - 1)
    c_all_to_rowmajor(c_io);
#endif
  aie::set_rounding(saved);
}

}  // extern "C"
