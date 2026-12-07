// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <riscv_vector.h>

#include "iree/builtins/ukernel/arch/riscv_64/common_riscv_64.h"
#include "iree/builtins/ukernel/arch/riscv_64/q5_0_gemm_riscv_64_internal.h"
#include "iree/builtins/ukernel/exported_bits.h"

// Activations f16, weights (q - 16) as exact f16, multiply f16 x f16 with
// f32 accumulate (vfwmacc). The scale d is applied once per 32-weight block
// in f32, so no weight is rounded: sum a*((q-16)*scale) == scale*sum a*(q-16).
// Needs Zvfh and VLEN >= 256 (BPI-F3: 256); the entry point checks both.
//
// This is an outer-product kernel: for a fixed (n0, k1, block), the 32
// weights are unpacked once into two f16 vectors and then reused for every M0
// activation row (one widening FMA per 16 weights and row). The earlier
// dot-product implementation unpacked the weights again for every output
// element; it is kept commented out at the bottom of this file.
//
// Accumulator layout: one f32m2 vector per output row. Lane l holds the sums
// of weight j = l and j = l + 16 of each block (both halves feed the same
// lane), reduced once at the end.

#define IREE_UK_Q5_0_ZVFH_VL 16  // 16 f16 / f32 lanes; needs VLEN >= 256

// f16 block scale -> f32. The generic iree_uk_f16_to_f32 is branchy software
// conversion; this kernel is only selected when Zvfh is available, so use the
// hardware conversion instruction instead (same value for all finite inputs).
static inline float iree_uk_q5_0_zvfh_scale(iree_uk_uint16_t bits) {
  union {
    iree_uk_uint16_t bits;
    _Float16 value;
  } cvt;
  cvt.bits = bits;
  return (float)cvt.value;
}

// Unpacks 16 Q5_0 weights: (qs nibble | qh bit << 4) - 16 as exact f16.
static inline vfloat16m1_t iree_uk_q5_0_zvfh_weights(vuint8mf2_t low,
                                                     vbool16_t high,
                                                     size_t vl) {
  // q = low4 | (high << 4). `high` is a bit mask, so adding 16 where it is
  // set is equivalent; low4 < 16 means there is no carry into the high nibble.
  vuint8mf2_t q = __riscv_vadd_vx_u8mf2_mu(high, low, low, 16, vl);
  vint8mf2_t centered = __riscv_vsub_vx_i8mf2(
      __riscv_vreinterpret_v_u8mf2_i8mf2(q), 16, vl);
  return __riscv_vfwcvt_f_x_v_f16m1(centered, vl);
}

// Computes one M0C x N0 output tile. M0C is a compile-time constant, so the M0
// accumulators stay in vector registers. `a_k1_stride` is the distance between
// consecutive k1 slices in `a` (M0 * K0 for the top-level call, and the
// caller's M0 * K0 when the M0C == 1 body is reused row by row).
#define IREE_UK_DEFINE_Q5_0_TILE_KERNEL(M0C)                                  \
  static void iree_uk_q5_0_tile_m0_##M0C(                                     \
      const iree_uk_uint16_t* restrict a_base,                                \
      const iree_uk_uint16_t* restrict d_n1,                                  \
      const iree_uk_uint8_t* restrict qh_n1,                                  \
      const iree_uk_uint8_t* restrict qs_n1, float* restrict out_tile,        \
      iree_uk_index_t K1, iree_uk_index_t a_k1_stride, int KB, int K0,        \
      int N0, int accumulate) {                                               \
    const size_t vl = IREE_UK_Q5_0_ZVFH_VL;                                   \
    const iree_uk_index_t d_tile = (iree_uk_index_t)N0 * KB;                  \
    const iree_uk_index_t qh_tile = d_tile * 4;                               \
    const iree_uk_index_t qs_tile = d_tile * 16;                              \
    for (int n0 = 0; n0 < N0; ++n0) {                                         \
      vfloat32m2_t vacc0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);                  \
      vfloat32m2_t vacc1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);                  \
      vfloat32m2_t vacc2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);                  \
      vfloat32m2_t vacc3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);                  \
      (void)vacc1;                                                            \
      (void)vacc2;                                                            \
      (void)vacc3;                                                            \
      for (iree_uk_index_t k1 = 0; k1 < K1; ++k1) {                           \
        const iree_uk_uint16_t* d_p = d_n1 + k1 * d_tile + n0 * KB;           \
        const iree_uk_uint8_t* qh_p = qh_n1 + k1 * qh_tile + n0 * KB * 4;     \
        const iree_uk_uint8_t* qs_p = qs_n1 + k1 * qs_tile + n0 * KB * 16;    \
        for (int blk = 0; blk < KB; ++blk) {                                  \
          const float scale = iree_uk_q5_0_zvfh_scale(d_p[blk]);              \
          /* Unpack this block's 32 weights once, reuse for all M0 rows. */   \
          vuint8mf2_t qsv = __riscv_vle8_v_u8mf2(qs_p + blk * 16, vl);        \
          vfloat16m1_t w0 = iree_uk_q5_0_zvfh_weights(                        \
              __riscv_vand_vx_u8mf2(qsv, 0x0F, vl),                           \
              __riscv_vlm_v_b16(qh_p + blk * 4, vl), vl);                     \
          vfloat16m1_t w1 = iree_uk_q5_0_zvfh_weights(                        \
              __riscv_vsrl_vx_u8mf2(qsv, 4, vl),                              \
              __riscv_vlm_v_b16(qh_p + blk * 4 + 2, vl), vl);                 \
          const iree_uk_uint16_t* a_p =                                       \
              a_base + k1 * a_k1_stride + blk * 32;                           \
          {                                                                   \
            vfloat32m2_t b = __riscv_vfmv_v_f_f32m2(0.0f, vl);                \
            b = __riscv_vfwmacc_vv_f32m2(                                     \
                b, __riscv_vle16_v_f16m1((const _Float16*)a_p, vl), w0, vl);  \
            b = __riscv_vfwmacc_vv_f32m2(                                     \
                b, __riscv_vle16_v_f16m1((const _Float16*)(a_p + 16), vl),    \
                w1, vl);                                                      \
            vacc0 = __riscv_vfmacc_vf_f32m2(vacc0, scale, b, vl);             \
          }                                                                   \
          if (M0C > 1) {                                                      \
            const iree_uk_uint16_t* a_p1 = a_p + K0;                          \
            vfloat32m2_t b = __riscv_vfmv_v_f_f32m2(0.0f, vl);                \
            b = __riscv_vfwmacc_vv_f32m2(                                     \
                b, __riscv_vle16_v_f16m1((const _Float16*)a_p1, vl), w0, vl); \
            b = __riscv_vfwmacc_vv_f32m2(                                     \
                b, __riscv_vle16_v_f16m1((const _Float16*)(a_p1 + 16), vl),   \
                w1, vl);                                                      \
            vacc1 = __riscv_vfmacc_vf_f32m2(vacc1, scale, b, vl);             \
          }                                                                   \
          if (M0C > 2) {                                                      \
            const iree_uk_uint16_t* a_p2 = a_p + 2 * K0;                      \
            vfloat32m2_t b = __riscv_vfmv_v_f_f32m2(0.0f, vl);                \
            b = __riscv_vfwmacc_vv_f32m2(                                     \
                b, __riscv_vle16_v_f16m1((const _Float16*)a_p2, vl), w0, vl); \
            b = __riscv_vfwmacc_vv_f32m2(                                     \
                b, __riscv_vle16_v_f16m1((const _Float16*)(a_p2 + 16), vl),   \
                w1, vl);                                                      \
            vacc2 = __riscv_vfmacc_vf_f32m2(vacc2, scale, b, vl);             \
          }                                                                   \
          if (M0C > 3) {                                                      \
            const iree_uk_uint16_t* a_p3 = a_p + 3 * K0;                      \
            vfloat32m2_t b = __riscv_vfmv_v_f_f32m2(0.0f, vl);                \
            b = __riscv_vfwmacc_vv_f32m2(                                     \
                b, __riscv_vle16_v_f16m1((const _Float16*)a_p3, vl), w0, vl); \
            b = __riscv_vfwmacc_vv_f32m2(                                     \
                b, __riscv_vle16_v_f16m1((const _Float16*)(a_p3 + 16), vl),   \
                w1, vl);                                                      \
            vacc3 = __riscv_vfmacc_vf_f32m2(vacc3, scale, b, vl);             \
          }                                                                   \
        }                                                                     \
      }                                                                       \
      {                                                                       \
        float init = accumulate ? out_tile[n0] : 0.0f;                        \
        vfloat32m1_t s = __riscv_vfredusum_vs_f32m2_f32m1(                    \
            vacc0, __riscv_vfmv_s_f_f32m1(init, 1), vl);                      \
        out_tile[n0] = __riscv_vfmv_f_s_f32m1_f32(s);                         \
      }                                                                       \
      if (M0C > 1) {                                                          \
        float init = accumulate ? out_tile[N0 + n0] : 0.0f;                   \
        vfloat32m1_t s = __riscv_vfredusum_vs_f32m2_f32m1(                    \
            vacc1, __riscv_vfmv_s_f_f32m1(init, 1), vl);                      \
        out_tile[N0 + n0] = __riscv_vfmv_f_s_f32m1_f32(s);                    \
      }                                                                       \
      if (M0C > 2) {                                                          \
        float init = accumulate ? out_tile[2 * N0 + n0] : 0.0f;               \
        vfloat32m1_t s = __riscv_vfredusum_vs_f32m2_f32m1(                    \
            vacc2, __riscv_vfmv_s_f_f32m1(init, 1), vl);                      \
        out_tile[2 * N0 + n0] = __riscv_vfmv_f_s_f32m1_f32(s);                \
      }                                                                       \
      if (M0C > 3) {                                                          \
        float init = accumulate ? out_tile[3 * N0 + n0] : 0.0f;               \
        vfloat32m1_t s = __riscv_vfredusum_vs_f32m2_f32m1(                    \
            vacc3, __riscv_vfmv_s_f_f32m1(init, 1), vl);                      \
        out_tile[3 * N0 + n0] = __riscv_vfmv_f_s_f32m1_f32(s);                \
      }                                                                       \
    }                                                                         \
  }

IREE_UK_DEFINE_Q5_0_TILE_KERNEL(1)
IREE_UK_DEFINE_Q5_0_TILE_KERNEL(2)
IREE_UK_DEFINE_Q5_0_TILE_KERNEL(4)

void iree_uk_q5_0_gemm_riscv_64_zvfh(
    const void* a_buffer, iree_uk_index_t a_offset, iree_uk_index_t a_stride0,
    const void* d_buffer, iree_uk_index_t d_offset, iree_uk_index_t d_stride0,
    const void* qh_buffer, iree_uk_index_t qh_offset,
    iree_uk_index_t qh_stride0, const void* qs_buffer,
    iree_uk_index_t qs_offset, iree_uk_index_t qs_stride0, void* out_buffer,
    iree_uk_index_t out_offset, iree_uk_index_t out_stride0, iree_uk_index_t M1,
    iree_uk_index_t N1, iree_uk_index_t K1, iree_uk_int32_t M0,
    iree_uk_int32_t N0, iree_uk_int32_t K0, iree_uk_uint32_t flags) {
  const iree_uk_uint16_t* a = (const iree_uk_uint16_t*)a_buffer + a_offset;
  const iree_uk_uint16_t* d = (const iree_uk_uint16_t*)d_buffer + d_offset;
  const iree_uk_uint8_t* qh = (const iree_uk_uint8_t*)qh_buffer + qh_offset;
  const iree_uk_uint8_t* qs = (const iree_uk_uint8_t*)qs_buffer + qs_offset;
  float* out = (float*)out_buffer + out_offset;
  const int KB = K0 / 32;
  const int accumulate = (flags & IREE_UK_FLAG_Q5_0_GEMM_ACCUMULATE) != 0;
  const iree_uk_index_t a_tile = M0 * K0;

  for (iree_uk_index_t m1 = 0; m1 < M1; ++m1) {
    for (iree_uk_index_t n1 = 0; n1 < N1; ++n1) {
      const iree_uk_uint16_t* a_m1 = a + m1 * a_stride0;
      const iree_uk_uint16_t* d_n1 = d + n1 * d_stride0;
      const iree_uk_uint8_t* qh_n1 = qh + n1 * qh_stride0;
      const iree_uk_uint8_t* qs_n1 = qs + n1 * qs_stride0;
      float* out_tile = out + m1 * out_stride0 + n1 * (M0 * N0);
      switch (M0) {
        case 1:
          iree_uk_q5_0_tile_m0_1(a_m1, d_n1, qh_n1, qs_n1, out_tile, K1,
                                 a_tile, KB, K0, N0, accumulate);
          break;
        case 2:
          iree_uk_q5_0_tile_m0_2(a_m1, d_n1, qh_n1, qs_n1, out_tile, K1,
                                 a_tile, KB, K0, N0, accumulate);
          break;
        case 4:
          iree_uk_q5_0_tile_m0_4(a_m1, d_n1, qh_n1, qs_n1, out_tile, K1,
                                 a_tile, KB, K0, N0, accumulate);
          break;
        default:
          // Other M0 values: reuse the single-row body, one row at a time.
          for (int m0 = 0; m0 < M0; ++m0) {
            iree_uk_q5_0_tile_m0_1(a_m1 + m0 * K0, d_n1, qh_n1, qs_n1,
                                   out_tile + m0 * N0, K1, a_tile, KB, K0, N0,
                                   accumulate);
          }
          break;
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Previous dot-product implementation, kept for reference (disabled).
//
// It recomputed the weight unpacking for every (m0, n0) output element and
// reduced each dot product immediately. Superseded by the outer-product
// kernels above; kept here so the change can be reverted by restoring this
// block and deleting the code above.
//===----------------------------------------------------------------------===//
#if 0
void iree_uk_q5_0_gemm_riscv_64_zvfh(
    const void* a_buffer, iree_uk_index_t a_offset, iree_uk_index_t a_stride0,
    const void* d_buffer, iree_uk_index_t d_offset, iree_uk_index_t d_stride0,
    const void* qh_buffer, iree_uk_index_t qh_offset,
    iree_uk_index_t qh_stride0, const void* qs_buffer,
    iree_uk_index_t qs_offset, iree_uk_index_t qs_stride0, void* out_buffer,
    iree_uk_index_t out_offset, iree_uk_index_t out_stride0, iree_uk_index_t M1,
    iree_uk_index_t N1, iree_uk_index_t K1, iree_uk_int32_t M0,
    iree_uk_int32_t N0, iree_uk_int32_t K0, iree_uk_uint32_t flags) {
  const iree_uk_uint16_t* a  = (const iree_uk_uint16_t*)a_buffer + a_offset;
  const iree_uk_uint16_t* d  = (const iree_uk_uint16_t*)d_buffer + d_offset;
  const iree_uk_uint8_t*  qh = (const iree_uk_uint8_t*)qh_buffer + qh_offset;
  const iree_uk_uint8_t*  qs = (const iree_uk_uint8_t*)qs_buffer + qs_offset;
  float* out = (float*)out_buffer + out_offset;
  const int KB = K0 / 32;
  const int accumulate = (flags & IREE_UK_FLAG_Q5_0_GEMM_ACCUMULATE) != 0;
  const iree_uk_index_t a_tile  = M0 * K0;
  const iree_uk_index_t d_tile  = N0 * KB;
  const iree_uk_index_t qh_tile = N0 * KB * 4;
  const iree_uk_index_t qs_tile = N0 * KB * 16;
  const size_t vl = 16;  // half a Q5_0 block; needs VLEN >= 256

  for (iree_uk_index_t m1 = 0; m1 < M1; ++m1) {
    for (iree_uk_index_t n1 = 0; n1 < N1; ++n1) {
      const iree_uk_uint16_t* a_m1  = a  + m1 * a_stride0;
      const iree_uk_uint16_t* d_n1  = d  + n1 * d_stride0;
      const iree_uk_uint8_t*  qh_n1 = qh + n1 * qh_stride0;
      const iree_uk_uint8_t*  qs_n1 = qs + n1 * qs_stride0;
      float* out_tile = out + m1 * out_stride0 + n1 * (M0 * N0);
      for (int m0 = 0; m0 < M0; ++m0) {
        for (int n0 = 0; n0 < N0; ++n0) {
          float acc = accumulate ? out_tile[m0 * N0 + n0] : 0.0f;
          vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.0f, vl);  // 16 partial sums
          for (iree_uk_index_t k1 = 0; k1 < K1; ++k1) {
            const iree_uk_uint16_t* a_p  = a_m1  + k1 * a_tile  + m0 * K0;
            const iree_uk_uint16_t* d_p  = d_n1  + k1 * d_tile  + n0 * KB;
            const iree_uk_uint8_t*  qh_p = qh_n1 + k1 * qh_tile + n0 * KB * 4;
            const iree_uk_uint8_t*  qs_p = qs_n1 + k1 * qs_tile + n0 * KB * 16;
            for (int blk = 0; blk < KB; ++blk) {
              // float scale = iree_uk_f16_to_f32(d_p[blk]);
              float scale = iree_uk_f16_to_f32(d_p[blk]);
              vfloat32m2_t blk_acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
              for (int j = 0; j < 32; j += 16) {  // j = 0 (weights 0..15), then 16
                // int low4 = (j < 16) ? (qs_p[blk*16 + j] & 0x0F)
                //                     : (qs_p[blk*16 + j - 16] >> 4);
                vuint8mf2_t qsv = __riscv_vle8_v_u8mf2(qs_p + blk * 16, vl);
                vuint8mf2_t low4 = (j < 16) ? __riscv_vand_vx_u8mf2(qsv, 0x0F, vl)
                                            : __riscv_vsrl_vx_u8mf2(qsv, 4, vl);
                // int high = (qh_p[blk*4 + (j >> 3)] >> (j & 7)) & 1;
                // -> 16 high bits as a mask register (lane l = bit l)
                vbool16_t high = __riscv_vlm_v_b16(qh_p + blk * 4 + (j >> 3), vl);
                // int q = low4 | (high << 4);
                vuint8mf2_t q = __riscv_vadd_vx_u8mf2_mu(high, low4, low4, 16, vl);
                // (q - 16) as f16: exact
                vfloat16m1_t w = __riscv_vfwcvt_f_x_v_f16m1(
                    __riscv_vsub_vx_i8mf2(__riscv_vreinterpret_v_u8mf2_i8mf2(q), 16, vl),
                    vl);
                // activations: f16, no conversion
                vfloat16m1_t av = __riscv_vle16_v_f16m1(
                    (const _Float16*)(a_p + blk * 32 + j), vl);
                // blk_acc += a * (q - 16): f16 x f16 -> f32
                blk_acc = __riscv_vfwmacc_vv_f32m2(blk_acc, av, w, vl);
              }
              // acc += scale * block sum (f32)
              vacc = __riscv_vfmacc_vf_f32m2(vacc, scale, blk_acc, vl);
            }
          }
          // acc (old out or 0) + sum of the 16 lanes
          vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m2_f32m1(
              vacc, __riscv_vfmv_s_f_f32m1(acc, 1), vl);
          out_tile[m0 * N0 + n0] = __riscv_vfmv_f_s_f32m1_f32(vsum);
        }
      }
    }
  }
}
#endif  // 0
