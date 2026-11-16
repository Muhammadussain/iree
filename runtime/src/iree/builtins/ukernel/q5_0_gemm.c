// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/builtins/ukernel/q5_0_gemm.h"

#include "iree/builtins/ukernel/exported_bits.h"

// f16 bits -> float, by hand, so this file needs nothing but common.h.
static float q5_0_f16_to_f32(iree_uk_uint16_t h) {
  iree_uk_uint32_t sign = ((iree_uk_uint32_t)h & 0x8000u) << 16;
  iree_uk_uint32_t exp = (h >> 10) & 0x1Fu;
  iree_uk_uint32_t man = h & 0x3FFu;
  iree_uk_uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;  // +-0
    } else {        // subnormal: renormalize
      exp = 127 - 15 + 1;
      while (!(man & 0x400u)) {
        man <<= 1;
        --exp;
      }
      bits = sign | (exp << 23) | ((man & 0x3FFu) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (man << 13);  // inf / nan
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  union {
    iree_uk_uint32_t u;
    float f;
  } cvt;
  cvt.u = bits;
  return cvt.f;
}

IREE_UK_EXPORT void iree_uk_q5_0_gemm(
    const void* a_buffer, iree_uk_index_t a_offset, iree_uk_index_t a_stride0,
    const void* d_buffer, iree_uk_index_t d_offset, iree_uk_index_t d_stride0,
    const void* qh_buffer, iree_uk_index_t qh_offset,
    iree_uk_index_t qh_stride0, const void* qs_buffer,
    iree_uk_index_t qs_offset, iree_uk_index_t qs_stride0, void* out_buffer,
    iree_uk_index_t out_offset, iree_uk_index_t out_stride0, iree_uk_index_t M1,
    iree_uk_index_t N1, iree_uk_index_t K1, iree_uk_int32_t M0,
    iree_uk_int32_t N0, iree_uk_int32_t K0, iree_uk_uint32_t flags,
    const iree_uk_uint64_t* cpu_data) {
  (void)cpu_data;
  const iree_uk_uint16_t* a = (const iree_uk_uint16_t*)a_buffer + a_offset;
  const iree_uk_uint16_t* d = (const iree_uk_uint16_t*)d_buffer + d_offset;
  const iree_uk_uint8_t* qh = (const iree_uk_uint8_t*)qh_buffer + qh_offset;
  const iree_uk_uint8_t* qs = (const iree_uk_uint8_t*)qs_buffer + qs_offset;
  float* out = (float*)out_buffer + out_offset;

  const int KB = K0 / 32;  // blocks of 32 weights per K tile
  const int accumulate = (flags & IREE_UK_FLAG_Q5_0_GEMM_ACCUMULATE) != 0;

  for (iree_uk_index_t m1 = 0; m1 < M1; ++m1) {
    for (iree_uk_index_t n1 = 0; n1 < N1; ++n1) {
      float* out_tile = out + m1 * out_stride0 + n1 * (M0 * N0);
      for (int m0 = 0; m0 < M0; ++m0) {
        for (int n0 = 0; n0 < N0; ++n0) {
          float acc = accumulate ? out_tile[m0 * N0 + n0] : 0.0f;
          for (iree_uk_index_t k1 = 0; k1 < K1; ++k1) {
            // Start of this (m0 / n0) row inside the k1-th K tile.
            const iree_uk_uint16_t* a_row =
                a + m1 * a_stride0 + k1 * (M0 * K0) + m0 * K0;
            const iree_uk_uint16_t* d_row =
                d + n1 * d_stride0 + k1 * (N0 * KB) + n0 * KB;
            const iree_uk_uint8_t* qh_row =
                qh + n1 * qh_stride0 + k1 * (N0 * KB * 4) + n0 * KB * 4;
            const iree_uk_uint8_t* qs_row =
                qs + n1 * qs_stride0 + k1 * (N0 * KB * 16) + n0 * KB * 16;
            for (int blk = 0; blk < KB; ++blk) {
              float scale = q5_0_f16_to_f32(d_row[blk]);
              const iree_uk_uint8_t* qh_blk = qh_row + blk * 4;   // 32 high bits
              const iree_uk_uint8_t* qs_blk = qs_row + blk * 16;  // 32 nibbles
              const iree_uk_uint16_t* a_blk = a_row + blk * 32;
              for (int j = 0; j < 32; ++j) {
                int low4 = (j < 16) ? (qs_blk[j] & 0x0F) : (qs_blk[j - 16] >> 4);
                int high = (qh_blk[j >> 3] >> (j & 7)) & 1;
                int q = low4 | (high << 4);
                float w = (float)(q - 16) * scale;
                acc += q5_0_f16_to_f32(a_blk[j]) * w;
              }
            }
          }
          out_tile[m0 * N0 + n0] = acc;
        }
      }
    }
  }
}
