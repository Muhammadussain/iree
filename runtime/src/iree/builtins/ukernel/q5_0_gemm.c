// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/builtins/ukernel/q5_0_gemm.h"

#include "iree/builtins/ukernel/exported_bits.h"

IREE_UK_EXPORT void iree_uk_q5_0_gemm(
    const void* a_buffer, iree_uk_index_t a_offset,
    const void* d_buffer, iree_uk_index_t d_offset,
    const void* qh_buffer, iree_uk_index_t qh_offset,
    const void* qs_buffer, iree_uk_index_t qs_offset,
    void* out_buffer, iree_uk_index_t out_offset,
    iree_uk_index_t K1, iree_uk_int32_t M0, iree_uk_int32_t N0,
    iree_uk_int32_t K0, iree_uk_uint32_t flags,
    const iree_uk_uint64_t* cpu_data) {
  (void)cpu_data;

  // Buffers ko sahi type mein badlo aur offset lagao.
  const iree_uk_uint16_t* a  = (const iree_uk_uint16_t*)a_buffer + a_offset;
  const iree_uk_uint16_t* d  = (const iree_uk_uint16_t*)d_buffer + d_offset;
  const iree_uk_uint8_t*  qh = (const iree_uk_uint8_t*)qh_buffer + qh_offset;
  const iree_uk_uint8_t*  qs = (const iree_uk_uint8_t*)qs_buffer + qs_offset;
  float* out = (float*)out_buffer + out_offset;

  const int KB = K0 / 32;  // ek K-tile mein 32-weight blocks
  const int accumulate = (flags & IREE_UK_FLAG_Q5_0_GEMM_ACCUMULATE) != 0;

  // Ek K-tile mein har tensor ka size.
  const iree_uk_index_t a_tile  = M0 * K0;
  const iree_uk_index_t d_tile  = N0 * KB;
  const iree_uk_index_t qh_tile = N0 * KB * 4;
  const iree_uk_index_t qs_tile = N0 * KB * 16;

  for (int m0 = 0; m0 < M0; ++m0) {
    for (int n0 = 0; n0 < N0; ++n0) {
      float acc = accumulate ? out[m0 * N0 + n0] : 0.0f;

      for (iree_uk_index_t k1 = 0; k1 < K1; ++k1) {
        // Is K-tile mein (m0, n0) ki row ka start.
        const iree_uk_uint16_t* a_p  = a  + k1 * a_tile  + m0 * K0;
        const iree_uk_uint16_t* d_p  = d  + k1 * d_tile  + n0 * KB;
        const iree_uk_uint8_t*  qh_p = qh + k1 * qh_tile + n0 * KB * 4;
        const iree_uk_uint8_t*  qs_p = qs + k1 * qs_tile + n0 * KB * 16;

        for (int k = 0; k < K0; ++k) {
          int blk = k >> 5;  // 32-element block number
          int j   = k & 31;  // block ke andar position

          float scale = iree_uk_f16_to_f32(d_p[blk]);
          int low4 = (j < 16) ? (qs_p[blk * 16 + j] & 0x0F)
                              : (qs_p[blk * 16 + j - 16] >> 4);
          int high = (qh_p[blk * 4 + (j >> 3)] >> (j & 7)) & 1;
          int q = low4 | (high << 4);

          acc += iree_uk_f16_to_f32(a_p[k]) * ((float)(q - 16) * scale);
        }
      }

      out[m0 * N0 + n0] = acc;
    }
  }
}


// IREE_UK_EXPORT void iree_uk_q5_0_gemm(
//     const void* a_buffer, iree_uk_index_t a_offset,
//     const void* d_buffer, iree_uk_index_t d_offset,
//     const void* qh_buffer, iree_uk_index_t qh_offset,
//     const void* qs_buffer, iree_uk_index_t qs_offset,
//     void* out_buffer, iree_uk_index_t out_offset,
//     iree_uk_index_t K1, iree_uk_int32_t M0, iree_uk_int32_t N0,
//     iree_uk_int32_t K0, iree_uk_uint32_t flags,
//     const iree_uk_uint64_t* cpu_data) {
//   (void)cpu_data;
//   const iree_uk_uint16_t* a = (const iree_uk_uint16_t*)a_buffer + a_offset;
//   const iree_uk_uint16_t* d = (const iree_uk_uint16_t*)d_buffer + d_offset;
//   const iree_uk_uint8_t* qh = (const iree_uk_uint8_t*)qh_buffer + qh_offset;
//   const iree_uk_uint8_t* qs = (const iree_uk_uint8_t*)qs_buffer + qs_offset;
//   float* out_tile = (float*)out_buffer + out_offset;

//   const int KB = K0 / 32;  // blocks of 32 weights per K tile
//   const int accumulate = (flags & IREE_UK_FLAG_Q5_0_GEMM_ACCUMULATE) != 0;

//   for (int m0 = 0; m0 < M0; ++m0) {
//     for (int n0 = 0; n0 < N0; ++n0) {
//       float acc = accumulate ? out_tile[m0 * N0 + n0] : 0.0f;
//       for (iree_uk_index_t k1 = 0; k1 < K1; ++k1) {
//         // Start of this (m0 / n0) row inside the k1-th K tile.
//         const iree_uk_uint16_t* a_row = a + k1 * (M0 * K0) + m0 * K0;
//         const iree_uk_uint16_t* d_row = d + k1 * (N0 * KB) + n0 * KB;
//         const iree_uk_uint8_t* qh_row = qh + k1 * (N0 * KB * 4) + n0 * KB * 4;
//         const iree_uk_uint8_t* qs_row = qs + k1 * (N0 * KB * 16) + n0 * KB * 16;
//         for (int blk = 0; blk < KB; ++blk) {
//           float scale = iree_uk_f16_to_f32(d_row[blk]);
//           const iree_uk_uint8_t* qh_blk = qh_row + blk * 4;   // 32 high bits
//           const iree_uk_uint8_t* qs_blk = qs_row + blk * 16;  // 32 nibbles
//           const iree_uk_uint16_t* a_blk = a_row + blk * 32;
//           for (int j = 0; j < 32; ++j) {
//             int low4 = (j < 16) ? (qs_blk[j] & 0x0F) : (qs_blk[j - 16] >> 4);
//             int high = (qh_blk[j >> 3] >> (j & 7)) & 1;
//             int q = low4 | (high << 4);
//             float w = (float)(q - 16) * scale;
//             acc += iree_uk_f16_to_f32(a_blk[j]) * w;
//           }
//         }
//       }
//       out_tile[m0 * N0 + n0] = acc;
//     }
//   }
// }

// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// #include "iree/builtins/ukernel/q5_0_gemm.h"

// #include "iree/builtins/ukernel/exported_bits.h"

// IREE_UK_EXPORT void iree_uk_q5_0_gemm(
//     const void* a_buffer, iree_uk_index_t a_offset, iree_uk_index_t a_stride0,
//     const void* d_buffer, iree_uk_index_t d_offset, iree_uk_index_t d_stride0,
//     const void* qh_buffer, iree_uk_index_t qh_offset,
//     iree_uk_index_t qh_stride0, const void* qs_buffer,
//     iree_uk_index_t qs_offset, iree_uk_index_t qs_stride0, void* out_buffer,
//     iree_uk_index_t out_offset, iree_uk_index_t out_stride0, iree_uk_index_t M1,
//     iree_uk_index_t N1, iree_uk_index_t K1, iree_uk_int32_t M0,
//     iree_uk_int32_t N0, iree_uk_int32_t K0, iree_uk_uint32_t flags,
//     const iree_uk_uint64_t* cpu_data) {
//   (void)cpu_data;

//   // Buffers ko sahi type mein badlo aur offset lagao.
//   const iree_uk_uint16_t* a  = (const iree_uk_uint16_t*)a_buffer + a_offset;
//   const iree_uk_uint16_t* d  = (const iree_uk_uint16_t*)d_buffer + d_offset;
//   const iree_uk_uint8_t*  qh = (const iree_uk_uint8_t*)qh_buffer + qh_offset;
//   const iree_uk_uint8_t*  qs = (const iree_uk_uint8_t*)qs_buffer + qs_offset;
//   float* out = (float*)out_buffer + out_offset;

//   const int KB = K0 / 32;  // ek K-tile mein 32-weight blocks
//   const int accumulate = (flags & IREE_UK_FLAG_Q5_0_GEMM_ACCUMULATE) != 0;

//   // Ek K-tile mein har tensor ka size.
//   const iree_uk_index_t a_tile  = M0 * K0;
//   const iree_uk_index_t d_tile  = N0 * KB;
//   const iree_uk_index_t qh_tile = N0 * KB * 4;
//   const iree_uk_index_t qs_tile = N0 * KB * 16;

//   for (iree_uk_index_t m1 = 0; m1 < M1; ++m1) {
//     for (iree_uk_index_t n1 = 0; n1 < N1; ++n1) {
//       // Is (m1, n1) output tile ke liye har tensor ka start.
//       float* out_tile = out + m1 * out_stride0 + n1 * (M0 * N0);
//       const iree_uk_uint16_t* a_m1  = a  + m1 * a_stride0;   // m1 ke saath badhta hai
//       const iree_uk_uint16_t* d_n1  = d  + n1 * d_stride0;   // n1 ke saath badhte hain
//       const iree_uk_uint8_t*  qh_n1 = qh + n1 * qh_stride0;
//       const iree_uk_uint8_t*  qs_n1 = qs + n1 * qs_stride0;

//       for (int m0 = 0; m0 < M0; ++m0) {
//         for (int n0 = 0; n0 < N0; ++n0) {
//           float acc = accumulate ? out_tile[m0 * N0 + n0] : 0.0f;

//           for (iree_uk_index_t k1 = 0; k1 < K1; ++k1) {
//             // Is K-tile mein (m0, n0) ki row ka start.
//             const iree_uk_uint16_t* a_p  = a_m1  + k1 * a_tile  + m0 * K0;
//             const iree_uk_uint16_t* d_p  = d_n1  + k1 * d_tile  + n0 * KB;
//             const iree_uk_uint8_t*  qh_p = qh_n1 + k1 * qh_tile + n0 * KB * 4;
//             const iree_uk_uint8_t*  qs_p = qs_n1 + k1 * qs_tile + n0 * KB * 16;

//             for (int k = 0; k < K0; ++k) {
//               int blk = k >> 5;  // 32-element block number
//               int j   = k & 31;  // block ke andar position

//               float scale = iree_uk_f16_to_f32(d_p[blk]);
//               int low4 = (j < 16) ? (qs_p[blk * 16 + j] & 0x0F)
//                                   : (qs_p[blk * 16 + j - 16] >> 4);
//               int high = (qh_p[blk * 4 + (j >> 3)] >> (j & 7)) & 1;
//               int q = low4 | (high << 4);

//               acc += iree_uk_f16_to_f32(a_p[k]) * ((float)(q - 16) * scale);
//             }
//           }

//           out_tile[m0 * N0 + n0] = acc;
//         }
//       }
//     }
//   }
// }