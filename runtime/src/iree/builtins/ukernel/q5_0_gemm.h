// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_BUILTINS_UKERNEL_Q5_0_GEMM_H_
#define IREE_BUILTINS_UKERNEL_Q5_0_GEMM_H_

#include "iree/builtins/ukernel/common.h"

// Packed Q5_0 GEMM:  out (+)= sum over k of  a * ((q - 16) * d)
//   a   [M1,K1,M0,K0]    f16        d  [N1,K1,N0,KB]     f16 (KB = K0/32)
//   qh  [N1,K1,N0,KB*4]  u8         qs [N1,K1,N0,KB*16]  u8
//   out [M1,N1,M0,N0]    f32
// Each operand comes as (buffer, offset, stride0). Offset and stride0 count
// elements; stride0 is the distance between two steps of the outermost
// dimension. Inner dimensions are contiguous.
IREE_UK_EXPORT void iree_uk_q5_0_gemm(
    const void* a_buffer, iree_uk_index_t a_offset, iree_uk_index_t a_stride0,
    const void* d_buffer, iree_uk_index_t d_offset, iree_uk_index_t d_stride0,
    const void* qh_buffer, iree_uk_index_t qh_offset,iree_uk_index_t qh_stride0,
    const void* qs_buffer,iree_uk_index_t qs_offset, iree_uk_index_t qs_stride0,
     void* out_buffer,iree_uk_index_t out_offset, iree_uk_index_t out_stride0,
    iree_uk_index_t M1,iree_uk_index_t N1, iree_uk_index_t K1, iree_uk_int32_t M0,
    iree_uk_int32_t N0, iree_uk_int32_t K0, iree_uk_uint32_t flags,
    const iree_uk_uint64_t* cpu_data);

#endif  // IREE_BUILTINS_UKERNEL_Q5_0_GEMM_H_

// // Copyright 2026 The IREE Authors
// //
// // Licensed under the Apache License v2.0 with LLVM Exceptions.
// // See https://llvm.org/LICENSE.txt for license information.
// // SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// #ifndef IREE_BUILTINS_UKERNEL_Q5_0_GEMM_H_
// #define IREE_BUILTINS_UKERNEL_Q5_0_GEMM_H_

// #include "iree/builtins/ukernel/common.h"

// // Packed Q5_0 GEMM:  out (+)= sum over k of  a * ((q - 16) * d)
// //   a   [M1,K1,M0,K0]    f16        d  [N1,K1,N0,KB]     f16 (KB = K0/32)
// //   qh  [N1,K1,N0,KB*4]  u8         qs [N1,K1,N0,KB*16]  u8
// //   out [M1,N1,M0,N0]    f32
// // Each operand comes as (buffer, offset, stride0). Offset and stride0 count
// // elements; stride0 is the distance between two steps of the outermost
// // dimension. Inner dimensions are contiguous.
// IREE_UK_EXPORT void iree_uk_q5_0_gemm(
//     const void* a_buffer, iree_uk_index_t a_offset,
//     const void* d_buffer, iree_uk_index_t d_offset,
//     const void* qh_buffer, iree_uk_index_t qh_offset,
//     const void* qs_buffer, iree_uk_index_t qs_offset,
//     void* out_buffer, iree_uk_index_t out_offset,
//     iree_uk_index_t K1, iree_uk_int32_t M0, iree_uk_int32_t N0,
//     iree_uk_int32_t K0, iree_uk_uint32_t flags,
//     const iree_uk_uint64_t* cpu_data);
//  #endif  // IREE_BUILTINS_UKERNEL_Q5_0_GEMM_H_




