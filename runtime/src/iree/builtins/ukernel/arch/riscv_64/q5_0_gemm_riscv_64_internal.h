// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_BUILTINS_UKERNEL_ARCH_RISCV_64_Q5_0_GEMM_RISCV_64_INTERNAL_H_
#define IREE_BUILTINS_UKERNEL_ARCH_RISCV_64_Q5_0_GEMM_RISCV_64_INTERNAL_H_

#include "iree/builtins/ukernel/q5_0_gemm.h"

// Zvfh implementation (f16 lhs, widening f16*f16->f32 FMA), compiled with
// -march=rv64gc_zvfh. Needs VLEN >= 256 and K0 % 32 == 0.
void iree_uk_q5_0_gemm_riscv_64_zvfh(
    const void* a_buffer, iree_uk_index_t a_offset, iree_uk_index_t a_stride0,
    const void* d_buffer, iree_uk_index_t d_offset, iree_uk_index_t d_stride0,
    const void* qh_buffer, iree_uk_index_t qh_offset,
    iree_uk_index_t qh_stride0, const void* qs_buffer,
    iree_uk_index_t qs_offset, iree_uk_index_t qs_stride0, void* out_buffer,
    iree_uk_index_t out_offset, iree_uk_index_t out_stride0, iree_uk_index_t M1,
    iree_uk_index_t N1, iree_uk_index_t K1, iree_uk_int32_t M0,
    iree_uk_int32_t N0, iree_uk_int32_t K0, iree_uk_uint32_t flags);

#endif  // IREE_BUILTINS_UKERNEL_ARCH_RISCV_64_Q5_0_GEMM_RISCV_64_INTERNAL_H_
