// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/builtins/ukernel/arch/riscv_64/common_riscv_64.h"
#include "iree/builtins/ukernel/arch/riscv_64/q5_0_gemm_riscv_64_internal.h"
#include "iree/builtins/ukernel/q5_0_gemm_internal.h"

// Strong definition: overrides the weak default in q5_0_gemm.c.
bool iree_uk_q5_0_gemm_arch(
    const void* a_buffer, iree_uk_index_t a_offset, iree_uk_index_t a_stride0,
    const void* d_buffer, iree_uk_index_t d_offset, iree_uk_index_t d_stride0,
    const void* qh_buffer, iree_uk_index_t qh_offset,
    iree_uk_index_t qh_stride0, const void* qs_buffer,
    iree_uk_index_t qs_offset, iree_uk_index_t qs_stride0, void* out_buffer,
    iree_uk_index_t out_offset, iree_uk_index_t out_stride0, iree_uk_index_t M1,
    iree_uk_index_t N1, iree_uk_index_t K1, iree_uk_int32_t M0,
    iree_uk_int32_t N0, iree_uk_int32_t K0, iree_uk_uint32_t flags,
    const iree_uk_uint64_t* cpu_data) {
#ifdef IREE_UK_BUILD_RISCV_64_ZVFH
  // Native f16 vectors + widening FMA. The kernel uses 16 lanes per step, so
  // it needs VLEN >= 256 (zvl256b).
  if (iree_uk_cpu_riscv_64_zvfh(cpu_data) &&
      iree_uk_all_bits_set(cpu_data[0], IREE_CPU_DATA0_RISCV_64_ZVL256B) &&
      K0 % 32 == 0) {
    iree_uk_q5_0_gemm_riscv_64_zvfh(a_buffer, a_offset, a_stride0, d_buffer,
                                    d_offset, d_stride0, qh_buffer, qh_offset,
                                    qh_stride0, qs_buffer, qs_offset,
                                    qs_stride0, out_buffer, out_offset,
                                    out_stride0, M1, N1, K1, M0, N0, K0, flags);
    return true;
  }
#endif  // IREE_UK_BUILD_RISCV_64_ZVFH
  return false;
}