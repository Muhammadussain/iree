// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_BUILTINS_UKERNEL_Q5_0_GEMM_INTERNAL_H_
#define IREE_BUILTINS_UKERNEL_Q5_0_GEMM_INTERNAL_H_

#include "iree/builtins/ukernel/q5_0_gemm.h"

// Architecture-specific hook, same arguments as iree_uk_q5_0_gemm. If an
// architecture-specific implementation can run on this CPU (checked with
// cpu_data), it runs the whole GEMM and returns true. Otherwise it returns
// false and iree_uk_q5_0_gemm runs the generic C loops.
//
// The default (generic) definition is a weak function in q5_0_gemm.c that
// always returns false. An architecture overrides it with a strong definition
// in arch/<arch>/q5_0_gemm_<arch>_entry_point.c.
bool iree_uk_q5_0_gemm_arch(
    const void* a_buffer, iree_uk_index_t a_offset, iree_uk_index_t a_stride0,
    const void* d_buffer, iree_uk_index_t d_offset, iree_uk_index_t d_stride0,
    const void* qh_buffer, iree_uk_index_t qh_offset,
    iree_uk_index_t qh_stride0, const void* qs_buffer,
    iree_uk_index_t qs_offset, iree_uk_index_t qs_stride0, void* out_buffer,
    iree_uk_index_t out_offset, iree_uk_index_t out_stride0, iree_uk_index_t M1,
    iree_uk_index_t N1, iree_uk_index_t K1, iree_uk_int32_t M0,
    iree_uk_int32_t N0, iree_uk_int32_t K0, iree_uk_uint32_t flags,
    const iree_uk_uint64_t* cpu_data);

#endif  // IREE_BUILTINS_UKERNEL_Q5_0_GEMM_INTERNAL_H_
