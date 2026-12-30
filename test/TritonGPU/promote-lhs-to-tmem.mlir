// RUN: triton-opt %s -split-input-file -tritongpu-promote-lhs-to-tmem | FileCheck --dump-input-context=50 %s

#blocked = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_fp8 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem_scales = #ttng.tensor_memory_scales_encoding<>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @promote_lhs
  // CHECK: scf.for
  // CHECK: %[[A:.+]] = tt.load
  // CHECK: %[[A_TMEM:.+]] = ttng.tmem_alloc %[[A]]
  // CHECK: ttng.tc_gen5_mma %[[A_TMEM]]
  tt.func public @promote_lhs(%A_ptr: tensor<128x128x!tt.ptr<f16>, #blocked1>, %B_ptr: tensor<128x128x!tt.ptr<f16>, #blocked1>, %arg3: i32) -> tensor<128x128xf16, #blocked1> {
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %B_multibuf = ttg.local_alloc : () -> !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable>
    %res = scf.for %i = %c0_i32 to %arg3 step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x128xf32, #blocked1>)  : i32 {
      %A = tt.load %A_ptr : tensor<128x128x!tt.ptr<f16>, #blocked1>
      %A_sh = ttg.local_alloc %A : (tensor<128x128xf16, #blocked1>) -> !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
      %B_sh = ttg.memdesc_index %B_multibuf[%c0_i32] : !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
      %acc_tm = ttng.tmem_alloc %acc : (tensor<128x128xf32, #blocked1>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      ttng.tc_gen5_mma %A_sh, %B_sh, %acc_tm, %true, %true : !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %acc_res = ttng.tmem_load %acc_tm : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked1>
      scf.yield %acc_res : tensor<128x128xf32, #blocked1>
    }
    ttg.local_dealloc %B_multibuf : !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable>
    %res_f16 = arith.truncf %res : tensor<128x128xf32, #blocked1> to tensor<128x128xf16, #blocked1>
    tt.return %res_f16 : tensor<128x128xf16, #blocked1>
  }

  // CHECK-LABEL: @promote_lhs_scaled
  // CHECK: scf.for
  // CHECK: %[[A:.+]] = tt.load
  // CHECK: %[[A_TMEM:.+]] = ttng.tmem_alloc %[[A]]
  // CHECK: ttng.tc_gen5_mma_scaled %[[A_TMEM]]
  tt.func public @promote_lhs_scaled(%A_ptr: tensor<128x128x!tt.ptr<f8E5M2>, #blocked1>, %B_ptr: tensor<128x128x!tt.ptr<f8E5M2>, #blocked1>, %arg3: i32, %a_scale: tensor<128x1xi8, #blocked2>, %b_scale: tensor<64x1xi8, #blocked2>) -> tensor<128x128xf16, #blocked1> {
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %B_multibuf = ttg.local_alloc : () -> !ttg.memdesc<1x128x128xf8E5M2, #shared_fp8, #ttg.shared_memory, mutable>
    %res = scf.for %i = %c0_i32 to %arg3 step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x128xf32, #blocked1>)  : i32 {
      %A = tt.load %A_ptr : tensor<128x128x!tt.ptr<f8E5M2>, #blocked1>
      %A_sh = ttg.local_alloc %A : (tensor<128x128xf8E5M2, #blocked1>) -> !ttg.memdesc<128x128xf8E5M2, #shared_fp8, #ttg.shared_memory, mutable>
      %B_sh = ttg.memdesc_index %B_multibuf[%c0_i32] : !ttg.memdesc<1x128x128xf8E5M2, #shared_fp8, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x128xf8E5M2, #shared_fp8, #ttg.shared_memory, mutable>
      %acc_tm = ttng.tmem_alloc %acc : (tensor<128x128xf32, #blocked1>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %a_scale_tm = ttng.tmem_alloc %a_scale : (tensor<128x1xi8, #blocked2>) -> !ttg.memdesc<128x1xi8, #tmem_scales, #ttng.tensor_memory>
      %b_scale_tm = ttng.tmem_alloc %b_scale : (tensor<64x1xi8, #blocked2>) -> !ttg.memdesc<64x1xi8, #tmem_scales, #ttng.tensor_memory>
      ttng.tc_gen5_mma_scaled %A_sh, %B_sh, %acc_tm, %a_scale_tm, %b_scale_tm, %true, %true lhs = e5m2 rhs = e5m2 : !ttg.memdesc<128x128xf8E5M2, #shared_fp8, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf8E5M2, #shared_fp8, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x1xi8, #tmem_scales, #ttng.tensor_memory>, !ttg.memdesc<64x1xi8, #tmem_scales, #ttng.tensor_memory>
      %acc_res = ttng.tmem_load %acc_tm : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked1>
      scf.yield %acc_res : tensor<128x128xf32, #blocked1>
    }
    ttg.local_dealloc %B_multibuf : !ttg.memdesc<1x128x128xf8E5M2, #shared_fp8, #ttg.shared_memory, mutable>
    %res_f16 = arith.truncf %res : tensor<128x128xf32, #blocked1> to tensor<128x128xf16, #blocked1>
    tt.return %res_f16 : tensor<128x128xf16, #blocked1>
  }

  // CHECK-LABEL: @dont_promote_rhs
  // CHECK: scf.for
  // CHECK: %[[B:.+]] = tt.load
  // CHECK: %[[B_TMEM:.+]] = ttg.local_alloc %[[B]]
  // CHECK: ttng.tc_gen5_mma %{{.+}}, %[[B_TMEM]], %{{.+}}, {{.+}}
  tt.func public @dont_promote_rhs(%A_ptr: tensor<128x128x!tt.ptr<f16>, #blocked1>, %B_ptr: tensor<128x128x!tt.ptr<f16>, #blocked1>, %arg3: i32) -> tensor<128x128xf16, #blocked1> {
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %A_multibuf = ttg.local_alloc : () -> !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable>
    %res = scf.for %i = %c0_i32 to %arg3 step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x128xf32, #blocked1>)  : i32 {
      %B = tt.load %A_ptr : tensor<128x128x!tt.ptr<f16>, #blocked1>
      %B_sh = ttg.local_alloc %B : (tensor<128x128xf16, #blocked1>) -> !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
      %A_sh = ttg.memdesc_index %A_multibuf[%c0_i32] : !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
      %acc_tm = ttng.tmem_alloc %acc : (tensor<128x128xf32, #blocked1>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      ttng.tc_gen5_mma %A_sh, %B_sh, %acc_tm, %true, %true : !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %acc_res = ttng.tmem_load %acc_tm : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked1>
      scf.yield %acc_res : tensor<128x128xf32, #blocked1>
    }
    ttg.local_dealloc %A_multibuf : !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable>
    %res_f16 = arith.truncf %res : tensor<128x128xf32, #blocked1> to tensor<128x128xf16, #blocked1>
    tt.return %res_f16 : tensor<128x128xf16, #blocked1>
  }

  // CHECK-LABEL: @dont_promote_long_lr
  // CHECK: %[[A:.+]] = tt.load
  // CHECK: %[[A_SMEM:.+]] = ttg.local_alloc %[[A]]
  // CHECK: scf.for
  // CHECK: ttng.tc_gen5_mma %[[A_SMEM]]
  tt.func public @dont_promote_long_lr(%A_ptr: tensor<128x128x!tt.ptr<f16>, #blocked1>, %B_ptr: tensor<128x128x!tt.ptr<f16>, #blocked1>, %arg3: i32) -> tensor<128x128xf16, #blocked1> {
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %B_multibuf = ttg.local_alloc : () -> !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable>
    %A = tt.load %A_ptr : tensor<128x128x!tt.ptr<f16>, #blocked1>
    %A_sh = ttg.local_alloc %A : (tensor<128x128xf16, #blocked1>) -> !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
    %res = scf.for %i = %c0_i32 to %arg3 step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x128xf32, #blocked1>)  : i32 {
      %B_sh = ttg.memdesc_index %B_multibuf[%c0_i32] : !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
      %acc_tm = ttng.tmem_alloc %acc : (tensor<128x128xf32, #blocked1>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      ttng.tc_gen5_mma %A_sh, %B_sh, %acc_tm, %true, %true : !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %acc_res = ttng.tmem_load %acc_tm : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked1>
      scf.yield %acc_res : tensor<128x128xf32, #blocked1>
    }
    ttg.local_dealloc %B_multibuf : !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable>
    %res_f16 = arith.truncf %res : tensor<128x128xf32, #blocked1> to tensor<128x128xf16, #blocked1>
    tt.return %res_f16 : tensor<128x128xf16, #blocked1>
  }

  // CHECK-LABEL: @dont_convert_layout
  // CHECK: scf.for
  // CHECK: %[[A:.+]] = tt.load
  // CHECK: %[[A_SMEM:.+]] = ttg.local_alloc %[[A]]
  // CHECK: ttng.tc_gen5_mma %[[A_SMEM]]
  tt.func public @dont_convert_layout(%A_ptr: tensor<128x128x!tt.ptr<f16>, #blocked2>, %B_ptr: tensor<128x128x!tt.ptr<f16>, #blocked1>, %arg3: i32) -> tensor<128x128xf16, #blocked1> {
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %B_multibuf = ttg.local_alloc : () -> !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable>
    %res = scf.for %i = %c0_i32 to %arg3 step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x128xf32, #blocked1>)  : i32 {
      %A = tt.load %A_ptr : tensor<128x128x!tt.ptr<f16>, #blocked2>
      %A_sh = ttg.local_alloc %A : (tensor<128x128xf16, #blocked2>) -> !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
      %B_sh = ttg.memdesc_index %B_multibuf[%c0_i32] : !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
      %acc_tm = ttng.tmem_alloc %acc : (tensor<128x128xf32, #blocked1>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      ttng.tc_gen5_mma %A_sh, %B_sh, %acc_tm, %true, %true : !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %acc_res = ttng.tmem_load %acc_tm : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked1>
      scf.yield %acc_res : tensor<128x128xf32, #blocked1>
    }
    ttg.local_dealloc %B_multibuf : !ttg.memdesc<1x128x128xf16, #shared, #ttg.shared_memory, mutable>
    %res_f16 = arith.truncf %res : tensor<128x128xf32, #blocked1> to tensor<128x128xf16, #blocked1>
    tt.return %res_f16 : tensor<128x128xf16, #blocked1>
  }

  // CHECK-LABEL: @promote_lhs_arith
  tt.func public @promote_lhs_arith(%A_ptr: tensor<128x128x!tt.ptr<f32>, #blocked2>, %B_sh: !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, %arg3: i32) {
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked1>
    // %[[A:.+]] = arith.truncf
    // %[[C:.+]] = ttg.convert_layout %[[A]]
    // %[[D:.+]] = ttng.tmem_alloc %[[C]]
    // ttng.tc_gen5_mma %[[D]]
    %A = tt.load %A_ptr : tensor<128x128x!tt.ptr<f32>, #blocked2>
    %A_f16 = arith.truncf %A : tensor<128x128xf32, #blocked2> to tensor<128x128xf16, #blocked2>
    %A_sh = ttg.local_alloc %A_f16 : (tensor<128x128xf16, #blocked2>) -> !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
    %acc_tm = ttng.tmem_alloc %cst : (tensor<128x128xf32, #blocked1>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %A_sh, %B_sh, %acc_tm, %true, %true : !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[1, 0]]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#acc = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[0, 0]]>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @promote_lhs_cta_redistribution
  // CHECK: ttng.tc_gen5_mma
  tt.func public @promote_lhs_cta_redistribution(%a: tensor<128x64xf16, #src>, %b: !ttg.memdesc<64x128xf16, #shared, #ttg.shared_memory>, %d: !ttg.memdesc<128x128xf32, #acc, #ttng.tensor_memory, mutable>) {
    %true = arith.constant true
    %a_shared = ttg.local_alloc %a : (tensor<128x64xf16, #src>) -> !ttg.memdesc<128x64xf16, #shared, #ttg.shared_memory>
    ttng.tc_gen5_mma %a_shared, %b, %d, %true, %true : !ttg.memdesc<128x64xf16, #shared, #ttg.shared_memory>, !ttg.memdesc<64x128xf16, #shared, #ttg.shared_memory>, !ttg.memdesc<128x128xf32, #acc, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#blocked_t = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_m = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#acc64 = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1>
#acc128 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // For blockM = 64 transposed i8 -> bf16 upcast, keep LHS in SMEM instead of
  // promoting to TMEM (avoids scalar ld.shared.b8 and 16x32bx2 TMEM stores).
  // CHECK-LABEL: @dont_promote_transposed_i8_upcast_m64
  // CHECK: %[[A_SH:.+]] = ttg.local_alloc
  // CHECK-NOT: ttng.tmem_alloc
  // CHECK: ttng.tc_gen5_mma %[[A_SH]],
  tt.func public @dont_promote_transposed_i8_upcast_m64(
      %a_desc: !tt.tensordesc<128x64xi8>,
      %b: !ttg.memdesc<128x32xbf16, #shared_b, #ttg.shared_memory>,
      %d: !ttg.memdesc<64x32xf32, #acc64, #ttng.tensor_memory, mutable>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %a_raw = tt.descriptor_load %a_desc[%zero, %zero] : !tt.tensordesc<128x64xi8> -> tensor<128x64xi8, #blocked_t>
    %a_t = tt.trans %a_raw {order = array<i32: 1, 0>} : tensor<128x64xi8, #blocked_t> -> tensor<64x128xi8, #blocked_m>
    %a_bf16 = arith.sitofp %a_t : tensor<64x128xi8, #blocked_m> to tensor<64x128xbf16, #blocked_m>
    %a_sh = ttg.local_alloc %a_bf16 : (tensor<64x128xbf16, #blocked_m>) -> !ttg.memdesc<64x128xbf16, #shared_a, #ttg.shared_memory>
    ttng.tc_gen5_mma %a_sh, %b, %d, %true, %true : !ttg.memdesc<64x128xbf16, #shared_a, #ttg.shared_memory>, !ttg.memdesc<128x32xbf16, #shared_b, #ttg.shared_memory>, !ttg.memdesc<64x32xf32, #acc64, #ttng.tensor_memory, mutable>
    tt.return
  }

  // For blockM = 128, keep TMEM promotion to preserve full-width 32x32b TMEM
  // stores and avoid SMEM occupancy drops.
  // CHECK-LABEL: @promote_transposed_i8_upcast_m128
  // CHECK: %[[A_TMEM:.+]] = ttng.tmem_alloc
  // CHECK: ttng.tc_gen5_mma %[[A_TMEM]],
  tt.func public @promote_transposed_i8_upcast_m128(
      %a_desc: !tt.tensordesc<128x128xi8>,
      %b: !ttg.memdesc<128x32xbf16, #shared_b, #ttg.shared_memory>,
      %d: !ttg.memdesc<128x32xf32, #acc128, #ttng.tensor_memory, mutable>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %a_raw = tt.descriptor_load %a_desc[%zero, %zero] : !tt.tensordesc<128x128xi8> -> tensor<128x128xi8, #blocked_t>
    %a_t = tt.trans %a_raw {order = array<i32: 1, 0>} : tensor<128x128xi8, #blocked_t> -> tensor<128x128xi8, #blocked_m>
    %a_bf16 = arith.sitofp %a_t : tensor<128x128xi8, #blocked_m> to tensor<128x128xbf16, #blocked_m>
    %a_sh = ttg.local_alloc %a_bf16 : (tensor<128x128xbf16, #blocked_m>) -> !ttg.memdesc<128x128xbf16, #shared_a, #ttg.shared_memory>
    ttng.tc_gen5_mma %a_sh, %b, %d, %true, %true : !ttg.memdesc<128x128xbf16, #shared_a, #ttg.shared_memory>, !ttg.memdesc<128x32xbf16, #shared_b, #ttg.shared_memory>, !ttg.memdesc<128x32xf32, #acc128, #ttng.tensor_memory, mutable>
    tt.return
  }

  // For blockM = 64 transposed fp8 -> bf16 upcast (16 KB), keep LHS in SMEM.
  // CHECK-LABEL: @dont_promote_transposed_fp8_upcast_m64
  // CHECK: %[[A_SH:.+]] = ttg.local_alloc
  // CHECK-NOT: ttng.tmem_alloc
  // CHECK: ttng.tc_gen5_mma %[[A_SH]],
  tt.func public @dont_promote_transposed_fp8_upcast_m64(
      %a_desc: !tt.tensordesc<128x64xf8E4M3FN>,
      %b: !ttg.memdesc<128x32xbf16, #shared_b, #ttg.shared_memory>,
      %d: !ttg.memdesc<64x32xf32, #acc64, #ttng.tensor_memory, mutable>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %a_raw = tt.descriptor_load %a_desc[%zero, %zero] : !tt.tensordesc<128x64xf8E4M3FN> -> tensor<128x64xf8E4M3FN, #blocked_t>
    %a_t = tt.trans %a_raw {order = array<i32: 1, 0>} : tensor<128x64xf8E4M3FN, #blocked_t> -> tensor<64x128xf8E4M3FN, #blocked_m>
    %a_bf16 = tt.fp_to_fp %a_t : tensor<64x128xf8E4M3FN, #blocked_m> -> tensor<64x128xbf16, #blocked_m>
    %a_sh = ttg.local_alloc %a_bf16 : (tensor<64x128xbf16, #blocked_m>) -> !ttg.memdesc<64x128xbf16, #shared_a, #ttg.shared_memory>
    ttng.tc_gen5_mma %a_sh, %b, %d, %true, %true : !ttg.memdesc<64x128xbf16, #shared_a, #ttg.shared_memory>, !ttg.memdesc<128x32xbf16, #shared_b, #ttg.shared_memory>, !ttg.memdesc<64x32xf32, #acc64, #ttng.tensor_memory, mutable>
    tt.return
  }

  // Tile exceeding the 16 KB SMEM cap (64x256 bf16 = 32 KB) keeps TMEM
  // promotion.
  // CHECK-LABEL: @promote_transposed_i8_upcast_m64_k256
  // CHECK: %[[A_TMEM:.+]] = ttng.tmem_alloc
  // CHECK: ttng.tc_gen5_mma %[[A_TMEM]],
  tt.func public @promote_transposed_i8_upcast_m64_k256(
      %a_desc: !tt.tensordesc<256x64xi8>,
      %b: !ttg.memdesc<256x32xbf16, #shared_b, #ttg.shared_memory>,
      %d: !ttg.memdesc<64x32xf32, #acc64, #ttng.tensor_memory, mutable>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %a_raw = tt.descriptor_load %a_desc[%zero, %zero] : !tt.tensordesc<256x64xi8> -> tensor<256x64xi8, #blocked_t>
    %a_t = tt.trans %a_raw {order = array<i32: 1, 0>} : tensor<256x64xi8, #blocked_t> -> tensor<64x256xi8, #blocked_m>
    %a_bf16 = arith.sitofp %a_t : tensor<64x256xi8, #blocked_m> to tensor<64x256xbf16, #blocked_m>
    %a_sh = ttg.local_alloc %a_bf16 : (tensor<64x256xbf16, #blocked_m>) -> !ttg.memdesc<64x256xbf16, #shared_a, #ttg.shared_memory>
    ttng.tc_gen5_mma %a_sh, %b, %d, %true, %true : !ttg.memdesc<64x256xbf16, #shared_a, #ttg.shared_memory>, !ttg.memdesc<256x32xbf16, #shared_b, #ttg.shared_memory>, !ttg.memdesc<64x32xf32, #acc64, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#blocked_t_2cta = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 1]]}>
#blocked_m_2cta = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1], CGALayout = [[1, 0]]}>
#shared_a_2cta = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#shared_b_2cta = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#acc64_2cta = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // Two-CTA blockM = 64 (128x128 split to 64x128 per CTA = 16 KB) stays in SMEM.
  // CHECK-LABEL: @dont_promote_transposed_i8_upcast_two_ctas_m64
  // CHECK: %[[A_SH:.+]] = ttg.local_alloc
  // CHECK-NOT: ttng.tmem_alloc
  // CHECK: ttng.tc_gen5_mma %[[A_SH]],
  tt.func public @dont_promote_transposed_i8_upcast_two_ctas_m64(
      %a_desc: !tt.tensordesc<128x128xi8>,
      %b: !ttg.memdesc<128x64xbf16, #shared_b_2cta, #ttg.shared_memory>,
      %d: !ttg.memdesc<128x64xf32, #acc64_2cta, #ttng.tensor_memory, mutable>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %a_raw = tt.descriptor_load %a_desc[%zero, %zero] : !tt.tensordesc<128x128xi8> -> tensor<128x128xi8, #blocked_t_2cta>
    %a_t = tt.trans %a_raw {order = array<i32: 1, 0>} : tensor<128x128xi8, #blocked_t_2cta> -> tensor<128x128xi8, #blocked_m_2cta>
    %a_bf16 = arith.sitofp %a_t : tensor<128x128xi8, #blocked_m_2cta> to tensor<128x128xbf16, #blocked_m_2cta>
    %a_sh = ttg.local_alloc %a_bf16 : (tensor<128x128xbf16, #blocked_m_2cta>) -> !ttg.memdesc<128x128xbf16, #shared_a_2cta, #ttg.shared_memory>
    ttng.tc_gen5_mma %a_sh, %b, %d, %true, %true {two_ctas} : !ttg.memdesc<128x128xbf16, #shared_a_2cta, #ttg.shared_memory>, !ttg.memdesc<128x64xbf16, #shared_b_2cta, #ttg.shared_memory>, !ttg.memdesc<128x64xf32, #acc64_2cta, #ttng.tensor_memory, mutable>
    tt.return
  }
}
