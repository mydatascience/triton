// RUN: triton-opt %s --gluon-inline | FileCheck %s
// RUN: triton-opt %s --gluon-inline --allocate-shared-memory | FileCheck %s --check-prefix=ALLOC

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

// ALLOC: module attributes {{.*}}ttg.shared = 64 : i32
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @set_encoding(%arg0 : tensor<16xi32, #gluon.auto_encoding>) -> tensor<16xi32, #blocked> {
    %cvt = gluon.set_auto_layout %arg0 : tensor<16xi32, #gluon.auto_encoding> -> tensor<16xi32, #blocked>
    tt.return %cvt : tensor<16xi32, #blocked>
  }

  tt.func public @infer_make_range() -> tensor<16xi32, #blocked> {
    // CHECK-DAG: [[BLOCKED:#.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    // CHECK: [[CST:%.*]] = arith.constant dense<0> : tensor<16xi32, #gluon.auto_encoding>
    // CHECK: [[SET:%.*]] = gluon.set_auto_layout [[CST]] : tensor<16xi32, #gluon.auto_encoding> -> tensor<16xi32, [[BLOCKED]]>
    // CHECK: tt.return [[SET]] : tensor<16xi32, [[BLOCKED]]>
    %cst = arith.constant dense<0> : tensor<16xi32, #gluon.auto_encoding>
    %0 = tt.call @"set_encoding"(%cst) : (tensor<16xi32, #gluon.auto_encoding>) -> tensor<16xi32, #blocked>
    tt.return %0 : tensor<16xi32, #blocked>
  }

  // Do not merge identical teardown blocks from mutually exclusive branches:
  // merging turns branch-local memdescs into shared block arguments, which
  // prevents shared memory reuse across branches.
  // CHECK-LABEL: tt.func public @preserve_branch_local_dealloc_blocks
  // CHECK: cf.cond_br %arg0, ^[[BB1:bb[0-9]+]], ^[[BB3:bb[0-9]+]]
  // CHECK: ^[[BB1]]:
  // CHECK: %[[A:.*]] = ttg.local_alloc
  // CHECK: cf.cond_br %arg1, ^[[BB1]], ^[[BB2:bb[0-9]+]]
  // CHECK: ^[[BB2]]:
  // CHECK: ttg.local_dealloc %[[A]]
  // CHECK: cf.br ^[[JOIN:bb[0-9]+]]
  // CHECK: ^[[BB3]]:
  // CHECK: %[[B:.*]] = ttg.local_alloc
  // CHECK: cf.cond_br %arg1, ^[[BB3]], ^[[BB4:bb[0-9]+]]
  // CHECK: ^[[BB4]]:
  // CHECK: ttg.local_dealloc %[[B]]
  // CHECK: cf.br ^[[JOIN]]
  // CHECK: ^[[JOIN]]:
  // CHECK: tt.return
  // ALLOC-LABEL: tt.func public @preserve_branch_local_dealloc_blocks
  // ALLOC: ttg.local_alloc %{{.*}} {allocation.offset = 0 : i32}
  // ALLOC: ttg.local_alloc %{{.*}} {allocation.offset = 0 : i32}
  tt.func public @preserve_branch_local_dealloc_blocks(%cond: i1, %loop_cond: i1, %v0: tensor<16xi32, #blocked>, %v1: tensor<16xi32, #blocked>) {
    cf.cond_br %cond, ^bb1, ^bb3
  ^bb1:
    %a = ttg.local_alloc %v0 : (tensor<16xi32, #blocked>) -> !ttg.memdesc<16xi32, #shared, #smem, mutable>
    cf.cond_br %loop_cond, ^bb1, ^bb2
  ^bb2:
    ttg.local_dealloc %a : !ttg.memdesc<16xi32, #shared, #smem, mutable>
    cf.br ^bb5
  ^bb3:
    %b = ttg.local_alloc %v1 : (tensor<16xi32, #blocked>) -> !ttg.memdesc<16xi32, #shared, #smem, mutable>
    cf.cond_br %loop_cond, ^bb3, ^bb4
  ^bb4:
    ttg.local_dealloc %b : !ttg.memdesc<16xi32, #shared, #smem, mutable>
    cf.br ^bb5
  ^bb5:
    tt.return
  }
}
