// REQUIRES: cyclops-planner
// RUN: heir-opt --split-input-file --verify-diagnostics --secret-insert-mgmt-ckks="level-budget=20" %s | FileCheck %s

// A window of 16 slots drops 2 levels in Cyclops' MaxPool planner, but needs
// 7 levels in its input. After 12 squarings, 12 + 7 levels fit the budget, so
// no bootstrap goes before the pool. The net depth is only 12 + 2 = 14, so the
// levels are shifted up by 5 until the pool input is at level 7.

// CHECK: func.func @deep
// CHECK-SAME: level = 19
// CHECK-NOT: mgmt.bootstrap
// CHECK: %[[input:[^ ]*]] = mgmt.modreduce {{.*}}level = 7>
// CHECK-NEXT: kernel.max_pool %[[input]]
// CHECK-SAME: level = 5

module attributes {backend.cheddar, scheme.ckks} {
  func.func @deep(%arg0: !secret.secret<tensor<1x64xf32>>) -> !secret.secret<tensor<1x64xf32>> {
    %0 = secret.generic(%arg0 : !secret.secret<tensor<1x64xf32>>) {
    ^body(%m0: tensor<1x64xf32>):
      %m1 = arith.mulf %m0, %m0 : tensor<1x64xf32>
      %m2 = arith.mulf %m1, %m1 : tensor<1x64xf32>
      %m3 = arith.mulf %m2, %m2 : tensor<1x64xf32>
      %m4 = arith.mulf %m3, %m3 : tensor<1x64xf32>
      %m5 = arith.mulf %m4, %m4 : tensor<1x64xf32>
      %m6 = arith.mulf %m5, %m5 : tensor<1x64xf32>
      %m7 = arith.mulf %m6, %m6 : tensor<1x64xf32>
      %m8 = arith.mulf %m7, %m7 : tensor<1x64xf32>
      %m9 = arith.mulf %m8, %m8 : tensor<1x64xf32>
      %m10 = arith.mulf %m9, %m9 : tensor<1x64xf32>
      %m11 = arith.mulf %m10, %m10 : tensor<1x64xf32>
      %m12 = arith.mulf %m11, %m11 : tensor<1x64xf32>
      %p = kernel.max_pool %m12 {num_slots = 64 : i64, input_length = 64 : i64, window_size = 16 : i64, stride = 16 : i64, value_bound = 0.5 : f64} : tensor<1x64xf32> -> tensor<1x64xf32>
      secret.yield %p : tensor<1x64xf32>
    } -> !secret.secret<tensor<1x64xf32>>
    return %0 : !secret.secret<tensor<1x64xf32>>
  }
}

// -----

// A pinned top level cannot move up for the pool's input level.

// expected-error@+1 {{an op needs the top level raised by 5 for its bootstrap end level or its input level, but mgmt.top_level pins it}}
module attributes {backend.cheddar, scheme.ckks, mgmt.top_level = 14 : i64} {
  func.func @pinned(%arg0: !secret.secret<tensor<1x64xf32>>) -> !secret.secret<tensor<1x64xf32>> {
    %0 = secret.generic(%arg0 : !secret.secret<tensor<1x64xf32>>) {
    ^body(%m0: tensor<1x64xf32>):
      %m1 = arith.mulf %m0, %m0 : tensor<1x64xf32>
      %m2 = arith.mulf %m1, %m1 : tensor<1x64xf32>
      %m3 = arith.mulf %m2, %m2 : tensor<1x64xf32>
      %m4 = arith.mulf %m3, %m3 : tensor<1x64xf32>
      %m5 = arith.mulf %m4, %m4 : tensor<1x64xf32>
      %m6 = arith.mulf %m5, %m5 : tensor<1x64xf32>
      %m7 = arith.mulf %m6, %m6 : tensor<1x64xf32>
      %m8 = arith.mulf %m7, %m7 : tensor<1x64xf32>
      %m9 = arith.mulf %m8, %m8 : tensor<1x64xf32>
      %m10 = arith.mulf %m9, %m9 : tensor<1x64xf32>
      %m11 = arith.mulf %m10, %m10 : tensor<1x64xf32>
      %m12 = arith.mulf %m11, %m11 : tensor<1x64xf32>
      %p = kernel.max_pool %m12 {num_slots = 64 : i64, input_length = 64 : i64, window_size = 16 : i64, stride = 16 : i64, value_bound = 0.5 : f64} : tensor<1x64xf32> -> tensor<1x64xf32>
      secret.yield %p : tensor<1x64xf32>
    } -> !secret.secret<tensor<1x64xf32>>
    return %0 : !secret.secret<tensor<1x64xf32>>
  }
}
