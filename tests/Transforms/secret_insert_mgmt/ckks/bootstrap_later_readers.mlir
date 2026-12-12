// RUN: heir-opt --secret-insert-mgmt-ckks="bootstrap-waterline=1 level-budget=4 min-slot-count=8 after-mul=true" %s | FileCheck %s

// %x3 is at the bottom of the chain and is bootstrapped for the square. The
// later product reads the bootstrapped value too, so it does not land at the
// bottom of the chain and need a bootstrap of its own.

// CHECK: func.func @later_reader
// CHECK: %[[fresh:.*]] = mgmt.bootstrap
// CHECK: arith.mulf %[[fresh]], %[[fresh]]
// CHECK-NOT: mgmt.bootstrap
// CHECK: %[[lowered:.*]] = mgmt.level_reduce %[[fresh]]
// CHECK-NOT: mgmt.bootstrap
// CHECK: return
func.func @later_reader(%arg0: tensor<1x8xf32> {secret.secret}) -> tensor<1x8xf32> {
  %cst = arith.constant dense<2.000000e+00> : tensor<1x8xf32>
  %x1 = arith.mulf %arg0, %cst : tensor<1x8xf32>
  %x2 = arith.mulf %x1, %cst : tensor<1x8xf32>
  %x3 = arith.mulf %x2, %cst : tensor<1x8xf32>
  %square = arith.mulf %x3, %x3 : tensor<1x8xf32>
  %fourth = arith.mulf %square, %square : tensor<1x8xf32>
  %product = arith.mulf %x3, %fourth : tensor<1x8xf32>
  return %product : tensor<1x8xf32>
}
