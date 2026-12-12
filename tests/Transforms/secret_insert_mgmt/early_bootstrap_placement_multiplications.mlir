// RUN: heir-opt --wrap-generic --early-bootstrap-placement="bootstrap-waterline=1 level-budget=4" %s | FileCheck %s

// A multiplication with a secret operand costs a level once the management
// operations are inserted, so it is charged one here. The third product is
// at the bottom of the chain and is bootstrapped for the fourth, which also
// reads a value that still has levels left.

module attributes {scheme.ckks} {
  // CHECK: func.func @multiplications
  // CHECK: %[[x1:.*]] = arith.mulf %{{.*}}, %[[c:.*]] :
  // CHECK: %[[x2:.*]] = arith.mulf %[[x1]], %[[x1]]
  // CHECK: %[[x3:.*]] = arith.mulf %[[x2]], %[[c]]
  // CHECK: %[[fresh:.*]] = mgmt.bootstrap %[[x3]]
  // CHECK: arith.mulf %[[fresh]], %[[x1]]
  // CHECK-NOT: mgmt.bootstrap
  // CHECK: return
  func.func @multiplications(%x: tensor<8xf32> {secret.secret}) -> tensor<8xf32> {
    %c = arith.constant dense<2.0> : tensor<8xf32>
    %x1 = arith.mulf %x, %c : tensor<8xf32>
    %x2 = arith.mulf %x1, %x1 : tensor<8xf32>
    %x3 = arith.mulf %x2, %c : tensor<8xf32>
    %x4 = arith.mulf %x3, %x1 : tensor<8xf32>
    %sum = arith.addf %x4, %x4 : tensor<8xf32>
    return %sum : tensor<8xf32>
  }
}
