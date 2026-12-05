// RUN: heir-opt --decompose-product-reductions --split-input-file %s | FileCheck %s

// An initial value that is not one is a factor of the result.

// CHECK: func.func @initial_value
// CHECK-SAME: (%[[x:.*]]: tensor<2x2xf32>, %[[init:.*]]: tensor<2xf32>)
// CHECK: %[[s0:.*]] = tensor.extract_slice %[[x]][0, 0] [1, 2] [1, 1] : tensor<2x2xf32> to tensor<2xf32>
// CHECK: %[[s1:.*]] = tensor.extract_slice %[[x]][1, 0] [1, 2] [1, 1] : tensor<2x2xf32> to tensor<2xf32>
// CHECK: %[[p:.*]] = arith.mulf %[[s0]], %[[s1]]
// CHECK: %[[r:.*]] = arith.mulf %[[p]], %[[init]]
// CHECK: return %[[r]]
func.func @initial_value(%x: tensor<2x2xf32>, %init: tensor<2xf32>) -> tensor<2xf32> {
  %0 = linalg.reduce ins(%x : tensor<2x2xf32>) outs(%init : tensor<2xf32>) dimensions = [0]
    (%in: f32, %acc: f32) {
      %1 = arith.mulf %acc, %in : f32
      linalg.yield %1 : f32
    }
  return %0 : tensor<2xf32>
}

// -----

// Two reduced dimensions give one slice per pair of indices, and the products
// form a balanced tree.

// CHECK: func.func @two_dimensions
// CHECK-SAME: (%[[x:.*]]: tensor<2x5x2xi32>)
// CHECK: %[[s00:.*]] = tensor.extract_slice %[[x]][0, 0, 0] [1, 5, 1] [1, 1, 1] : tensor<2x5x2xi32> to tensor<5xi32>
// CHECK: %[[s01:.*]] = tensor.extract_slice %[[x]][0, 0, 1] [1, 5, 1]
// CHECK: %[[s10:.*]] = tensor.extract_slice %[[x]][1, 0, 0] [1, 5, 1]
// CHECK: %[[s11:.*]] = tensor.extract_slice %[[x]][1, 0, 1] [1, 5, 1]
// CHECK: %[[a:.*]] = arith.muli %[[s00]], %[[s01]]
// CHECK: %[[b:.*]] = arith.muli %[[s10]], %[[s11]]
// CHECK: %[[r:.*]] = arith.muli %[[a]], %[[b]]
// CHECK: return %[[r]]
func.func @two_dimensions(%x: tensor<2x5x2xi32>) -> tensor<5xi32> {
  %ones = arith.constant dense<1> : tensor<5xi32>
  %0 = linalg.reduce ins(%x : tensor<2x5x2xi32>) outs(%ones : tensor<5xi32>) dimensions = [0, 2]
    (%in: i32, %acc: i32) {
      %1 = arith.muli %in, %acc : i32
      linalg.yield %1 : i32
    }
  return %0 : tensor<5xi32>
}

// -----

// A sum is left alone.

// CHECK: func.func @sum
// CHECK: linalg.reduce
// CHECK-NOT: tensor.extract_slice
func.func @sum(%x: tensor<4x3xf32>) -> tensor<4xf32> {
  %zeros = arith.constant dense<0.0> : tensor<4xf32>
  %0 = linalg.reduce ins(%x : tensor<4x3xf32>) outs(%zeros : tensor<4xf32>) dimensions = [1]
    (%in: f32, %init: f32) {
      %1 = arith.addf %in, %init : f32
      linalg.yield %1 : f32
    }
  return %0 : tensor<4xf32>
}
