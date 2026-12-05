// RUN: heir-opt --decompose-product-reductions %s | FileCheck %s

// CHECK: func.func @product
// CHECK-SAME: (%[[x:.*]]: tensor<4x3xf32>)
// CHECK: %[[s0:.*]] = tensor.extract_slice %[[x]][0, 0] [4, 1] [1, 1] : tensor<4x3xf32> to tensor<4xf32>
// CHECK: %[[s1:.*]] = tensor.extract_slice %[[x]][0, 1] [4, 1] [1, 1] : tensor<4x3xf32> to tensor<4xf32>
// CHECK: %[[s2:.*]] = tensor.extract_slice %[[x]][0, 2] [4, 1] [1, 1] : tensor<4x3xf32> to tensor<4xf32>
// CHECK: %[[p01:.*]] = arith.mulf %[[s0]], %[[s1]] : tensor<4xf32>
// CHECK: %[[p:.*]] = arith.mulf %[[p01]], %[[s2]] : tensor<4xf32>
// CHECK-NOT: linalg.reduce
// CHECK: return %[[p]]
func.func @product(%x: tensor<4x3xf32>) -> tensor<4xf32> {
  %ones = arith.constant dense<1.0> : tensor<4xf32>
  %0 = linalg.reduce ins(%x : tensor<4x3xf32>) outs(%ones : tensor<4xf32>) dimensions = [1]
    (%in: f32, %init: f32) {
      %1 = arith.mulf %in, %init : f32
      linalg.yield %1 : f32
    }
  return %0 : tensor<4xf32>
}
