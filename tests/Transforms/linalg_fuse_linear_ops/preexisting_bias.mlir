// RUN: heir-opt --linalg-fuse-linear-ops %s | FileCheck %s

// Tests that fusing a multiplication (scale) into a linalg.matmul also scales
// the pre-existing outs accumulator: s * (W x + b) = (s * W) x + s * b.

// CHECK: func.func @matmul_preexisting_bias
// CHECK-SAME: %[[arg1:[a-zA-Z0-9_]+]]: tensor<3x4xf32>
// CHECK-SAME: %[[arg2:[a-zA-Z0-9_]+]]: tensor<2x4xf32>
// CHECK-SAME: %[[arg3:[a-zA-Z0-9_]+]]: tensor<4xf32>
// CHECK: %[[BROADCAST_OUT:.*]] = linalg.broadcast ins(%[[arg3]] : tensor<4xf32>) outs(%{{.*}} : tensor<2x4xf32>) dimensions = [0]
// CHECK: %[[EMPTY_W:.*]] = tensor.empty() : tensor<3x4xf32>
// CHECK: %[[BROADCAST_W:.*]] = linalg.broadcast ins(%[[arg3]] : tensor<4xf32>) outs(%[[EMPTY_W]] : tensor<3x4xf32>) dimensions = [0]
// CHECK: %[[SCALED_W:.*]] = arith.mulf %[[arg1]], %[[BROADCAST_W]] : tensor<3x4xf32>
// CHECK: %[[SCALED_OUT:.*]] = arith.mulf %[[arg2]], %[[BROADCAST_OUT]] : tensor<2x4xf32>
// CHECK: %[[RESULT:.*]] = linalg.matmul ins(%arg0, %[[SCALED_W]] : tensor<2x3xf32>, tensor<3x4xf32>) outs(%[[SCALED_OUT]] : tensor<2x4xf32>)
// CHECK: return %[[RESULT]]
func.func @matmul_preexisting_bias(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>, %arg2: tensor<2x4xf32>, %arg3: tensor<4xf32>) -> tensor<2x4xf32> {
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<2x3xf32>, tensor<3x4xf32>) outs(%arg2 : tensor<2x4xf32>) -> tensor<2x4xf32>
  %1 = tensor.empty() : tensor<2x4xf32>
  %broadcasted = linalg.broadcast ins(%arg3 : tensor<4xf32>) outs(%1 : tensor<2x4xf32>) dimensions = [0]
  %2 = arith.mulf %0, %broadcasted : tensor<2x4xf32>
  return %2 : tensor<2x4xf32>
}

// A linalg op whose result has another use is left alone: fusing into it in
// place would change what the other user sees.

// CHECK: func.func @no_fuse_scale_multiple_uses
// CHECK-SAME: %[[arg1:[a-zA-Z0-9_]+]]: tensor<3x4xf32>
// CHECK-SAME: %[[arg2:[a-zA-Z0-9_]+]]: tensor<2x4xf32>
// CHECK: %[[MATMUL:.*]] = linalg.matmul ins(%arg0, %[[arg1]] : tensor<2x3xf32>, tensor<3x4xf32>) outs(%[[arg2]] : tensor<2x4xf32>)
// CHECK: %[[SCALED:.*]] = arith.mulf %[[MATMUL]], %{{.*}} : tensor<2x4xf32>
// CHECK: %[[SUM:.*]] = arith.addf %[[MATMUL]], %[[SCALED]] : tensor<2x4xf32>
// CHECK: return %[[SUM]]
func.func @no_fuse_scale_multiple_uses(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>, %arg2: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %cst = arith.constant dense<5.000000e-01> : tensor<2x4xf32>
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<2x3xf32>, tensor<3x4xf32>) outs(%arg2 : tensor<2x4xf32>) -> tensor<2x4xf32>
  %1 = arith.mulf %0, %cst : tensor<2x4xf32>
  %2 = arith.addf %0, %1 : tensor<2x4xf32>
  return %2 : tensor<2x4xf32>
}

// CHECK: func.func @no_fuse_bias_multiple_uses
// CHECK-SAME: %[[arg1:[a-zA-Z0-9_]+]]: tensor<3x4xf32>
// CHECK-SAME: %[[arg2:[a-zA-Z0-9_]+]]: tensor<2x4xf32>
// CHECK-SAME: %[[arg3:[a-zA-Z0-9_]+]]: tensor<2x4xf32>
// CHECK: %[[MATMUL:.*]] = linalg.matmul ins(%arg0, %[[arg1]] : tensor<2x3xf32>, tensor<3x4xf32>) outs(%[[arg2]] : tensor<2x4xf32>)
// CHECK: %[[BIASED:.*]] = arith.addf %[[MATMUL]], %[[arg3]] : tensor<2x4xf32>
// CHECK: return %[[MATMUL]], %[[BIASED]]
func.func @no_fuse_bias_multiple_uses(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>, %arg2: tensor<2x4xf32>, %arg3: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<2x3xf32>, tensor<3x4xf32>) outs(%arg2 : tensor<2x4xf32>) -> tensor<2x4xf32>
  %1 = arith.addf %0, %arg3 : tensor<2x4xf32>
  return %0, %1 : tensor<2x4xf32>, tensor<2x4xf32>
}

// A subtraction or division with the linalg op on the right is not a change
// of its initializer or weights, so it is left alone.

// CHECK: func.func @no_fuse_sub_from_bias
// CHECK-SAME: %[[arg1:[a-zA-Z0-9_]+]]: tensor<3x4xf32>
// CHECK-SAME: %[[arg2:[a-zA-Z0-9_]+]]: tensor<2x4xf32>
// CHECK-SAME: %[[arg3:[a-zA-Z0-9_]+]]: tensor<2x4xf32>
// CHECK: %[[MATMUL:.*]] = linalg.matmul ins(%arg0, %[[arg1]] : tensor<2x3xf32>, tensor<3x4xf32>) outs(%[[arg2]] : tensor<2x4xf32>)
// CHECK: %[[DIFF:.*]] = arith.subf %[[arg3]], %[[MATMUL]] : tensor<2x4xf32>
// CHECK: return %[[DIFF]]
func.func @no_fuse_sub_from_bias(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>, %arg2: tensor<2x4xf32>, %arg3: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<2x3xf32>, tensor<3x4xf32>) outs(%arg2 : tensor<2x4xf32>) -> tensor<2x4xf32>
  %1 = arith.subf %arg3, %0 : tensor<2x4xf32>
  return %1 : tensor<2x4xf32>
}

// CHECK: func.func @no_fuse_div_by_linear
// CHECK-SAME: %[[arg1:[a-zA-Z0-9_]+]]: tensor<3x4xf32>
// CHECK-SAME: %[[arg2:[a-zA-Z0-9_]+]]: tensor<2x4xf32>
// CHECK: %[[MATMUL:.*]] = linalg.matmul ins(%arg0, %[[arg1]] : tensor<2x3xf32>, tensor<3x4xf32>) outs(%[[arg2]] : tensor<2x4xf32>)
// CHECK: %[[QUOT:.*]] = arith.divf %{{.*}}, %[[MATMUL]] : tensor<2x4xf32>
// CHECK: return %[[QUOT]]
func.func @no_fuse_div_by_linear(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>, %arg2: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %cst = arith.constant dense<5.000000e-01> : tensor<2x4xf32>
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<2x3xf32>, tensor<3x4xf32>) outs(%arg2 : tensor<2x4xf32>) -> tensor<2x4xf32>
  %1 = arith.divf %cst, %0 : tensor<2x4xf32>
  return %1 : tensor<2x4xf32>
}
