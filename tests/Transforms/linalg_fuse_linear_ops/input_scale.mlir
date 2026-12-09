// RUN: heir-opt --linalg-fuse-linear-ops %s | FileCheck %s

// A scale along the channels of a convolution's input is folded into the
// weights, through a zero pad.

// CHECK: func.func @fuse_input_scale
// CHECK-SAME: %[[input:.*]]: tensor<1x2x4x4xf32>, %[[weights:.*]]: tensor<3x2x3x3xf32>
// CHECK: %[[scale:.*]] = arith.constant dense<[2.000000e+00, 3.000000e+00]> : tensor<2xf32>
// CHECK: %[[broadcast:.*]] = linalg.broadcast ins(%[[scale]] : tensor<2xf32>) outs(%{{.*}} : tensor<3x2x3x3xf32>) dimensions = [0, 2, 3]
// CHECK: %[[scaled:.*]] = arith.mulf %[[weights]], %[[broadcast]]
// CHECK: %[[padded:.*]] = tensor.pad %[[input]]
// CHECK: %[[conv:.*]] = linalg.conv_2d_nchw_fchw
// CHECK-SAME: ins(%[[padded]], %[[scaled]]
// CHECK: return %[[conv]]
func.func @fuse_input_scale(%arg0: tensor<1x2x4x4xf32>, %arg1: tensor<3x2x3x3xf32>) -> tensor<1x3x4x4xf32> {
  %zero = arith.constant 0.0 : f32
  %scale = arith.constant dense<[[[[2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0]], [[3.0, 3.0, 3.0, 3.0], [3.0, 3.0, 3.0, 3.0], [3.0, 3.0, 3.0, 3.0], [3.0, 3.0, 3.0, 3.0]]]]> : tensor<1x2x4x4xf32>
  %0 = arith.mulf %arg0, %scale : tensor<1x2x4x4xf32>
  %padded = tensor.pad %0 low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %zero : f32
  } : tensor<1x2x4x4xf32> to tensor<1x2x6x6xf32>
  %1 = tensor.empty() : tensor<1x3x4x4xf32>
  %2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%padded, %arg1 : tensor<1x2x6x6xf32>, tensor<3x2x3x3xf32>) outs(%1 : tensor<1x3x4x4xf32>) -> tensor<1x3x4x4xf32>
  return %2 : tensor<1x3x4x4xf32>
}

// The scale stays for a user that is not a linear operation.

// CHECK: func.func @keep_scale_for_other_user
// CHECK-SAME: %[[input:.*]]: tensor<4x2xf32>, %[[weights:.*]]: tensor<2x3xf32>
// CHECK: %[[scaled_input:.*]] = arith.mulf %[[input]]
// CHECK: %[[scaled:.*]] = arith.mulf %[[weights]]
// CHECK: %[[matmul:.*]] = linalg.matmul ins(%[[input]], %[[scaled]]
// CHECK: return %[[matmul]], %[[scaled_input]]
func.func @keep_scale_for_other_user(%arg0: tensor<4x2xf32>, %arg1: tensor<2x3xf32>) -> (tensor<4x3xf32>, tensor<4x2xf32>) {
  %scale = arith.constant dense<5.0> : tensor<4x2xf32>
  %0 = arith.mulf %arg0, %scale : tensor<4x2xf32>
  %1 = tensor.empty() : tensor<4x3xf32>
  %2 = linalg.matmul ins(%0, %arg1 : tensor<4x2xf32>, tensor<2x3xf32>) outs(%1 : tensor<4x3xf32>) -> tensor<4x3xf32>
  return %2, %0 : tensor<4x3xf32>, tensor<4x2xf32>
}

// A pad with a non-zero value does not commute with the scale.

// CHECK: func.func @nonzero_pad
// CHECK: %[[scaled_input:.*]] = arith.mulf
// CHECK: %[[padded:.*]] = tensor.pad %[[scaled_input]]
// CHECK: linalg.conv_2d_nchw_fchw
// CHECK-SAME: ins(%[[padded]], %{{.*}}
func.func @nonzero_pad(%arg0: tensor<1x2x4x4xf32>, %arg1: tensor<3x2x3x3xf32>) -> tensor<1x3x4x4xf32> {
  %one = arith.constant 1.0 : f32
  %scale = arith.constant dense<2.0> : tensor<1x2x4x4xf32>
  %0 = arith.mulf %arg0, %scale : tensor<1x2x4x4xf32>
  %padded = tensor.pad %0 low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %one : f32
  } : tensor<1x2x4x4xf32> to tensor<1x2x6x6xf32>
  %1 = tensor.empty() : tensor<1x3x4x4xf32>
  %2 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%padded, %arg1 : tensor<1x2x6x6xf32>, tensor<3x2x3x3xf32>) outs(%1 : tensor<1x3x4x4xf32>) -> tensor<1x3x4x4xf32>
  return %2 : tensor<1x3x4x4xf32>
}
