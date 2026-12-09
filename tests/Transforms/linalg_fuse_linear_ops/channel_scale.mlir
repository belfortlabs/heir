// RUN: heir-opt --linalg-fuse-linear-ops %s | FileCheck %s

// A scale computed from other values, as a batch norm's 1 / sqrt(variance)
// is, is fused when it is broadcast along the result's channels.

// CHECK: func.func @fuse_computed_channel_scale
// CHECK-SAME: %[[input:.*]]: tensor<1x3x16x16xf32>, %[[weights:.*]]: tensor<8x3x3x3xf32>, %[[variance:.*]]: tensor<8xf32>
// CHECK: %[[scale:.*]] = math.rsqrt %[[variance]]
// CHECK: %[[broadcast:.*]] = linalg.broadcast ins(%[[scale]] : tensor<8xf32>) outs(%{{.*}} : tensor<8x3x3x3xf32>) dimensions = [1, 2, 3]
// CHECK: %[[scaled:.*]] = arith.mulf %[[weights]], %[[broadcast]]
// CHECK: %[[conv:.*]] = linalg.conv_2d_nchw_fchw
// CHECK-SAME: ins(%[[input]], %[[scaled]]
// CHECK: return %[[conv]]
func.func @fuse_computed_channel_scale(%arg0: tensor<1x3x16x16xf32>, %arg1: tensor<8x3x3x3xf32>, %arg2: tensor<8xf32>) -> tensor<1x8x14x14xf32> {
  %0 = tensor.empty() : tensor<1x8x14x14xf32>
  %1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%arg0, %arg1 : tensor<1x3x16x16xf32>, tensor<8x3x3x3xf32>) outs(%0 : tensor<1x8x14x14xf32>) -> tensor<1x8x14x14xf32>
  %scale = math.rsqrt %arg2 : tensor<8xf32>
  %2 = tensor.empty() : tensor<1x8x14x14xf32>
  %broadcasted = linalg.broadcast ins(%scale : tensor<8xf32>) outs(%2 : tensor<1x8x14x14xf32>) dimensions = [0, 2, 3]
  %3 = arith.mulf %1, %broadcasted : tensor<1x8x14x14xf32>
  return %3 : tensor<1x8x14x14xf32>
}

// A constant of the result's shape that varies along the channels only.

// CHECK: func.func @fuse_constant_channel_scale
// CHECK-SAME: %[[input:.*]]: tensor<1x2x4x4xf32>, %[[weights:.*]]: tensor<2x2x3x3xf32>
// CHECK: %[[scale:.*]] = arith.constant dense<[2.000000e+00, 3.000000e+00]> : tensor<2xf32>
// CHECK: %[[broadcast:.*]] = linalg.broadcast ins(%[[scale]] : tensor<2xf32>) outs(%{{.*}} : tensor<2x2x3x3xf32>) dimensions = [1, 2, 3]
// CHECK: %[[scaled:.*]] = arith.mulf %[[weights]], %[[broadcast]]
// CHECK: %[[conv:.*]] = linalg.conv_2d_nchw_fchw
// CHECK-SAME: ins(%[[input]], %[[scaled]]
// CHECK: return %[[conv]]
func.func @fuse_constant_channel_scale(%arg0: tensor<1x2x4x4xf32>, %arg1: tensor<2x2x3x3xf32>) -> tensor<1x2x2x2xf32> {
  %scale = arith.constant dense<[[[[2.0, 2.0], [2.0, 2.0]], [[3.0, 3.0], [3.0, 3.0]]]]> : tensor<1x2x2x2xf32>
  %0 = tensor.empty() : tensor<1x2x2x2xf32>
  %1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%arg0, %arg1 : tensor<1x2x4x4xf32>, tensor<2x2x3x3xf32>) outs(%0 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
  %2 = arith.mulf %1, %scale : tensor<1x2x2x2xf32>
  return %2 : tensor<1x2x2x2xf32>
}

// A scale that varies within a channel cannot be a scale of the weights, even
// when the dimension it varies along is as large as the channel dimension.

// CHECK: func.func @no_fuse_scale_along_other_dimension
// CHECK: %[[conv:.*]] = linalg.conv_2d_nchw_fchw
// CHECK: %[[scaled:.*]] = arith.mulf %[[conv]]
// CHECK: return %[[scaled]]
func.func @no_fuse_scale_along_other_dimension(%arg0: tensor<1x2x4x4xf32>, %arg1: tensor<2x2x3x3xf32>, %arg2: tensor<2xf32>) -> tensor<1x2x2x2xf32> {
  %0 = tensor.empty() : tensor<1x2x2x2xf32>
  %1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%arg0, %arg1 : tensor<1x2x4x4xf32>, tensor<2x2x3x3xf32>) outs(%0 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
  %2 = tensor.empty() : tensor<1x2x2x2xf32>
  %broadcasted = linalg.broadcast ins(%arg2 : tensor<2xf32>) outs(%2 : tensor<1x2x2x2xf32>) dimensions = [0, 1, 2]
  %3 = arith.mulf %1, %broadcasted : tensor<1x2x2x2xf32>
  return %3 : tensor<1x2x2x2xf32>
}

// CHECK: func.func @no_fuse_constant_scale_along_other_dimension
// CHECK: %[[conv:.*]] = linalg.conv_2d_nchw_fchw
// CHECK: %[[scaled:.*]] = arith.mulf %[[conv]]
// CHECK: return %[[scaled]]
func.func @no_fuse_constant_scale_along_other_dimension(%arg0: tensor<1x2x4x4xf32>, %arg1: tensor<2x2x3x3xf32>) -> tensor<1x2x2x2xf32> {
  %scale = arith.constant dense<[[[[2.0, 3.0], [2.0, 3.0]], [[2.0, 3.0], [2.0, 3.0]]]]> : tensor<1x2x2x2xf32>
  %0 = tensor.empty() : tensor<1x2x2x2xf32>
  %1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%arg0, %arg1 : tensor<1x2x4x4xf32>, tensor<2x2x3x3xf32>) outs(%0 : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
  %2 = arith.mulf %1, %scale : tensor<1x2x2x2xf32>
  return %2 : tensor<1x2x2x2xf32>
}

// A batch norm after a convolution: a shift, two scales and a shift. All of
// it goes into the weights and the initializer.

// CHECK: func.func @fuse_batch_norm
// CHECK: %[[conv:.*]] = linalg.conv_2d_nchw_fchw
// CHECK-NEXT: return %[[conv]]
func.func @fuse_batch_norm(%arg0: tensor<1x2x4x4xf32> {secret.secret}, %arg1: tensor<2x2x3x3xf32>, %mean: tensor<1x2x2x2xf32>, %variance: tensor<2xf32>, %beta: tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32> {
  %gamma = arith.constant dense<[[[[2.0, 2.0], [2.0, 2.0]], [[3.0, 3.0], [3.0, 3.0]]]]> : tensor<1x2x2x2xf32>
  %zero = arith.constant dense<0.0> : tensor<1x2x2x2xf32>
  %1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%arg0, %arg1 : tensor<1x2x4x4xf32>, tensor<2x2x3x3xf32>) outs(%zero : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
  %2 = arith.subf %1, %mean : tensor<1x2x2x2xf32>
  %scale = math.rsqrt %variance : tensor<2xf32>
  %3 = tensor.empty() : tensor<1x2x2x2xf32>
  %broadcasted = linalg.broadcast ins(%scale : tensor<2xf32>) outs(%3 : tensor<1x2x2x2xf32>) dimensions = [0, 2, 3]
  %4 = arith.mulf %2, %broadcasted : tensor<1x2x2x2xf32>
  %5 = arith.mulf %4, %gamma : tensor<1x2x2x2xf32>
  %6 = arith.addf %5, %beta : tensor<1x2x2x2xf32>
  return %6 : tensor<1x2x2x2xf32>
}
