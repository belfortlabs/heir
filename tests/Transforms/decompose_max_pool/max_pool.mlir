// RUN: heir-opt --decompose-max-pool --mlir-print-local-scope %s | FileCheck %s

// A 2x2 window with stride 2 and one row and column of padding in front. The
// tap at window position (1, 1) never reads padding; the other three taps
// are replaced by it where they do.

// CHECK: func.func @max_pool
// CHECK-SAME: (%[[x:.*]]: tensor<1x1x3x3xf32>)
// CHECK: %[[zero:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[padded:.*]] = tensor.pad %[[x]] low[0, 0, 1, 1] high[0, 0, 0, 0]
// CHECK: tensor.yield %[[zero]] : f32
// CHECK: %[[anchor:.*]] = tensor.extract_slice %[[padded]][0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 2, 2]
// CHECK: %[[tap00:.*]] = tensor.extract_slice %[[padded]][0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 2, 2]
// CHECK: %[[mask:.*]] = linalg.broadcast
// CHECK: %[[stand_in:.*]] = arith.mulf %[[anchor]], %[[mask]]
// CHECK: %[[t00:.*]] = arith.addf %[[tap00]], %[[stand_in]]
// CHECK: %[[zeros:.*]] = arith.constant dense<0.000000e+00> : tensor<1x1x2x2xf32>
// CHECK: %[[diff:.*]] = arith.subf %[[t00]],
// CHECK: %[[relu:.*]] = arith.maximumf %[[diff]], %[[zeros]] {degree = 31 : i32, domain_lower = -4.000000e+00 : f64, domain_upper = 4.000000e+00 : f64}
// CHECK: arith.addf %{{.*}}, %[[relu]]
// CHECK-NOT: linalg.pooling_nchw_max
// CHECK: return
func.func @max_pool(%x: tensor<1x1x3x3xf32>) -> tensor<1x1x2x2xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %padded = tensor.pad %x low[0, 0, 1, 1] high[0, 0, 0, 0] {
  ^bb0(%a: index, %b: index, %c: index, %d: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x1x3x3xf32> to tensor<1x1x4x4xf32>
  %empty = tensor.empty() : tensor<1x1x2x2xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %out = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>, domain_lower = -1.0, domain_upper = 3.0, degree = 31 : i32} ins(%padded, %window : tensor<1x1x4x4xf32>, tensor<2x2xf32>) outs(%init : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  return %out : tensor<1x1x2x2xf32>
}

// A zero pad is not the identity of the maximum: the padded tensor is read as
// it is and no tap needs a stand-in.

// CHECK: func.func @zero_padded
// CHECK: %[[padded:.*]] = tensor.pad
// CHECK-NOT: tensor.pad
// CHECK-NOT: linalg.broadcast
// CHECK: arith.maximumf
// CHECK: return
func.func @zero_padded(%x: tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32> {
  %zero = arith.constant 0.0 : f32
  %padded = tensor.pad %x low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%a: index, %b: index, %c: index, %d: index):
    tensor.yield %zero : f32
  } : tensor<1x1x2x2xf32> to tensor<1x1x4x4xf32>
  %init = tensor.empty() : tensor<1x1x2x2xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %out = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%padded, %window : tensor<1x1x4x4xf32>, tensor<2x2xf32>) outs(%init : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  return %out : tensor<1x1x2x2xf32>
}

// A pooling over one window dimension, with padding in front: the tap at
// window position 1 stands in for the tap at position 0 at the first window.

// CHECK: func.func @max_pool_1d
// CHECK-SAME: (%[[x:.*]]: tensor<1x2x3xf32>)
// CHECK: %[[zero:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[padded:.*]] = tensor.pad %[[x]] low[0, 0, 1] high[0, 0, 0]
// CHECK: %[[anchor:.*]] = tensor.extract_slice %[[padded]][0, 0, 1] [1, 2, 2] [1, 1, 2]
// CHECK: %[[tap0:.*]] = tensor.extract_slice %[[padded]][0, 0, 0] [1, 2, 2] [1, 1, 2]
// CHECK: %[[mask:.*]] = linalg.broadcast ins(%{{.*}} : tensor<2xf32>)
// CHECK-SAME: dimensions = [0, 1]
// CHECK: %[[stand_in:.*]] = arith.mulf %[[anchor]], %[[mask]]
// CHECK: %[[t0:.*]] = arith.addf %[[tap0]], %[[stand_in]]
// CHECK: %[[diff:.*]] = arith.subf %[[t0]], %[[anchor]]
// CHECK: %[[relu:.*]] = arith.maximumf %[[diff]],
// CHECK: arith.addf %[[anchor]], %[[relu]]
// CHECK-NOT: linalg.pooling_ncw_max
// CHECK: return
func.func @max_pool_1d(%x: tensor<1x2x3xf32>) -> tensor<1x2x2xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %padded = tensor.pad %x low[0, 0, 1] high[0, 0, 0] {
  ^bb0(%a: index, %b: index, %c: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x2x3xf32> to tensor<1x2x4xf32>
  %empty = tensor.empty() : tensor<1x2x2xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
  %window = tensor.empty() : tensor<2xf32>
  %out = linalg.pooling_ncw_max {dilations = dense<1> : vector<1xi64>, strides = dense<2> : vector<1xi64>} ins(%padded, %window : tensor<1x2x4xf32>, tensor<2xf32>) outs(%init : tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
  return %out : tensor<1x2x2xf32>
}

// Channels last.

// CHECK: func.func @max_pool_nhwc
// CHECK-SAME: (%[[x:.*]]: tensor<1x4x4x3xf32>)
// CHECK: tensor.extract_slice %[[x]][0, 0, 0, 0] [1, 2, 2, 3] [1, 2, 2, 1]
// CHECK: tensor.extract_slice %[[x]][0, 0, 1, 0] [1, 2, 2, 3] [1, 2, 2, 1]
// CHECK-NOT: linalg.pooling_nhwc_max
// CHECK: return
func.func @max_pool_nhwc(%x: tensor<1x4x4x3xf32>) -> tensor<1x2x2x3xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %empty = tensor.empty() : tensor<1x2x2x3xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<1x2x2x3xf32>) -> tensor<1x2x2x3xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %out = linalg.pooling_nhwc_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%x, %window : tensor<1x4x4x3xf32>, tensor<2x2xf32>) outs(%init : tensor<1x2x2x3xf32>) -> tensor<1x2x2x3xf32>
  return %out : tensor<1x2x2x3xf32>
}

// Stride 1 with padding on both sides, so the padded tensor is larger than
// the result and the tap at window position 0 reads it from its start. The
// tap in the middle never reads padding.

// CHECK: func.func @max_pool_stride_1
// CHECK-SAME: (%[[x:.*]]: tensor<1x2x4xf32>)
// CHECK: %[[zero:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[padded:.*]] = tensor.pad %[[x]] low[0, 0, 1] high[0, 0, 1]
// CHECK: tensor.yield %[[zero]] : f32
// CHECK: %[[anchor:.*]] = tensor.extract_slice %[[padded]][0, 0, 1] [1, 2, 4] [1, 1, 1]
// CHECK: %[[tap0:.*]] = tensor.extract_slice %[[padded]][0, 0, 0] [1, 2, 4] [1, 1, 1]
// CHECK: %[[mask0:.*]] = linalg.broadcast ins(%{{.*}} : tensor<4xf32>)
// CHECK: %[[stand_in0:.*]] = arith.mulf %[[anchor]], %[[mask0]]
// CHECK: %[[t0:.*]] = arith.addf %[[tap0]], %[[stand_in0]]
// CHECK: %[[tap2:.*]] = tensor.extract_slice %[[padded]][0, 0, 2] [1, 2, 4] [1, 1, 1]
// CHECK: %[[mask2:.*]] = linalg.broadcast ins(%{{.*}} : tensor<4xf32>)
// CHECK: %[[stand_in2:.*]] = arith.mulf %[[anchor]], %[[mask2]]
// CHECK: %[[t2:.*]] = arith.addf %[[tap2]], %[[stand_in2]]
// CHECK-NOT: linalg.pooling_ncw_max
// CHECK: return
func.func @max_pool_stride_1(%x: tensor<1x2x4xf32>) -> tensor<1x2x4xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %padded = tensor.pad %x low[0, 0, 1] high[0, 0, 1] {
  ^bb0(%a: index, %b: index, %c: index):
    tensor.yield %neg_inf : f32
  } : tensor<1x2x4xf32> to tensor<1x2x6xf32>
  %empty = tensor.empty() : tensor<1x2x4xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %window = tensor.empty() : tensor<3xf32>
  %out = linalg.pooling_ncw_max {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%padded, %window : tensor<1x2x6xf32>, tensor<3xf32>) outs(%init : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  return %out : tensor<1x2x4xf32>
}

// A dilated window: the taps are two elements apart.

// CHECK: func.func @max_pool_dilated
// CHECK-SAME: (%[[x:.*]]: tensor<1x2x8xf32>)
// CHECK: tensor.extract_slice %[[x]][0, 0, 0] [1, 2, 3] [1, 1, 2]
// CHECK: tensor.extract_slice %[[x]][0, 0, 2] [1, 2, 3] [1, 1, 2]
// CHECK-NOT: linalg.pooling_ncw_max
// CHECK: return
func.func @max_pool_dilated(%x: tensor<1x2x8xf32>) -> tensor<1x2x3xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %empty = tensor.empty() : tensor<1x2x3xf32>
  %init = linalg.fill ins(%neg_inf : f32) outs(%empty : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  %window = tensor.empty() : tensor<2xf32>
  %out = linalg.pooling_ncw_max {dilations = dense<2> : vector<1xi64>, strides = dense<2> : vector<1xi64>} ins(%x, %window : tensor<1x2x8xf32>, tensor<2xf32>) outs(%init : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  return %out : tensor<1x2x3xf32>
}
