// RUN: heir-opt --early-bootstrap-placement=level-budget=1 %s | FileCheck %s

// The first convolution uses the whole level budget, so the second one needs a
// bootstrapped input. The pad and the reshapes around it are not operations
// on ciphertexts: the bootstrap goes on the tensor they are computed from, and
// the convolution still reads the padded tensor directly, which lets a layout
// pass fold the pad into the convolution.

// CHECK: func.func @conv
// CHECK: ^body(%[[x:.*]]: tensor<1x4x4x4xf32>):
// CHECK: %[[first:.*]] = linalg.conv_2d_nchw_fchw
// CHECK-SAME: ins(%[[x]],
// CHECK-NEXT: %[[boot:.*]] = mgmt.bootstrap %[[first]] : tensor<1x4x4x4xf32>
// CHECK-NEXT: %[[collapsed:.*]] = tensor.collapse_shape %[[boot]]
// CHECK-NEXT: %[[padded:.*]] = tensor.pad %[[collapsed]]
// CHECK: %[[expanded:.*]] = tensor.expand_shape %[[padded]]
// CHECK-NOT: mgmt.bootstrap
// CHECK: linalg.conv_2d_nchw_fchw
// CHECK-SAME: ins(%[[expanded]],
module attributes {scheme.ckks} {
  func.func @conv(%arg0: !secret.secret<tensor<1x4x4x4xf32>>, %pointwise: tensor<4x4x1x1xf32>, %filter: tensor<4x4x3x3xf32>, %bias: tensor<1x4x4x4xf32>) -> !secret.secret<tensor<1x4x4x4xf32>> {
    %zero = arith.constant 0.000000e+00 : f32
    %0 = secret.generic(%arg0: !secret.secret<tensor<1x4x4x4xf32>>) {
    ^body(%input0: tensor<1x4x4x4xf32>):
      %first = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%input0, %pointwise : tensor<1x4x4x4xf32>, tensor<4x4x1x1xf32>) outs(%bias : tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
      %collapsed = tensor.collapse_shape %first [[0, 1], [2], [3]] : tensor<1x4x4x4xf32> into tensor<4x4x4xf32>
      %padded = tensor.pad %collapsed low[0, 1, 1] high[0, 1, 1] {
      ^bb0(%i: index, %j: index, %k: index):
        tensor.yield %zero : f32
      } : tensor<4x4x4xf32> to tensor<4x6x6xf32>
      %expanded = tensor.expand_shape %padded [[0, 1], [2], [3]] output_shape [1, 4, 6, 6] : tensor<4x6x6xf32> into tensor<1x4x6x6xf32>
      %1 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%expanded, %filter : tensor<1x4x6x6xf32>, tensor<4x4x3x3xf32>) outs(%bias : tensor<1x4x4x4xf32>) -> tensor<1x4x4x4xf32>
      secret.yield %1 : tensor<1x4x4x4xf32>
    } -> !secret.secret<tensor<1x4x4x4xf32>>
    return %0 : !secret.secret<tensor<1x4x4x4xf32>>
  }
}
