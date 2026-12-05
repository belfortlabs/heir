// RUN: heir-opt --strided-layout-propagation=min-slot-count=1024 %s | FileCheck %s
// RUN: heir-opt --strided-layout-propagation=min-slot-count=1024 \
// RUN:   --convert-to-ciphertext-semantics=min-slot-count=1024 %s \
// RUN:   | FileCheck %s --check-prefix=CONVERT

// CHECK-DAG: #[[in:.*]] = #tensor_ext.strided_layout<shape = [2, 4], slots = 1024, digits = [(0, 1, 0, 4), (1, 1, 0, 1)]>
// CHECK-DAG: #[[sliced:.*]] = #tensor_ext.strided_layout<shape = [2, 3], slots = 1024, digits = [(0, 1, 0, 4), (1, 1, 0, 1)]>
// CHECK-DAG: #[[padded:.*]] = #tensor_ext.strided_layout<shape = [2, 6],

// Slices of a zero padded tensor, as the taps of a padded max pool are. The
// pad is folded into the slices: it keeps the layout of the tensor that is
// padded, and each slice is a linear transform that reads that tensor. A
// slice that starts in the padding has zeros where it reads padding.

// CHECK: func.func @padded_slices
// CHECK: tensor.pad
// CHECK: tensor_ext.layout = #[[in]]
// CHECK: tensor.extract_slice
// CHECK-SAME: tensor_ext.layout = #[[in]]
// CHECK: tensor.extract_slice
// CHECK-SAME: tensor_ext.layout = #[[in]]
// CHECK: arith.addf
// CHECK-SAME: tensor_ext.layout = #[[in]]

// CONVERT: func.func @padded_slices
// CONVERT-SAME: (%[[x:.*]]: !secret.secret<tensor<1x1024xf32>>
// CONVERT: ^body(%[[x0:.*]]: tensor<1x1024xf32>):
// CONVERT: %[[left:.*]] = kernel.block_linear_transform %[[x0]],
// CONVERT-SAME: shifts = [1023]
// CONVERT: %[[right:.*]] = kernel.block_linear_transform %[[x0]],
// CONVERT-SAME: shifts = [1]
// CONVERT: arith.addf %[[left]], %[[right]]
func.func @padded_slices(%x: !secret.secret<tensor<2x4xf32>>) -> !secret.secret<tensor<2x4xf32>> {
  %zero = arith.constant 0.000000e+00 : f32
  %0 = secret.generic(%x: !secret.secret<tensor<2x4xf32>>) {
  ^body(%x0: tensor<2x4xf32>):
    %padded = tensor.pad %x0 low[0, 1] high[0, 1] {
    ^bb0(%i: index, %j: index):
      tensor.yield %zero : f32
    } : tensor<2x4xf32> to tensor<2x6xf32>
    %left = tensor.extract_slice %padded[0, 0] [2, 4] [1, 1] : tensor<2x6xf32> to tensor<2x4xf32>
    %right = tensor.extract_slice %padded[0, 2] [2, 4] [1, 1] : tensor<2x6xf32> to tensor<2x4xf32>
    %sum = arith.addf %left, %right : tensor<2x4xf32>
    secret.yield %sum : tensor<2x4xf32>
  } -> !secret.secret<tensor<2x4xf32>>
  return %0 : !secret.secret<tensor<2x4xf32>>
}

// A padded tensor that is also read slot by slot exists as ciphertexts in a
// layout of its own. A slice of it reads those ciphertexts, not the tensor
// that was padded.

// CHECK: func.func @materialized_pad
// CHECK: tensor.pad
// CHECK: tensor_ext.layout = #[[padded]]
// CHECK: tensor.extract_slice
// CHECK-SAME: tensor_ext.layout = #[[sliced]]

// CONVERT: func.func @materialized_pad
// CONVERT: ^body(%[[x0:.*]]: tensor<1x1024xf32>):
// CONVERT: %[[padded:.*]] = kernel.block_linear_transform %[[x0]],
// CONVERT: %[[slice:.*]] = kernel.block_linear_transform %[[padded]],
// CONVERT: %[[square:.*]] = arith.mulf %[[padded]], %[[padded]]
// CONVERT: secret.yield %[[slice]], %[[square]]
func.func @materialized_pad(%x: !secret.secret<tensor<2x4xf32>>) -> (!secret.secret<tensor<2x3xf32>>, !secret.secret<tensor<2x6xf32>>) {
  %zero = arith.constant 0.000000e+00 : f32
  %0, %1 = secret.generic(%x: !secret.secret<tensor<2x4xf32>>) {
  ^body(%x0: tensor<2x4xf32>):
    %padded = tensor.pad %x0 low[0, 1] high[0, 1] {
    ^bb0(%i: index, %j: index):
      tensor.yield %zero : f32
    } : tensor<2x4xf32> to tensor<2x6xf32>
    %slice = tensor.extract_slice %padded[0, 0] [2, 3] [1, 2] : tensor<2x6xf32> to tensor<2x3xf32>
    %square = arith.mulf %padded, %padded : tensor<2x6xf32>
    secret.yield %slice, %square : tensor<2x3xf32>, tensor<2x6xf32>
  } -> (!secret.secret<tensor<2x3xf32>>, !secret.secret<tensor<2x6xf32>>)
  return %0, %1 : !secret.secret<tensor<2x3xf32>>, !secret.secret<tensor<2x6xf32>>
}
