// RUN: heir-opt --convert-to-ciphertext-semantics=min-slot-count=16 %s | FileCheck %s

// A dense layer with a single output, as it reaches this pass: once the unit
// dimensions are dropped it is a dot product that accumulates into the bias,
// a cleartext tensor of rank zero, and a reshape to the 1x1 result. Packing
// a tensor of rank zero takes no loop over its elements.

#vector = #tensor_ext.strided_layout<shape = [8], slots = 16, digits = [(0, 1, 0, 1)]>
#rank_zero = #tensor_ext.strided_layout<shape = [], slots = 16, digits = [], period = 1>
#one_by_one = #tensor_ext.strided_layout<shape = [1, 1], slots = 16, digits = [], period = 1>

// The bias is copied to every slot.
// CHECK: func.func private @[[assign:_assign_layout_[0-9]+]](%[[bias:.*]]: tensor<f32>) -> tensor<1x16xf32>
// CHECK-DAG: %[[c0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[c1:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[c16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[zeros:.*]] = arith.constant dense<0.000000e+00> : tensor<1x16xf32>
// CHECK: %[[element:.*]] = tensor.extract %[[bias]][] : tensor<f32>
// CHECK: %[[packed:.*]] = scf.for %[[copy:.*]] = %[[c0]] to %[[c16]] step %[[c1]] iter_args(%[[acc:.*]] = %[[zeros]])
// CHECK:   %[[inserted:.*]] = tensor.insert %[[element]] into %[[acc]][%[[c0]], %[[copy]]]
// CHECK:   scf.yield %[[inserted]]
// CHECK: return %[[packed]]

// CHECK: func.func @dot
// CHECK-SAME: %[[x:[^:]*]]: !secret.secret<tensor<1x16xf32>>
// CHECK-SAME: %[[w:[^:]*]]: tensor<8xf32>, %[[b:[^:]*]]: tensor<f32>
// CHECK-SAME: -> (!secret.secret<tensor<1x16xf32>>
// CHECK: ^body(%[[x0:.*]]: tensor<1x16xf32>):
// CHECK: %[[init:.*]] = func.call @[[assign]](%[[b]]) : (tensor<f32>) -> tensor<1x16xf32>
// CHECK: %[[diagonals:.*]] = func.call @dot__pack_diagonals_0(%[[w]])
// CHECK: %[[products:.*]] = kernel.block_linear_transform %[[x0]], %[[diagonals]]
// CHECK-SAME: shifts = [0]
// CHECK: tensor_ext.rotate
// CHECK: %[[out:.*]] = arith.addf %{{.*}}, %[[init]] : tensor<1x16xf32>
// CHECK-NEXT: secret.yield %[[out]] : tensor<1x16xf32>
func.func @dot(%x: !secret.secret<tensor<8xf32>> {tensor_ext.layout = #vector}, %w: tensor<8xf32>, %b: tensor<f32>) -> (!secret.secret<tensor<1x1xf32>> {tensor_ext.layout = #one_by_one}) {
  %0 = secret.generic(%x: !secret.secret<tensor<8xf32>> {tensor_ext.layout = #vector}) {
  ^body(%x0: tensor<8xf32>):
    %init = tensor_ext.assign_layout %b <layout = #rank_zero> {tensor_ext.layout = #rank_zero} : tensor<f32>
    %dot = linalg.dot {tensor_ext.layout = #rank_zero} ins(%x0, %w : tensor<8xf32>, tensor<8xf32>) outs(%init : tensor<f32>) -> tensor<f32>
    %expanded = tensor.expand_shape %dot [] output_shape [1, 1] {tensor_ext.layout = #one_by_one} : tensor<f32> into tensor<1x1xf32>
    secret.yield %expanded : tensor<1x1xf32>
  } -> (!secret.secret<tensor<1x1xf32>> {tensor_ext.layout = #one_by_one})
  return %0 : !secret.secret<tensor<1x1xf32>>
}
