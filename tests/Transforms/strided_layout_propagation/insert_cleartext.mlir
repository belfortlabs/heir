// RUN: heir-opt --strided-layout-propagation=min-slot-count=1024 %s | FileCheck %s

// A cleartext tensor inserted into a secret tensor is packed in the layout
// that its box has within the secret tensor, so that it is added in place.

// CHECK-DAG: #[[rows8:.*]] = #tensor_ext.strided_layout<shape = [8, 4], slots = 1024, digits = [(0, 1, 0, 4), (1, 1, 0, 1)]>
// CHECK-DAG: #[[box:.*]] = #tensor_ext.strided_layout<shape = [2, 4], slots = 1024, digits = [(0, 1, 0, 4), (1, 1, 0, 1)], offset = 12>
// CHECK-DAG: #[[rows5:.*]] = #tensor_ext.strided_layout<shape = [5, 4], slots = 1024, digits = [(0, 1, 0, 4), (1, 1, 0, 1)]>
// CHECK: func.func @cleartext_into_secret
// CHECK-SAME: %[[c:[^:]*]]: tensor<2x4xf32>)
// CHECK: ^body(%[[x:.*]]: tensor<8x4xf32>):
// CHECK: %[[packed:.*]] = tensor_ext.assign_layout %[[c]] <layout = #[[box]]>
// CHECK: tensor.insert_slice %[[packed]] into %[[x]][3, 0] [2, 4] [1, 1] {tensor_ext.layout = #[[rows8]]}
func.func @cleartext_into_secret(%x: !secret.secret<tensor<8x4xf32>>, %c: tensor<2x4xf32>) -> !secret.secret<tensor<8x4xf32>> {
  %0 = secret.generic(%x: !secret.secret<tensor<8x4xf32>>) {
  ^body(%x0: tensor<8x4xf32>):
    %1 = tensor.insert_slice %c into %x0[3, 0] [2, 4] [1, 1] : tensor<2x4xf32> into tensor<8x4xf32>
    secret.yield %1 : tensor<8x4xf32>
  } -> !secret.secret<tensor<8x4xf32>>
  return %0 : !secret.secret<tensor<8x4xf32>>
}

// A cleartext tensor that a secret tensor is inserted into is packed in the
// layout of the result, with the box of the insertion set to zero.

// CHECK: func.func @secret_into_cleartext
// CHECK-SAME: %[[d:[^:]*]]: tensor<8x4xf32>)
// CHECK: ^body(%[[x:.*]]: tensor<2x4xf32>):
// CHECK: %[[zeros:.*]] = arith.constant dense<0.000000e+00> : tensor<2x4xf32>
// CHECK: %[[cleared:.*]] = tensor.insert_slice %[[zeros]] into %[[d]][3, 0] [2, 4] [1, 1]
// CHECK: %[[packed:.*]] = tensor_ext.assign_layout %[[cleared]] <layout = #[[rows8]]>
// CHECK: tensor.insert_slice %[[x]] into %[[packed]][3, 0] [2, 4] [1, 1] {tensor_ext.layout = #[[rows8]]}
func.func @secret_into_cleartext(%x: !secret.secret<tensor<2x4xf32>>, %d: tensor<8x4xf32>) -> !secret.secret<tensor<8x4xf32>> {
  %0 = secret.generic(%x: !secret.secret<tensor<2x4xf32>>) {
  ^body(%x0: tensor<2x4xf32>):
    %1 = tensor.insert_slice %x0 into %d[3, 0] [2, 4] [1, 1] : tensor<2x4xf32> into tensor<8x4xf32>
    secret.yield %1 : tensor<8x4xf32>
  } -> !secret.secret<tensor<8x4xf32>>
  return %0 : !secret.secret<tensor<8x4xf32>>
}

// The chain of insertions that a concatenation of a cleartext tensor with a
// secret one decomposes into. What the first insertion leaves undefined
// becomes zero, and the box of the secret tensor needs no clearing.

// CHECK: func.func @concat
// CHECK-SAME: %[[c:[^:]*]]: tensor<3x4xf32>)
// CHECK: %[[zeros:.*]] = arith.constant dense<0.000000e+00> : tensor<5x4xf32>
// CHECK: %[[first:.*]] = tensor.insert_slice %[[c]] into %[[zeros]][0, 0] [3, 4] [1, 1]
// CHECK: ^body(%[[x:.*]]: tensor<2x4xf32>):
// CHECK-NOT: tensor.insert_slice
// CHECK: %[[packed:.*]] = tensor_ext.assign_layout %[[first]] <layout = #[[rows5]]>
// CHECK: tensor.insert_slice %[[x]] into %[[packed]][3, 0] [2, 4] [1, 1] {tensor_ext.layout = #[[rows5]]}
func.func @concat(%x: !secret.secret<tensor<2x4xf32>>, %c: tensor<3x4xf32>) -> !secret.secret<tensor<5x4xf32>> {
  %empty = tensor.empty() : tensor<5x4xf32>
  %first = tensor.insert_slice %c into %empty[0, 0] [3, 4] [1, 1] : tensor<3x4xf32> into tensor<5x4xf32>
  %0 = secret.generic(%x: !secret.secret<tensor<2x4xf32>>) {
  ^body(%x0: tensor<2x4xf32>):
    %1 = tensor.insert_slice %x0 into %first[3, 0] [2, 4] [1, 1] : tensor<2x4xf32> into tensor<5x4xf32>
    secret.yield %1 : tensor<5x4xf32>
  } -> !secret.secret<tensor<5x4xf32>>
  return %0 : !secret.secret<tensor<5x4xf32>>
}
