// RUN: heir-opt --layout-propagation %s | FileCheck %s

// An expand that splits a dimension moves no data: result element (i, j)
// keeps the slot of source element 3i + j.

// CHECK-DAG: #tensor_ext.layout<"{ [i0] -> [ct, slot] : ct = 0 and (-i0 + slot) mod 8 = 0 and 0 <= i0 <= 5 and 0 <= slot <= 1023 }">
// CHECK-DAG: #[[SPLIT:.*]] = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : ct = 0 and (-3i0 - i1 + slot) mod 8 = 0 and 0 <= i0 <= 1 and 0 <= i1 <= 2 and 0 <= slot <= 1023 }">
module {
  // CHECK: func.func @split
  func.func @split(%arg0: !secret.secret<tensor<6xf32>>) -> !secret.secret<tensor<2x3xf32>> {
    %cst = arith.constant dense<1.0> : tensor<2x3xf32>
    %0 = secret.generic(%arg0: !secret.secret<tensor<6xf32>>) {
    ^body(%input0: tensor<6xf32>):
      // CHECK: tensor.expand_shape
      // CHECK-SAME: tensor_ext.layout = #[[SPLIT]]
      %expanded = tensor.expand_shape %input0 [[0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
      %1 = arith.addf %expanded, %cst : tensor<2x3xf32>
      secret.yield %1 : tensor<2x3xf32>
    } -> !secret.secret<tensor<2x3xf32>>
    return %0 : !secret.secret<tensor<2x3xf32>>
  }
}
