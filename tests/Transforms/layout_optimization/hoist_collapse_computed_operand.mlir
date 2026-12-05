// RUN: heir-opt --layout-optimization=min-slot-count=64 --canonicalize %s | FileCheck %s

// The operand of the collapse is computed in the function, so hoisting the
// conversion above the collapse has a cost: that of converting the operand to
// the layout the hoister gives it, a layout of the rank-3 operand. The pass
// used to take the layout of the rank-2 result for the operand and crashed
// when it composed the two layouts.

#row_major_3d = #tensor_ext.layout<"{ [i0, i1, i2] -> [ct, slot] : i0 = 0 and ct = 0 and (-8i1 - i2 + slot) mod 32 = 0 and 0 <= i1 <= 3 and 0 <= i2 <= 7 and 0 <= slot <= 63 }">
#row_major = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : ct = 0 and (-8i0 - i1 + slot) mod 32 = 0 and 0 <= i0 <= 3 and 0 <= i1 <= 7 and 0 <= slot <= 63 }">
#column_major = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : ct = 0 and (-i0 - 4i1 + slot) mod 32 = 0 and 0 <= i0 <= 3 and 0 <= i1 <= 7 and 0 <= slot <= 63 }">
module {
  // The conversion moves above the collapse and the addition, onto the
  // argument, whose layout is free.
  // CHECK: func.func @collapse_hoist_computed_operand
  // CHECK-SAME: tensor_ext.layout = [[column_major_3d:#[a-z0-9_]+]]}
  // CHECK: secret.generic
  // CHECK-NEXT: ^body([[input0:.*]]: tensor<1x4x8xf32>)
  // CHECK-NEXT: [[sum:%.*]] = arith.addf [[input0]], [[input0]] {tensor_ext.layout = [[column_major_3d]]}
  // CHECK-NEXT: [[collapsed:%.*]] = tensor.collapse_shape [[sum]]
  // CHECK-NEXT: secret.yield [[collapsed]]
  func.func @collapse_hoist_computed_operand(%arg0: !secret.secret<tensor<1x4x8xf32>> {tensor_ext.layout = #row_major_3d}) -> (!secret.secret<tensor<4x8xf32>> {tensor_ext.layout = #column_major}) {
    %0 = secret.generic(%arg0: !secret.secret<tensor<1x4x8xf32>> {tensor_ext.layout = #row_major_3d}) {
    ^body(%input0: tensor<1x4x8xf32>):
      %sum = arith.addf %input0, %input0 {tensor_ext.layout = #row_major_3d} : tensor<1x4x8xf32>
      %collapsed = tensor.collapse_shape %sum [[0, 1], [2]] {tensor_ext.layout = #row_major} : tensor<1x4x8xf32> into tensor<4x8xf32>
      %1 = tensor_ext.convert_layout %collapsed <from_layout = #row_major, to_layout = #column_major> {tensor_ext.layout = #column_major} : tensor<4x8xf32>
      secret.yield %1 : tensor<4x8xf32>
    } -> (!secret.secret<tensor<4x8xf32>> {tensor_ext.layout = #column_major})
    return %0 : !secret.secret<tensor<4x8xf32>>
  }
}
