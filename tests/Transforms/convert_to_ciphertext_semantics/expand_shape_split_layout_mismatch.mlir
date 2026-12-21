// RUN: heir-opt %s --convert-to-ciphertext-semantics --verify-diagnostics

// The result layout of this split is not the source layout read through the
// split (it puts element (i, j) in slot i + 2j, not 3i + j). Keeping the source
// ciphertext would read it under the wrong layout, so the pass must reject it.
#source = #tensor_ext.layout<"{ [i0] -> [ct, slot] : ct = 0 and (-i0 + slot) mod 8 = 0 and 0 <= i0 <= 5 and 0 <= slot <= 1023 }">
#transposed = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : ct = 0 and (-i0 - 2i1 + slot) mod 8 = 0 and 0 <= i0 <= 1 and 0 <= i1 <= 2 and 0 <= slot <= 1023 }">
module {
  func.func @split(%arg0: !secret.secret<tensor<6xf32>> {tensor_ext.layout = #source}) -> (!secret.secret<tensor<2x3xf32>> {tensor_ext.layout = #transposed}) {
    %0 = secret.generic(%arg0: !secret.secret<tensor<6xf32>> {tensor_ext.layout = #source}) {
    ^body(%input0: tensor<6xf32>):
      // expected-error@+1 {{the result layout of a tensor.expand_shape that splits a dimension must be its source layout read through the split}}
      %expanded = tensor.expand_shape %input0 [[0, 1]] output_shape [2, 3] {tensor_ext.layout = #transposed} : tensor<6xf32> into tensor<2x3xf32>
      secret.yield %expanded : tensor<2x3xf32>
    } -> (!secret.secret<tensor<2x3xf32>> {tensor_ext.layout = #transposed})
    return %0 : !secret.secret<tensor<2x3xf32>>
  }
}
