// RUN: heir-opt --convert-to-ciphertext-semantics=min-slot-count=16 %s | FileCheck %s

// A slice that stays in the slots of its operand but ends in an earlier
// ciphertext: the result is the leading ciphertexts of the operand.

#whole = #tensor_ext.strided_layout<shape = [32], slots = 16, digits = [(0, 1, 0, 1)]>
#front = #tensor_ext.strided_layout<shape = [8], slots = 16, digits = [(0, 1, 0, 1)]>

// CHECK: func.func @front
// CHECK-SAME: !secret.secret<tensor<2x16xf32>>
// CHECK: ^body(%[[x:.*]]: tensor<2x16xf32>):
// CHECK: %[[slice:.*]] = tensor.extract_slice %[[x]][0, 0] [1, 16] [1, 1] : tensor<2x16xf32> to tensor<1x16xf32>
// CHECK: %[[mul:.*]] = arith.mulf %[[slice]], %[[slice]]
// CHECK: secret.yield %[[mul]] : tensor<1x16xf32>
func.func @front(%arg0: !secret.secret<tensor<32xf32>> {tensor_ext.layout = #whole}) -> (!secret.secret<tensor<8xf32>> {tensor_ext.layout = #front}) {
  %0 = secret.generic(%arg0: !secret.secret<tensor<32xf32>> {tensor_ext.layout = #whole}) {
  ^body(%input0: tensor<32xf32>):
    %1 = tensor.extract_slice %input0[0] [8] [1] {tensor_ext.layout = #front} : tensor<32xf32> to tensor<8xf32>
    %2 = arith.mulf %1, %1 {tensor_ext.layout = #front} : tensor<8xf32>
    secret.yield %2 : tensor<8xf32>
  } -> (!secret.secret<tensor<8xf32>> {tensor_ext.layout = #front})
  return %0 : !secret.secret<tensor<8xf32>>
}
