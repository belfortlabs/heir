// RUN: heir-opt "--annotate-module=backend=lattigo scheme=ckks" --torch-linalg-to-ckks=min-slot-count=16 %s | FileCheck %s
// RUN: heir-opt "--annotate-module=backend=openfhe scheme=ckks" --torch-linalg-to-ckks=min-slot-count=16 %s | FileCheck %s

// Each channel is one ciphertext. The secret operand of the concatenation
// is moved by a linear transform that writes only some of the result's
// ciphertexts, and the cleartext operand is packed into the other rows and
// added. The pipeline must lower this to scheme operations.

// CHECK: func.func @concat_cleartext
// CHECK-NOT: tensor.insert_slice
// CHECK-NOT: secret.generic
// CHECK: return
func.func @concat_cleartext(%x: tensor<1x2x4x4xf32> {secret.secret}, %c: tensor<1x3x4x4xf32>) -> tensor<1x5x4x4xf32> {
  %out = tensor.concat dim(1) %x, %c : (tensor<1x2x4x4xf32>, tensor<1x3x4x4xf32>) -> tensor<1x5x4x4xf32>
  return %out : tensor<1x5x4x4xf32>
}
