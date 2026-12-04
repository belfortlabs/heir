// RUN: heir-opt --layout-propagation=min-slot-count=64 --convert-to-ciphertext-semantics=min-slot-count=64 %s | FileCheck %s

// A ciphertext-plaintext matmul packs its plaintext operand as the diagonals of
// a Kronecker expansion, which are mostly empty. For a secret X (4x4) and
// W (4x4), the expansion W^T kron I_4 is 16x16, and only the diagonals at
// multiples of 4 hold a value. The constant weight folds into those 4 rows
// only, so the full 16-row packed matrix is never built.

// CHECK: func.func @matmul_resource_weight
// CHECK: %[[DIAGS:.*]] = arith.constant dense_resource<matmul_weight_packed> : tensor<4x64xf32>
// CHECK: tensor_ext.rotate_and_reduce %{{.*}}, %[[DIAGS]]
// CHECK-SAME: steps = 16
// CHECK-SAME: tensor_ext.diagonal_indices = array<i32: 0, 4, 8, 12>
// CHECK-NOT: tensor<16x64xf32>
// CHECK-NOT: tensor.scatter
// Diagonal 0 holds W[b][b] = 1, 6, 11, 16, each repeated over the 4 slots of
// its row block.
// CHECK: matmul_weight_packed: "0x040000000000803F0000803F0000803F0000803F0000C0400000C0400000C0400000C04000003041000030410000304100003041000080410000804100008041000080410000803F

module attributes {
  backend.openfhe,
  backend.config_override = {has_kernel_linear_transform = true}
} {
func.func @matmul_resource_weight(%arg0: !secret.secret<tensor<4x4xf32>>) -> !secret.secret<tensor<4x4xf32>> {
  %out = arith.constant dense<0.000000e+00> : tensor<4x4xf32>
  %weight = arith.constant dense_resource<matmul_weight> : tensor<4x4xf32>
  %0 = secret.generic(%arg0 : !secret.secret<tensor<4x4xf32>>) {
  ^body(%input0: tensor<4x4xf32>):
    %1 = linalg.matmul ins(%input0, %weight : tensor<4x4xf32>, tensor<4x4xf32>) outs(%out : tensor<4x4xf32>) -> tensor<4x4xf32>
    secret.yield %1 : tensor<4x4xf32>
  } -> !secret.secret<tensor<4x4xf32>>
  return %0 : !secret.secret<tensor<4x4xf32>>
}
}

{-#
  dialect_resources: {
    builtin: {
      matmul_weight: "0x040000000000803F0000004000004040000080400000A0400000C0400000E040000000410000104100002041000030410000404100005041000060410000704100008041"
    }
  }
#-}
