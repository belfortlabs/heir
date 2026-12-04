// A plaintext-ciphertext matmul with a constant left operand: Y = A * X,
// with X a secret 12x16 input. No two dimensions are coprime, so it takes the
// diagonal kernel. The weight is a resource, as in a model that torch-mlir
// imports, so the packed weight takes the sparse fold:
//   A[i][r] = ((7i + 2r) mod 9 - 4) / 8, for i < 6 and r < 12
func.func @diagonal_matmul_weights_pt_ct(%x: tensor<12x16xf32> {secret.secret}) -> tensor<6x16xf32> {
  %a = arith.constant dense_resource<diagonal_matmul_a> : tensor<6x12xf32>
  %zero = arith.constant dense<0.000000e+00> : tensor<6x16xf32>
  %0 = linalg.matmul ins(%a, %x : tensor<6x12xf32>, tensor<12x16xf32>) outs(%zero : tensor<6x16xf32>) -> tensor<6x16xf32>
  return %0 : tensor<6x16xf32>
}

{-#
  dialect_resources: {
    builtin: {
      diagonal_matmul_a: "0x04000000000000BF000080BE000000000000803E0000003F0000C0BE000000BE0000003E0000C03E000000BF000080BE000000000000C03E000000BF000080BE000000000000803E0000003F0000C0BE000000BE0000003E0000C03E000000BF000080BE0000003E0000C03E000000BF000080BE000000000000803E0000003F0000C0BE000000BE0000003E0000C03E000000BF000000BE0000003E0000C03E000000BF000080BE000000000000803E0000003F0000C0BE000000BE0000003E0000C03E0000C0BE000000BE0000003E0000C03E000000BF000080BE000000000000803E0000003F0000C0BE000000BE0000003E0000003F0000C0BE000000BE0000003E0000C03E000000BF000080BE000000000000803E0000003F0000C0BE000000BE"
    }
  }
#-}
