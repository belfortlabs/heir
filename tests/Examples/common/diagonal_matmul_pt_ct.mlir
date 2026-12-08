// A plaintext-ciphertext matmul whose dimensions are not coprime.
func.func @diagonal_matmul_pt_ct(%arg0: tensor<6x8xf32>, %arg1: tensor<8x10xf32> {secret.secret}) -> tensor<6x10xf32> {
  %cst = arith.constant dense<0.000000e+00> : tensor<6x10xf32>
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<6x8xf32>, tensor<8x10xf32>) outs(%cst : tensor<6x10xf32>) -> tensor<6x10xf32>
  return %0 : tensor<6x10xf32>
}
