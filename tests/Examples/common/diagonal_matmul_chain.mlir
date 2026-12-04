// Two ciphertext-plaintext matmuls in a row, neither with coprime dimensions.
func.func @diagonal_matmul_chain(%arg0: tensor<8x12xf32> {secret.secret}, %arg1: tensor<12x6xf32>, %arg2: tensor<6x4xf32>) -> tensor<8x4xf32> {
  %cst0 = arith.constant dense<0.000000e+00> : tensor<8x6xf32>
  %cst1 = arith.constant dense<0.000000e+00> : tensor<8x4xf32>
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<8x12xf32>, tensor<12x6xf32>) outs(%cst0 : tensor<8x6xf32>) -> tensor<8x6xf32>
  %1 = linalg.matmul ins(%0, %arg2 : tensor<8x6xf32>, tensor<6x4xf32>) outs(%cst1 : tensor<8x4xf32>) -> tensor<8x4xf32>
  return %1 : tensor<8x4xf32>
}
