// A ciphertext-plaintext matmul whose dimensions are not coprime, with a
// nonzero accumulator.
func.func @diagonal_matmul(%arg0: tensor<12x16xf32> {secret.secret}, %arg1: tensor<16x20xf32>) -> tensor<12x20xf32> {
  %cst = arith.constant dense<5.000000e-01> : tensor<12x20xf32>
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<12x16xf32>, tensor<16x20xf32>) outs(%cst : tensor<12x20xf32>) -> tensor<12x20xf32>
  return %0 : tensor<12x20xf32>
}
