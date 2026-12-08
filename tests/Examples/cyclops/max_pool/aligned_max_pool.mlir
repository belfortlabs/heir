// The shape of tests/Transforms/convert_to_ciphertext_semantics/max_pool.mlir:
// a MaxPool1d(2) over 4 channels of 8 values in [0, 1], compiled for 64 slots.
// The windows tile each channel exactly, and the row-major input repeats the
// data in slots 32..63, which no window reads. Cyclops' gather clears them.
func.func @max_pool(%arg0: tensor<1x4x8xf32> {secret.secret}) -> tensor<1x4x4xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %0 = tensor.empty() : tensor<1x4x4xf32>
  %1 = linalg.fill ins(%neg_inf : f32) outs(%0 : tensor<1x4x4xf32>) -> tensor<1x4x4xf32>
  %window = tensor.empty() : tensor<2xf32>
  %2 = linalg.pooling_ncw_max {dilations = dense<1> : vector<1xi64>, domain_lower = 0.0 : f64, domain_upper = 1.0 : f64, strides = dense<2> : vector<1xi64>} ins(%arg0, %window : tensor<1x4x8xf32>, tensor<2xf32>) outs(%1 : tensor<1x4x4xf32>) -> tensor<1x4x4xf32>
  return %2 : tensor<1x4x4xf32>
}
