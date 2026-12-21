// A reshape that splits a dimension, as `x.view(1, 3, 4)` exports from
// PyTorch, then a weight per position and a sum over the split dimension.
// The result is right only if element (0, i, j) reads source element 4i + j.
func.func @expand_shape_split(%arg0: tensor<1x12xf32> {secret.secret}) -> tensor<1x3xf32> {
  %weights = arith.constant dense<[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]]> : tensor<1x3x4xf32>
  %zero = arith.constant dense<0.0> : tensor<1x3xf32>
  %expanded = tensor.expand_shape %arg0 [[0], [1, 2]] output_shape [1, 3, 4] : tensor<1x12xf32> into tensor<1x3x4xf32>
  %weighted = arith.mulf %expanded, %weights : tensor<1x3x4xf32>
  %sum = linalg.reduce ins(%weighted : tensor<1x3x4xf32>) outs(%zero : tensor<1x3xf32>) dimensions = [2]
    (%in: f32, %acc: f32) {
      %add = arith.addf %in, %acc : f32
      linalg.yield %add : f32
    }
  return %sum : tensor<1x3xf32>
}
