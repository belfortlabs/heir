// RUN: heir-opt --secretize='function=main' --torch-linalg-to-ckks='min-slot-count=4096' %s | FileCheck %s

// A linear layer with one output, as torch exports a regression model: the
// result is a tensor with a single element.

// CHECK: func.func @main
module {
  func.func @main(%arg0: tensor<1x4xf32>) -> tensor<1x1xf32> {
    %zero = arith.constant 0.000000e+00 : f32
    %weights = arith.constant dense<[[0.5], [-0.25], [1.0], [0.75]]> : tensor<4x1xf32>
    %bias = arith.constant dense<1.500000e+00> : tensor<1xf32>
    %empty = tensor.empty() : tensor<1x1xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x1xf32>) -> tensor<1x1xf32>
    %product = linalg.matmul ins(%arg0, %weights : tensor<1x4xf32>, tensor<4x1xf32>) outs(%init : tensor<1x1xf32>) -> tensor<1x1xf32>
    %sum = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%product, %bias : tensor<1x1xf32>, tensor<1xf32>) outs(%empty : tensor<1x1xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %result = arith.addf %in, %in_0 : f32
      linalg.yield %result : f32
    } -> tensor<1x1xf32>
    return %sum : tensor<1x1xf32>
  }
}
