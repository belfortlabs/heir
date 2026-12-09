// RUN: heir-opt --linalg-canonicalizations --split-input-file %s | FileCheck %s

// CHECK: func.func @index_select
// CHECK-SAME: (%[[x:.*]]: tensor<2x4xf32>)
// CHECK-DAG: %[[matrix:.*]] = arith.constant dense<{{\[\[}}0.000000e+00, 1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00, 1.000000e+00], [1.000000e+00, 0.000000e+00, 0.000000e+00]]> : tensor<4x3xf32>
// CHECK-DAG: %[[init:.*]] = arith.constant dense<0.000000e+00> : tensor<1x3xf32>
// CHECK: %[[vector:.*]] = tensor.extract_slice %[[x]][1, 0] [1, 4] [1, 1] : tensor<2x4xf32> to tensor<4xf32>
// CHECK: %[[row:.*]] = tensor.expand_shape %[[vector]] {{\[\[}}0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
// CHECK: %[[product:.*]] = linalg.matmul ins(%[[row]], %[[matrix]] : tensor<1x4xf32>, tensor<4x3xf32>) outs(%[[init]] : tensor<1x3xf32>)
// CHECK-NOT: linalg.generic
// CHECK: return %[[product]]
func.func @index_select(%x: tensor<2x4xf32>) -> tensor<1x3xf32> {
  %c1 = arith.constant 1 : index
  %indices = arith.constant dense<[3, 0, 2]> : tensor<3xi64>
  %init = tensor.empty() : tensor<1x3xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%indices : tensor<3xi64>) outs(%init : tensor<1x3xf32>) {
  ^bb0(%in: i64, %out: f32):
    %i = arith.index_cast %in : i64 to index
    %e = tensor.extract %x[%c1, %i] : tensor<2x4xf32>
    linalg.yield %e : f32
  } -> tensor<1x3xf32>
  return %0 : tensor<1x3xf32>
}

// -----

// An index outside the source: left alone.

// CHECK: func.func @out_of_range
// CHECK: linalg.generic
func.func @out_of_range(%x: tensor<2x4xf32>) -> tensor<1x3xf32> {
  %c1 = arith.constant 1 : index
  %indices = arith.constant dense<[3, 4, 2]> : tensor<3xi64>
  %init = tensor.empty() : tensor<1x3xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%indices : tensor<3xi64>) outs(%init : tensor<1x3xf32>) {
  ^bb0(%in: i64, %out: f32):
    %i = arith.index_cast %in : i64 to index
    %e = tensor.extract %x[%c1, %i] : tensor<2x4xf32>
    linalg.yield %e : f32
  } -> tensor<1x3xf32>
  return %0 : tensor<1x3xf32>
}
