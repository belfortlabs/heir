// RUN: heir-opt --linalg-canonicalizations --split-input-file %s | FileCheck %s

// A nearest-neighbour upsampling by two along the last two axes, as torch
// exports it.

// CHECK: func @upsample
// CHECK-SAME: %[[x:.*]]: tensor<1x3x4x4xf32>
// CHECK: %[[init:.*]] = tensor.empty() : tensor<1x3x4x2x4x2xf32>
// CHECK: %[[repeated:.*]] = linalg.broadcast ins(%[[x]] : tensor<1x3x4x4xf32>) outs(%[[init]] : tensor<1x3x4x2x4x2xf32>) dimensions = [3, 5]
// CHECK: %[[result:.*]] = tensor.collapse_shape %[[repeated]] {{\[\[}}0], [1], [2, 3], [4, 5]] : tensor<1x3x4x2x4x2xf32> into tensor<1x3x8x8xf32>
// CHECK: return %[[result]]
func.func @upsample(%x: tensor<1x3x4x4xf32>) -> tensor<1x3x8x8xf32> {
  %c0 = arith.constant 0 : index
  %two = arith.constant 2.000000e+00 : f32
  %zero = arith.constant 0.000000e+00 : f32
  %three = arith.constant 3.000000e+00 : f32
  %init = tensor.empty() : tensor<1x3x8x8xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} outs(%init : tensor<1x3x8x8xf32>) {
  ^bb0(%out: f32):
    %i1 = linalg.index 1 : index
    %i2 = linalg.index 2 : index
    %i3 = linalg.index 3 : index
    %1 = arith.index_cast %i2 : index to i64
    %2 = arith.sitofp %1 : i64 to f32
    %3 = arith.divf %2, %two : f32
    %4 = math.floor %3 : f32
    %5 = arith.maximumf %4, %zero : f32
    %6 = arith.minimumf %5, %three : f32
    %7 = arith.fptosi %6 : f32 to i64
    %8 = arith.index_cast %7 : i64 to index
    %9 = arith.index_cast %i3 : index to i64
    %10 = arith.sitofp %9 : i64 to f32
    %11 = arith.divf %10, %two : f32
    %12 = math.floor %11 : f32
    %13 = arith.maximumf %12, %zero : f32
    %14 = arith.minimumf %13, %three : f32
    %15 = arith.fptosi %14 : f32 to i64
    %16 = arith.index_cast %15 : i64 to index
    %extracted = tensor.extract %x[%c0, %i1, %8, %16] : tensor<1x3x4x4xf32>
    linalg.yield %extracted : f32
  } -> tensor<1x3x8x8xf32>
  return %0 : tensor<1x3x8x8xf32>
}

// -----

// The indices are not those of a repetition: the gather reverses an axis.

// CHECK: func @reversed
// CHECK: linalg.generic
// CHECK: tensor.extract
func.func @reversed(%x: tensor<4xf32>) -> tensor<4xf32> {
  %c3 = arith.constant 3 : index
  %init = tensor.empty() : tensor<4xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%init : tensor<4xf32>) {
  ^bb0(%out: f32):
    %i = linalg.index 0 : index
    %j = arith.subi %c3, %i : index
    %extracted = tensor.extract %x[%j] : tensor<4xf32>
    linalg.yield %extracted : f32
  } -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// An index that depends on another axis of the result.

// CHECK: func @transposed
// CHECK: linalg.generic
// CHECK: tensor.extract
func.func @transposed(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %init = tensor.empty() : tensor<4x4xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%init : tensor<4x4xf32>) {
  ^bb0(%out: f32):
    %i = linalg.index 0 : index
    %j = linalg.index 1 : index
    %extracted = tensor.extract %x[%j, %i] : tensor<4x4xf32>
    linalg.yield %extracted : f32
  } -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}
