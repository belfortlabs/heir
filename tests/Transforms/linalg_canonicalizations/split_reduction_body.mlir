// RUN: heir-opt --linalg-canonicalizations %s | FileCheck %s

// The sum of squares of an L2 norm, as torch exports it: the square moves
// out of the reduction and becomes a product.

// CHECK: func.func @sum_of_squares
// CHECK-SAME: (%[[x:.*]]: tensor<4x3xf32>, %[[init:.*]]: tensor<4xf32>)
// CHECK: %[[squares:.*]] = arith.mulf %[[x]], %[[x]] : tensor<4x3xf32>
// CHECK: %[[sum:.*]] = linalg.generic
// CHECK-SAME: iterator_types = ["parallel", "reduction"]
// CHECK-SAME: ins(%[[squares]] : tensor<4x3xf32>) outs(%[[init]] : tensor<4xf32>)
// CHECK-NEXT: ^bb0(%[[in:.*]]: f32, %[[out:.*]]: f32):
// CHECK-NEXT:   %[[add:.*]] = arith.addf %[[in]], %[[out]]
// CHECK-NEXT:   linalg.yield %[[add]]
// CHECK: return %[[sum]]
func.func @sum_of_squares(%x: tensor<4x3xf32>, %init: tensor<4xf32>) -> tensor<4xf32> {
  %two = arith.constant 2.0 : f32
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<4x3xf32>) outs(%init : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %abs = math.absf %in : f32
    %sq = math.powf %abs, %two : f32
    %sum = arith.addf %sq, %out : f32
    linalg.yield %sum : f32
  } -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
