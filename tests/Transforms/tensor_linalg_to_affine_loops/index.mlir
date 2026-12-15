// RUN: heir-opt --tensor-linalg-to-affine-loops %s | FileCheck %s

// A linalg.index in the body becomes the induction variable of its dimension.

// CHECK: func.func @lookup
// CHECK-SAME: (%[[rows:.*]]: tensor<4xindex>, %[[table:.*]]: tensor<8x3xf32>)
// CHECK-NOT: linalg.index
// CHECK: affine.for %[[i:.*]] = 0 to 4
// CHECK: affine.for %[[j:.*]] = 0 to 3
// CHECK: %[[row:.*]] = tensor.extract %[[rows]][%[[i]]]
// CHECK: %[[v:.*]] = tensor.extract %[[table]][%[[row]], %[[j]]]
// CHECK: tensor.insert %[[v]] into %{{.*}}[%[[i]], %[[j]]]
// CHECK-NOT: linalg.index
func.func @lookup(%rows: tensor<4xindex>, %table: tensor<8x3xf32>) -> tensor<4x3xf32> {
  %init = tensor.empty() : tensor<4x3xf32>
  %0 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%rows : tensor<4xindex>) outs(%init : tensor<4x3xf32>) {
  ^bb0(%in: index, %out: f32):
    %j = linalg.index 1 : index
    %v = tensor.extract %table[%in, %j] : tensor<8x3xf32>
    linalg.yield %v : f32
  } -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
