// RUN: heir-opt --linalg-canonicalizations %s | FileCheck %s

// The approximation attributes of a minimum reduction move to the minimum.

// CHECK: func.func @minimum
// CHECK: linalg.generic
// CHECK-NOT: attrs
// CHECK: arith.minimumf %{{.*}}, %{{.*}} {degree = 63 : i32, domain_lower = -1.000000e+00 : f64, domain_upper = 2.000000e+00 : f64} : f32
func.func @minimum(%x: tensor<4x3xf32>, %init: tensor<4xf32>) -> tensor<4xf32> {
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<4x3xf32>) outs(%init : tensor<4xf32>) attrs = {degree = 63 : i32, domain_lower = -1.0, domain_upper = 2.0} {
  ^bb0(%in: f32, %out: f32):
    %min = arith.minimumf %in, %out : f32
    linalg.yield %min : f32
  } -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
