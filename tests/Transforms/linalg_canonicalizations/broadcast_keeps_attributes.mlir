// RUN: heir-opt --linalg-canonicalizations %s | FileCheck %s

// A division by a broadcast operand keeps the domain of its approximation
// when the broadcast is materialized.

// CHECK: func.func @divide
// CHECK: arith.divf %{{.*}}, %{{.*}} {domain_lower = 2.500000e-01 : f64, domain_upper = 8.000000e+00 : f64} : tensor<4x3xf32>
func.func @divide(%x: tensor<4x3xf32>, %norm: tensor<4xf32>) -> tensor<4x3xf32> {
  %init = tensor.empty() : tensor<4x3xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%x, %norm : tensor<4x3xf32>, tensor<4xf32>) outs(%init : tensor<4x3xf32>) attrs = {domain_lower = 0.25, domain_upper = 8.0} {
  ^bb0(%in: f32, %in_0: f32, %out: f32):
    %q = arith.divf %in, %in_0 : f32
    linalg.yield %q : f32
  } -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}

// A generic that stays a generic, here because it reads a unit dimension:
// the attributes move to the operation in its body, where they survive the
// rewrite that drops the unit dimension.

// CHECK: func.func @divide_unit_dim
// CHECK: linalg.generic
// CHECK-NOT: attrs
// CHECK: arith.divf %{{.*}}, %{{.*}} {domain_lower = 2.500000e-01 : f64, domain_upper = 8.000000e+00 : f64} : f32
func.func @divide_unit_dim(%x: tensor<4x3xf32>, %norm: tensor<4x1xf32>) -> tensor<4x3xf32> {
  %init = tensor.empty() : tensor<4x3xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, 0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%x, %norm : tensor<4x3xf32>, tensor<4x1xf32>) outs(%init : tensor<4x3xf32>) attrs = {domain_lower = 0.25, domain_upper = 8.0} {
  ^bb0(%in: f32, %in_0: f32, %out: f32):
    %q = arith.divf %in, %in_0 : f32
    linalg.yield %q : f32
  } -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
