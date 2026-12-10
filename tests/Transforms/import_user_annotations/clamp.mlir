// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// ReLU6 as torch-mlir exports it: a maximum with zero, then a minimum with
// six. Only the input of the maximum is annotated. The minimum reads the
// range of that input clamped below at zero.

// CHECK: func.func @relu6
// CHECK: linalg.generic
// CHECK: arith.select
// CHECK-SAME: domain_lower = -2.387600e+00 : f64
// CHECK-SAME: domain_upper = 7.500000e+00 : f64
// CHECK: linalg.generic
// CHECK: arith.select
// CHECK-SAME: domain_lower = 0.000000e+00 : f64
// CHECK-SAME: domain_upper = 7.500000e+00 : f64
// CHECK-NOT: mlir.user
func.func @relu6(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.3876 : f64, domain_upper = 7.5 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %six = arith.constant dense<6.0> : tensor<f32>
  %empty = tensor.empty() : tensor<4xf32>
  %lower = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x, %zero : tensor<4xf32>, tensor<f32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %bound: f32, %out: f32):
    %above = arith.cmpf ogt, %in, %bound : f32
    %max = arith.select %above, %in, %bound : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  %upper = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%six, %lower : tensor<f32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%bound: f32, %in: f32, %out: f32):
    %below = arith.cmpf olt, %bound, %in : f32
    %min = arith.select %below, %bound, %in : f32
    linalg.yield %min : f32
  } -> tensor<4xf32>
  return %upper : tensor<4xf32>
}

// The square of a value in [-2, 2] is in [0, 4], which is the domain of the
// ReLU that reads it.

// CHECK: func.func @square
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -2.000000e+00 : f64
// CHECK: linalg.generic
// CHECK: arith.select
// CHECK-SAME: domain_lower = 0.000000e+00 : f64
// CHECK-SAME: domain_upper = 4.000000e+00 : f64
// CHECK: return
func.func @square(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 2.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %square = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %mul = arith.mulf %in, %in : f32
    linalg.yield %mul : f32
  } -> tensor<4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%square : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}
