// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// The annotation of a result is the domain of the operations that read it,
// here a max pool and a ReLU that read a convolution. The convolution has no
// annotated operand and gets no domain.

// CHECK: func.func @conv_users
// CHECK-SAME: {secret.secret}
// CHECK: linalg.conv_2d_nchw_fchw {dilations
// CHECK: linalg.pooling_nchw_max
// CHECK-SAME: domain_lower = -2.387600e+00 : f64
// CHECK-SAME: domain_upper = 2.332500e+00 : f64
// CHECK: linalg.generic
// CHECK: arith.select
// CHECK-SAME: domain_lower = -2.387600e+00 : f64
// CHECK-SAME: domain_upper = 2.332500e+00 : f64
// CHECK-NOT: mlir.user
func.func @conv_users(%x: tensor<1x1x4x4xf32> {mlir.user = {secret.secret}}) -> (tensor<1x1x2x2xf32>, tensor<1x1x4x4xf32>) {
  %zero = arith.constant 0.0 : f32
  %weights = arith.constant dense<0.5> : tensor<1x1x1x1xf32>
  %empty = tensor.empty() : tensor<1x1x4x4xf32>
  %conv = linalg.conv_2d_nchw_fchw {mlir.user = [{domain_lower = -2.3876 : f64, domain_upper = 2.3325 : f64}], dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%x, %weights : tensor<1x1x4x4xf32>, tensor<1x1x1x1xf32>) outs(%empty : tensor<1x1x4x4xf32>) -> tensor<1x1x4x4xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %pooled_init = tensor.empty() : tensor<1x1x2x2xf32>
  %pooled = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%conv, %window : tensor<1x1x4x4xf32>, tensor<2x2xf32>) outs(%pooled_init : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%conv : tensor<1x1x4x4xf32>) outs(%empty : tensor<1x1x4x4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<1x1x4x4xf32>
  return %pooled, %relu : tensor<1x1x2x2xf32>, tensor<1x1x4x4xf32>
}

// An operation with two annotated operands gets the range that contains
// both.

// CHECK: func.func @two_operands
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -3.000000e+00 : f64
// CHECK-SAME: domain_upper = 4.000000e+00 : f64
// CHECK-NOT: mlir.user
func.func @two_operands(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 1.0 : f64, secret.secret}}, %y: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 4.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %max = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x, %y : tensor<4xf32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %above = arith.cmpf ogt, %a, %b : f32
    %larger = arith.select %above, %a, %b : f32
    linalg.yield %larger : f32
  } -> tensor<4xf32>
  return %max : tensor<4xf32>
}

// A domain that is already on the operation, as earlier exports have it,
// stays.

// CHECK: func.func @plain_attributes
// CHECK-SAME: {secret.secret}
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -1.500000e+00 : f64
// CHECK-SAME: domain_upper = 1.500000e+00 : f64
// CHECK-NOT: mlir.user
func.func @plain_attributes(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 3.0 : f64}, secret.secret}) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %relu = linalg.generic {domain_lower = -1.5 : f64, domain_upper = 1.5 : f64, indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}

// The domain on an operation is the range of the tensor it reads. Here that
// gives the range of the square, and of its minimum over the dimension.

// CHECK: func.func @plain_attributes_seed
// CHECK: math.fpowi
// CHECK: arith.minimumf
// CHECK-SAME: domain_lower = 0.000000e+00 : f64
// CHECK-SAME: domain_upper = 4.000000e+00 : f64
func.func @plain_attributes_seed(%x: tensor<4xf32> {secret.secret}, %y: tensor<4xf32>) -> tensor<f32> {
  %two = arith.constant 2 : i64
  %highest = arith.constant 0x7F800000 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %diff = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x, %y : tensor<4xf32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %result = arith.subf %a, %b : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  %square = linalg.generic {domain_lower = -1.0 : f64, domain_upper = 2.0 : f64, indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%diff : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.fpowi %in, %two : f32, i64
    linalg.yield %result : f32
  } -> tensor<4xf32>
  %scalar = tensor.empty() : tensor<f32>
  %init = linalg.fill ins(%highest : f32) outs(%scalar : tensor<f32>) -> tensor<f32>
  %min = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%square : tensor<4xf32>) outs(%init : tensor<f32>) {
  ^bb0(%in: f32, %acc: f32):
    %result = arith.minimumf %in, %acc : f32
    linalg.yield %result : f32
  } -> tensor<f32>
  return %min : tensor<f32>
}

// A domain is restricted to the bounds that hold on every input. The
// exponential reads -0.5 times a sum of squares, which is never positive, so
// the upper bound of its calibrated domain drops to zero.

// CHECK: func.func @exact_bound
// CHECK: linalg.generic
// CHECK: linalg.generic
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -8.650000e+02 : f64
// CHECK-SAME: domain_upper = 0.000000e+00 : f64
// CHECK: math.exp
func.func @exact_bound(%x: tensor<2x4xf32> {secret.secret}) -> tensor<2xf32> {
  %zero = arith.constant 0.0 : f32
  %scale = arith.constant -0.5 : f32
  %empty = tensor.empty() : tensor<2xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2xf32>) -> tensor<2xf32>
  %squares = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<2x4xf32>) outs(%init : tensor<2xf32>) {
  ^bb0(%in: f32, %acc: f32):
    %square = arith.mulf %in, %in : f32
    %result = arith.addf %square, %acc : f32
    linalg.yield %result : f32
  } -> tensor<2xf32>
  %scaled = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%squares : tensor<2xf32>) outs(%empty : tensor<2xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = arith.mulf %in, %scale : f32
    linalg.yield %result : f32
  } -> tensor<2xf32>
  %exp = linalg.generic {domain_lower = -865.0 : f64, domain_upper = 286.0 : f64, indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%scaled : tensor<2xf32>) outs(%empty : tensor<2xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.exp %in : f32
    linalg.yield %result : f32
  } -> tensor<2xf32>
  return %exp : tensor<2xf32>
}

// A range that follows from a calibrated range, or through a function that
// is approximated, does not restrict a domain: neither holds for every
// evaluation. The ReLU is in [0, 2] here, and the exponential keeps its
// domain.

// CHECK: func.func @no_exact_bound
// CHECK: linalg.generic
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -1.000000e+00 : f64
// CHECK-SAME: domain_upper = 3.000000e+00 : f64
// CHECK: math.exp
func.func @no_exact_bound(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 2.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    linalg.yield %max : f32
  } -> tensor<4xf32>
  %exp = linalg.generic {domain_lower = -1.0 : f64, domain_upper = 3.0 : f64, indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%relu : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.exp %in : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %exp : tensor<4xf32>
}
