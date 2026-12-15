// RUN: heir-opt --import-user-annotations %s | FileCheck %s

// Later passes copy the domain of a generic to the operations in its body.
// The tanh of a GELU reads a polynomial of the input, so the range of the
// input is not its domain, and the generic gets no domain.

// CHECK: func.func @gelu_tanh
// CHECK: linalg.generic
// CHECK-NOT: domain_lower
// CHECK: return
func.func @gelu_tanh(%x: tensor<4xf32> {mlir.user = {domain_lower = -4.0 : f64, domain_upper = 4.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %half = arith.constant 0.5 : f32
  %one = arith.constant 1.0 : f32
  %scale = arith.constant 0.797884583 : f32
  %coeff = arith.constant 4.471500e-02 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %gelu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %square = arith.mulf %in, %in : f32
    %cube = arith.mulf %square, %in : f32
    %term = arith.mulf %cube, %coeff : f32
    %sum = arith.addf %in, %term : f32
    %arg = arith.mulf %sum, %scale : f32
    %tanh = math.tanh %arg : f32
    %shifted = arith.addf %tanh, %one : f32
    %halved = arith.mulf %in, %half : f32
    %result = arith.mulf %halved, %shifted : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %gelu : tensor<4xf32>
}

// Arithmetic on the result of a ReLU reads no domain, so the generic keeps
// the domain of its input.

// CHECK: func.func @relu_then_add
// CHECK: linalg.generic
// CHECK-SAME: domain_lower = -3.000000e+00 : f64
// CHECK-SAME: domain_upper = 3.000000e+00 : f64
func.func @relu_then_add(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 3.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %relu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %above = arith.cmpf ugt, %in, %zero : f32
    %max = arith.select %above, %in, %zero : f32
    %shifted = arith.addf %max, %one : f32
    linalg.yield %shifted : f32
  } -> tensor<4xf32>
  return %relu : tensor<4xf32>
}

// The maximum of an annotated input and an input with no range has no known
// domain.

// CHECK: func.func @unannotated_operand
// CHECK: linalg.generic
// CHECK-NOT: domain_lower
// CHECK: return
func.func @unannotated_operand(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 3.0 : f64, secret.secret}}, %y: tensor<4xf32>) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %max = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x, %y : tensor<4xf32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %above = arith.cmpf ogt, %a, %b : f32
    %larger = arith.select %above, %a, %b : f32
    linalg.yield %larger : f32
  } -> tensor<4xf32>
  return %max : tensor<4xf32>
}
