// RUN: heir-opt --import-user-annotations %s | FileCheck %s
// RUN: heir-opt --import-user-annotations --activation-canonicalizations %s | FileCheck %s --check-prefix=SIGMOID

// The operations of a body get the range of their own operand. The error
// function of a GELU reads x / 2 here, and the exponential after it reads the
// range of the GELU.

// CHECK: func.func @gelu
// CHECK: arith.divf
// CHECK-NOT: domain_lower
// CHECK: math.erf
// CHECK-SAME: domain_lower = -1.000000e+00 : f64
// CHECK-SAME: domain_upper = 2.000000e+00 : f64
// CHECK: math.exp
// CHECK-SAME: domain_lower = -1.99{{[0-9]*}} : f64
// CHECK-SAME: domain_upper = 3.99{{[0-9]*}} : f64
func.func @gelu(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 4.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %half = arith.constant 0.5 : f32
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %gelu = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %scaled = arith.divf %in, %two : f32
    %erf = math.erf %scaled : f32
    %sum = arith.addf %erf, %one : f32
    %halved = arith.mulf %sum, %half : f32
    %result = arith.mulf %in, %halved : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  %exp = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%gelu : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.exp %in : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %exp : tensor<4xf32>
}

// The domain of a comparison is the range of lhs - rhs.

// CHECK: func.func @compare
// CHECK: arith.cmpf
// CHECK-SAME: domain_lower = -2.500000e+00 : f64
// CHECK-SAME: domain_upper = 3.500000e+00 : f64
func.func @compare(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 4.0 : f64, secret.secret}}) -> tensor<4xi1> {
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4xi1>
  %above = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xi1>) {
  ^bb0(%in: f32, %out: i1):
    %result = arith.cmpf ogt, %in, %half : f32
    linalg.yield %result : i1
  } -> tensor<4xi1>
  return %above : tensor<4xi1>
}

// torch-mlir pads the input of a max pool with the lowest float and starts
// the maximum from it. Neither is part of the range: the pool and the
// operation that reads its result have the range of the input.

// CHECK: func.func @padded_max_pool
// CHECK: linalg.pooling_nchw_max
// CHECK-SAME: domain_lower = -1.000000e+00 : f64
// CHECK-SAME: domain_upper = 5.000000e+00 : f64
// CHECK: math.tanh
// CHECK-SAME: domain_lower = -1.000000e+00 : f64
// CHECK-SAME: domain_upper = 5.000000e+00 : f64
func.func @padded_max_pool(%x: tensor<1x1x4x4xf32> {mlir.user = {domain_lower = -1.0 : f64, domain_upper = 5.0 : f64, secret.secret}}) -> tensor<1x1x3x3xf32> {
  %lowest = arith.constant -3.40282347E+38 : f32
  %padded = tensor.pad %x low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %lowest : f32
  } : tensor<1x1x4x4xf32> to tensor<1x1x6x6xf32>
  %window = tensor.empty() : tensor<2x2xf32>
  %empty = tensor.empty() : tensor<1x1x3x3xf32>
  %init = linalg.fill ins(%lowest : f32) outs(%empty : tensor<1x1x3x3xf32>) -> tensor<1x1x3x3xf32>
  %pooled = linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%padded, %window : tensor<1x1x6x6xf32>, tensor<2x2xf32>) outs(%init : tensor<1x1x3x3xf32>) -> tensor<1x1x3x3xf32>
  %tanh = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%pooled : tensor<1x1x3x3xf32>) outs(%empty : tensor<1x1x3x3xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.tanh %in : f32
    linalg.yield %result : f32
  } -> tensor<1x1x3x3xf32>
  return %tanh : tensor<1x1x3x3xf32>
}

// A sum over four elements has four times the range, and the mean the range
// of the elements again.

// CHECK: func.func @mean
// CHECK: math.exp
// CHECK-SAME: domain_lower = -1.000000e+00 : f64
// CHECK-SAME: domain_upper = 3.000000e+00 : f64
func.func @mean(%x: tensor<2x4xf32> {mlir.user = {domain_lower = -1.0 : f64, domain_upper = 3.0 : f64, secret.secret}}) -> tensor<2xf32> {
  %zero = arith.constant 0.0 : f32
  %four = arith.constant 4.0 : f32
  %empty = tensor.empty() : tensor<2xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2xf32>) -> tensor<2xf32>
  %sum = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<2x4xf32>) outs(%init : tensor<2xf32>) {
  ^bb0(%in: f32, %acc: f32):
    %result = arith.addf %in, %acc : f32
    linalg.yield %result : f32
  } -> tensor<2xf32>
  %mean = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%sum : tensor<2xf32>) outs(%empty : tensor<2xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = arith.divf %in, %four : f32
    linalg.yield %result : f32
  } -> tensor<2xf32>
  %exp = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%mean : tensor<2xf32>) outs(%empty : tensor<2xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.exp %in : f32
    linalg.yield %result : f32
  } -> tensor<2xf32>
  return %exp : tensor<2xf32>
}

// No range follows through a product with a weight matrix: the bound that
// holds for every input is far wider than the values a model produces. The
// operation that reads the product needs an annotation.

// CHECK: func.func @matmul
// CHECK: linalg.matmul
// CHECK: linalg.generic
// CHECK-NOT: domain_lower
// CHECK: return
func.func @matmul(%x: tensor<1x2xf32> {mlir.user = {domain_lower = -1.0 : f64, domain_upper = 1.0 : f64, secret.secret}}) -> tensor<1x2xf32> {
  %zero = arith.constant 0.0 : f32
  %weights = arith.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>
  %empty = tensor.empty() : tensor<1x2xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x2xf32>) -> tensor<1x2xf32>
  %product = linalg.matmul ins(%x, %weights : tensor<1x2xf32>, tensor<2x2xf32>) outs(%init : tensor<1x2xf32>) -> tensor<1x2xf32>
  %tanh = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%product : tensor<1x2xf32>) outs(%empty : tensor<1x2xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.tanh %in : f32
    linalg.yield %result : f32
  } -> tensor<1x2xf32>
  return %tanh : tensor<1x2xf32>
}

// An annotation takes precedence over the range that follows from the
// operands.

// CHECK: func.func @annotation_wins
// CHECK: math.exp
// CHECK-SAME: domain_lower = -5.000000e-01 : f64
// CHECK-SAME: domain_upper = 5.000000e-01 : f64
func.func @annotation_wins(%x: tensor<4xf32> {mlir.user = {domain_lower = -3.0 : f64, domain_upper = 3.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %tanh = linalg.generic {mlir.user = [{domain_lower = -0.5 : f64, domain_upper = 0.5 : f64}], indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.tanh %in : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  %exp = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%tanh : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.exp %in : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %exp : tensor<4xf32>
}

// torch-mlir writes a sigmoid as 1 / (1 + exp(-x)). The sigmoid that
// activation-canonicalizations makes of it has the range of x.

// SIGMOID: func.func @sigmoid
// SIGMOID: math_ext.sigmoid
// SIGMOID-SAME: domain_lower = -2.000000e+00 : f64
// SIGMOID-SAME: domain_upper = 4.000000e+00 : f64
func.func @sigmoid(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 4.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %one = arith.constant 1.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %sigmoid = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %neg = arith.negf %in : f32
    %exp = math.exp %neg : f32
    %sum = arith.addf %exp, %one : f32
    %result = arith.divf %one, %sum : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %sigmoid : tensor<4xf32>
}

// A maximum of two values that both vary is approximated as a ReLU of their
// difference, so its domain is the range of lhs - rhs.

// CHECK: func.func @maximum_of_two
// CHECK: arith.maximumf
// CHECK-SAME: domain_lower = -5.000000e+00 : f64
// CHECK-SAME: domain_upper = 5.000000e+00 : f64
func.func @maximum_of_two(%x: tensor<4xf32> {mlir.user = {domain_lower = -2.0 : f64, domain_upper = 4.0 : f64, secret.secret}}, %y: tensor<4xf32> {mlir.user = {domain_lower = -1.0 : f64, domain_upper = 3.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %max = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x, %y : tensor<4xf32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %result = arith.maximumf %a, %b : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %max : tensor<4xf32>
}

// A value computed from constants only is a constant, whatever range it is
// annotated with: the operation that reads it is folded, not approximated.

// CHECK: func.func @annotated_constant
// CHECK-NOT: domain_lower
// CHECK: return
func.func @annotated_constant(%x: tensor<4xf32> {mlir.user = {secret.secret}}) -> tensor<4xf32> {
  %variance = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %epsilon = arith.constant 1.0e-05 : f64
  %empty = tensor.empty() : tensor<4xf32>
  %shifted = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%variance : tensor<4xf32>) outs(%empty : tensor<4xf32>) attrs = {mlir.user = [{domain_lower = 0.0 : f64, domain_upper = 0.0 : f64}]} {
  ^bb0(%in: f32, %out: f32):
    %narrow = arith.truncf %epsilon : f64 to f32
    %sum = arith.addf %in, %narrow : f32
    linalg.yield %sum : f32
  } -> tensor<4xf32>
  %root = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%shifted : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %sqrt = math.sqrt %in : f32
    linalg.yield %sqrt : f32
  } -> tensor<4xf32>
  %scaled = arith.mulf %x, %root : tensor<4xf32>
  return %scaled : tensor<4xf32>
}

// A calibrated range with a margin can reach past a bound that holds on
// every input. Here the annotated value is a negated square, which is never
// above zero.

// CHECK: func.func @bounded_annotation
// CHECK: math.exp
// CHECK-SAME: domain_lower = -5.000000e+01 : f64
// CHECK-SAME: domain_upper = 0.000000e+00 : f64
func.func @bounded_annotation(%x: tensor<4xf32> {mlir.user = {secret.secret}}) -> tensor<4xf32> {
  %half = arith.constant -0.5 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %negated = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) attrs = {mlir.user = [{domain_lower = -50.0 : f64, domain_upper = 20.0 : f64}]} {
  ^bb0(%in: f32, %out: f32):
    %square = arith.mulf %in, %in : f32
    %scaled = arith.mulf %square, %half : f32
    linalg.yield %scaled : f32
  } -> tensor<4xf32>
  %exp = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%negated : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %result = math.exp %in : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %exp : tensor<4xf32>
}
