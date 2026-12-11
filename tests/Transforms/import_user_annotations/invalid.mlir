// RUN: heir-opt --import-user-annotations --split-input-file --verify-diagnostics %s

// expected-error@+1 {{expected the mlir.user attribute of argument 0 to be a dictionary}}
func.func @argument(%x: tensor<4xf32> {mlir.user = [{secret.secret}]}) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}

// -----

func.func @result(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{expected the mlir.user attribute to be an array with a dictionary per result}}
  %y = arith.addf %x, %x {mlir.user = {domain_lower = 0.0 : f64}} : tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// A value that was the same on every calibration input has a range of zero
// width. The range of another operand does not stand in for it.

func.func @single_point(%x: tensor<4xf32> {mlir.user = {domain_lower = 0.0 : f64, domain_upper = 1.0 : f64, secret.secret}}, %y: tensor<4xf32> {mlir.user = {domain_lower = 1.0 : f64, domain_upper = 1.0 : f64, secret.secret}}) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %quotient = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x, %y : tensor<4xf32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    // expected-error@+1 {{would be approximated on the single point 1}}
    %result = arith.divf %a, %b : f32
    linalg.yield %result : f32
  } -> tensor<4xf32>
  return %quotient : tensor<4xf32>
}
