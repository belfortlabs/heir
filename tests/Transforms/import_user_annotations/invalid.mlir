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
