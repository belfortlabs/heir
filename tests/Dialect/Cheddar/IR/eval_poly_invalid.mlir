// RUN: heir-opt --split-input-file --verify-diagnostics %s

// Cyclops would evaluate degree 4 and consume three levels; scale-snu CHEDDAR
// drops the last coefficient and consumes two.
func.func @negligible_last_coefficient(%ctx: !cheddar.context, %evk: !cheddar.evk_map, %ct: tensor<!cheddar.ciphertext>, %out: tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext> {
  // expected-error@+1 {{the last coefficient must have a magnitude of at least 1.000000e-09, or the runtimes disagree on the degree}}
  %0 = cheddar.eval_poly %ctx, %ct, %evk, %out <coefficients = [0.0 : f64, 0.75 : f64, 0.0 : f64, 0.25 : f64, 1.0e-12 : f64], levelConsumption = 2 : i64> : (!cheddar.context, tensor<!cheddar.ciphertext>, !cheddar.evk_map, tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext>
  return %0 : tensor<!cheddar.ciphertext>
}

// -----

func.func @level_consumption_mismatch(%ctx: !cheddar.context, %evk: !cheddar.evk_map, %ct: tensor<!cheddar.ciphertext>, %out: tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext> {
  // expected-error@+1 {{level consumption 2 differs from the 3 levels the runtime consumes for degree 4}}
  %0 = cheddar.eval_poly %ctx, %ct, %evk, %out <coefficients = [0.0 : f64, 0.75 : f64, 0.0 : f64, 0.25 : f64, 0.5 : f64], levelConsumption = 2 : i64> : (!cheddar.context, tensor<!cheddar.ciphertext>, !cheddar.evk_map, tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext>
  return %0 : tensor<!cheddar.ciphertext>
}

// -----

func.func @level_consumption_below_two(%ctx: !cheddar.context, %evk: !cheddar.evk_map, %ct: tensor<!cheddar.ciphertext>, %out: tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext> {
  // expected-error@+1 {{level consumption must be at least two}}
  %0 = cheddar.eval_poly %ctx, %ct, %evk, %out <coefficients = [0.0 : f64, 0.75 : f64], levelConsumption = 1 : i64> : (!cheddar.context, tensor<!cheddar.ciphertext>, !cheddar.evk_map, tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext>
  return %0 : tensor<!cheddar.ciphertext>
}
