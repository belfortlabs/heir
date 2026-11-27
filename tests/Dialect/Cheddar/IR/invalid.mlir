// RUN: heir-opt --split-input-file --verify-diagnostics %s

// expected-error @+1 {{failed to verify that 'logN' is positive}}
#invalid_log_n = #cheddar.parameter_set<logN = 0, logScale = 35, mainPrimes = [1], auxPrimes = [2]>

// -----

// expected-error @+1 {{failed to verify that 'logScale' is positive}}
#invalid_log_scale = #cheddar.parameter_set<logN = 16, logScale = -1, mainPrimes = [1], auxPrimes = [2]>

// -----

// expected-error @+1 {{failed to verify that 'mainPrimes' is non-empty}}
#invalid_main_primes = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [], auxPrimes = [2]>

// -----

// expected-error @+1 {{failed to verify that 'auxPrimes' is non-empty}}
#invalid_aux_primes = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [1], auxPrimes = []>

// -----

// expected-error @+1 {{levelConfig size must be even, got 3}}
#invalid_level_config_odd = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [1, 2], auxPrimes = [3], levelConfig = [1, 0, 2]>

// -----

// expected-error @+1 {{numMain at level 0 (5) must be in range [0, 2]}}
#invalid_level_config_bounds = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [1, 2], auxPrimes = [3], levelConfig = [5, 0]>

// -----

// expected-error @+1 {{failed to verify that 'additionalBase' (if present) has exactly 2 elements}}
#invalid_additional_base = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [1], auxPrimes = [2], additionalBase = [0]>

// -----

// expected-error @+1 {{failed to verify that 'wordBits' (if present) is one of {32, 64}}}
#invalid_word_bits = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [1], auxPrimes = [2], wordBits = 16>

// -----

// expected-error @+1 {{failed to verify that 'numCtsLevels' is required when 'boot' is true}}
#invalid_boot_missing_cts = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [1], auxPrimes = [2], boot = true, numStcLevels = 3>

// -----

// expected-error @+1 {{failed to verify that 'numStcLevels' is required when 'boot' is true}}
#invalid_boot_missing_stc = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [1], auxPrimes = [2], boot = true, numCtsLevels = 4>

// -----

// expected-error @+1 {{defaultEncryptionLevel (2) must be in range [0, 2) given levelConfig with 2 levels}}
#invalid_default_encryption_level = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [1, 2], auxPrimes = [3], levelConfig = [1, 0, 2, 0], defaultEncryptionLevel = 2>

// -----

!ciphertext = !cheddar.ciphertext
!context = !cheddar.context
!evk_map = !cheddar.evk_map
!ui = !cheddar.user_interface

// (0, 0) is the "let the runtime plan the split" encoding. A single zero names
// no grid at all.
func.func @half_planned_grid(%ctx: !context, %ct: tensor<!ciphertext>, %evk: !evk_map, %diagonals: tensor<2x8xf32>) -> tensor<!ciphertext> {
  %d0 = tensor.empty() : tensor<!ciphertext>
  // expected-error@below {{bs and gs must be positive, or both zero to let the runtime plan the split}}
  %0 = cheddar.linear_transform %ctx, %ct, %evk, %diagonals, %d0 {diagonal_indices = array<i32: 0, 1>, level = 1 : i64, bs = 0 : i64, gs = 2 : i64} : (!context, tensor<!ciphertext>, !evk_map, tensor<2x8xf32>, tensor<!ciphertext>) -> tensor<!ciphertext>
  return %0 : tensor<!ciphertext>
}

// -----

!ciphertext = !cheddar.ciphertext
!context = !cheddar.context
!evk_map = !cheddar.evk_map

// min_ks generates only the two progression-stride keys, which needs a known
// baby/giant split.
func.func @planned_grid_with_min_ks(%ctx: !context, %ct: tensor<!ciphertext>, %evk: !evk_map, %diagonals: tensor<2x8xf32>) -> tensor<!ciphertext> {
  %d0 = tensor.empty() : tensor<!ciphertext>
  // expected-error@below {{min_ks needs a known baby/giant split}}
  %0 = cheddar.linear_transform %ctx, %ct, %evk, %diagonals, %d0 {diagonal_indices = array<i32: 0, 1>, level = 1 : i64, bs = 0 : i64, gs = 0 : i64, min_ks = true} : (!context, tensor<!ciphertext>, !evk_map, tensor<2x8xf32>, tensor<!ciphertext>) -> tensor<!ciphertext>
  return %0 : tensor<!ciphertext>
}

// -----

!context = !cheddar.context
!ui = !cheddar.user_interface

func.func @transform_keys_bad_width(%ctx: tensor<!context>, %ui: tensor<!ui>) -> tensor<!ui> {
  // expected-error@below {{width must be a positive power of two}}
  %0 = cheddar.prepare_linear_transform_keys %ctx, %ui {diagonal_indices = array<i32: 0, 3>, width = 6 : i64, level = 1 : i64} : (tensor<!context>, tensor<!ui>) -> tensor<!ui>
  return %0 : tensor<!ui>
}

// -----

!context = !cheddar.context
!ui = !cheddar.user_interface

func.func @transform_keys_duplicate_diagonal(%ctx: tensor<!context>, %ui: tensor<!ui>) -> tensor<!ui> {
  // expected-error@below {{duplicate normalized diagonal index 3}}
  %0 = cheddar.prepare_linear_transform_keys %ctx, %ui {diagonal_indices = array<i32: 3, 11>, width = 8 : i64, level = 1 : i64} : (tensor<!context>, tensor<!ui>) -> tensor<!ui>
  return %0 : tensor<!ui>
}

// -----

func.func @relinearize_from_map_without_level(%ctx: !cheddar.context, %evk: !cheddar.evk_map, %ct: tensor<!cheddar.ciphertext>, %out: tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext> {
  // expected-error@+1 {{takes its multiplication key from an evaluation-key map and needs the level to look it up for}}
  %0 = cheddar.relinearize %ctx, %ct, %evk, %out : (!cheddar.context, tensor<!cheddar.ciphertext>, !cheddar.evk_map, tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext>
  return %0 : tensor<!cheddar.ciphertext>
}

// -----

!context = !cheddar.context
!ui = !cheddar.user_interface

// Only the Cyclops client derives its secrets from a seed.
func.func @secret_seed_without_client_context(%ctx: tensor<!context>, %seed: !cheddar.secret_seed, %ui: tensor<!ui>) -> tensor<!ui> {
  // expected-error@below {{a secret seed requires a Cyclops client context}}
  %0 = cheddar.create_user_interface %ctx, %seed, %ui : (tensor<!context>, !cheddar.secret_seed, tensor<!ui>) -> tensor<!ui>
  return %0 : tensor<!ui>
}
