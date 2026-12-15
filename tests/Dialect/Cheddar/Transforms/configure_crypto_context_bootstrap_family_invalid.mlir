// RUN: heir-opt --split-input-file --verify-diagnostics '--cheddar-configure-crypto-context=entry-function=main use-cyclops-runtime=true' %s

// A bootstrap landing below the profile's output level needs the profile for
// its level from the module's Cyclops bootstrap family.

!boot_context = !cheddar.boot_context
!ciphertext = !cheddar.ciphertext
!evk_map = !cheddar.evk_map
!ui = !cheddar.user_interface

module attributes {
  cheddar.bootstrap_config = #cheddar.bootstrap_config<numCtsLevels = 1, numStcLevels = 0, numEvalModLevels = 0, evalMod = #cheddar.eval_mod<type = "cos_hk_even", degree = 26>>,
  cheddar.parameter_set = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [969146369, 1172439041, 958136321], auxPrimes = [964558849, 974258177], terminalPrimes = [30539777, 32899073], levelConfig = [0, 2, 2, 1, 3, 1], wordBits = 32, defaultEncryptionLevel = 1, defaultNumAux = 1, levelSpecificKs = true, maxKeySwitchAux = 2, maxLogPq = 1730.0 : f64, denseHammingWeight = 1024, sparseHammingWeight = 32>,
  ckks.schemeParam = #ckks.scheme_param<logN = 16, Q = [1125899908022273, 35184372121601, 1152921504606994433], P = [1073741827], logDefaultScale = 35>,
  scheme.actual_slot_count = 32768 : i64,
  scheme.requested_slot_count = 8 : i64
} {
  func.func @main(%ctx: !boot_context, %ui: !ui, %ct: tensor<!ciphertext>, %evk: !evk_map) -> tensor<!ciphertext> {
    %dest = bufferization.alloc_tensor() : tensor<!ciphertext>
    // expected-error@+1 {{lands at level 0, which needs the Cyclops runtime and a Cyclops bootstrap family parameter file}}
    %low = cheddar.boot %ctx, %ct, %evk, %dest {level = 0 : i64} : (!boot_context, tensor<!ciphertext>, !evk_map, tensor<!ciphertext>) -> tensor<!ciphertext>
    return %low : tensor<!ciphertext>
  }
}

// -----

!boot_context = !cheddar.boot_context
!ciphertext = !cheddar.ciphertext
!evk_map = !cheddar.evk_map
!ui = !cheddar.user_interface

module attributes {
  cheddar.bootstrap_config = #cheddar.bootstrap_config<numCtsLevels = 1, numStcLevels = 0, numEvalModLevels = 0, evalMod = #cheddar.eval_mod<type = "cos_hk_even", degree = 26>>,
  cheddar.parameter_family = #cheddar.parameter_family<definition = "{}", profile = "2lvl", outputLevels = [0]>,
  cheddar.parameter_set = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [969146369, 1172439041, 958136321], auxPrimes = [964558849, 974258177], terminalPrimes = [30539777, 32899073], levelConfig = [0, 2, 2, 1, 3, 1], wordBits = 32, defaultEncryptionLevel = 1, defaultNumAux = 1, levelSpecificKs = true, maxKeySwitchAux = 2, maxLogPq = 1730.0 : f64, denseHammingWeight = 1024, sparseHammingWeight = 32>,
  ckks.schemeParam = #ckks.scheme_param<logN = 16, Q = [1125899908022273, 35184372121601, 1152921504606994433], P = [1073741827], logDefaultScale = 35>,
  scheme.actual_slot_count = 32768 : i64,
  scheme.requested_slot_count = 8 : i64
} {
  func.func @main(%ctx: !boot_context, %ui: !ui, %ct: tensor<!ciphertext>, %evk: !evk_map) -> tensor<!ciphertext> {
    %dest = bufferization.alloc_tensor() : tensor<!ciphertext>
    // expected-error@+1 {{lands at level 1, for which the bootstrap family has no profile}}
    %low = cheddar.boot %ctx, %ct, %evk, %dest {level = 1 : i64} : (!boot_context, tensor<!ciphertext>, !evk_map, tensor<!ciphertext>) -> tensor<!ciphertext>
    return %low : tensor<!ciphertext>
  }
}
