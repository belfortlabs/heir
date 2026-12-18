// RUN: heir-opt --mlir-print-local-scope --split-input-file --verify-diagnostics --secret-to-ckks --ckks-output-level-reduce %s | FileCheck %s

// A result at level 7 whose cleartext stays in [-1, 1] (log2 range 0) needs
// 0 + 45 + 2 = 47 bits, which the 55-bit q0 holds, so it leaves at level 0 in
// the same ring. The decrypt helper takes the level-0 ciphertext, and its
// secret key loses the dropped limbs.

module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193, 35184373006337, 35184373989377, 35184376545281, 35184377331713, 35184378511361, 35184378707969], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK: func.func public @logits(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**32768{{.*}}current = 0>>
  // CHECK: %[[EXTRACTED:.*]] = tensor.extract
  // CHECK: %[[REDUCED:.*]] = ckks.level_reduce %[[EXTRACTED]] {levelToDrop = 7 : i64}
  // CHECK: %[[RESULT:.*]] = tensor.from_elements %[[REDUCED]]
  // CHECK: return %[[RESULT]]
  func.func public @logits(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>}) -> (!secret.secret<tensor<1x1024xf32>> {ckks.log_range = 0.0 : f64, mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>}) attributes {heir.interface = {func_name = "logits", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  // CHECK: func.func @logits__decrypt__result0
  // CHECK-SAME: %{{.*}}: tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**32768{{.*}}current = 0>>
  // CHECK: lwe.rlwe_decrypt
  // CHECK-SAME: !lwe.lwe_secret_key<key = <>, ring = <coefficientType = !rns.rns<!mod_arith.int<36028797019488257 : i64>>, polynomialModulus = <1 + x**32768>>>
  // CHECK: lwe.rlwe_decode
  func.func @logits__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "logits", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}

// -----

// Four results at level 3, with q0 of 55 bits and q1 to q3 of 45 bits:
// - log2 range 0 needs 47 bits: level 0.
// - log2 range 9.6 (a bound of 768) needs 45 + 10 + 2 = 57 bits, more than
//   q0 but within q0 * q1 (100 bits): level 1.
// - log2 range 70 needs 117 bits, more than q0 * q1: level 2 (145 bits).
// - no recorded range: the result keeps level 3.

module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193, 35184373006337, 35184373989377], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK: func.func public @headroom(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 0>>{{.*}}tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 1>>{{.*}}tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 2>>{{.*}}tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 3>>
  // CHECK: ckks.level_reduce {{.*}} -> !lwe.lwe_ciphertext<{{.*}}current = 0>>
  // CHECK: ckks.level_reduce {{.*}} -> !lwe.lwe_ciphertext<{{.*}}current = 1>>
  // CHECK: ckks.level_reduce {{.*}} -> !lwe.lwe_ciphertext<{{.*}}current = 2>>
  // CHECK-NOT: ckks.level_reduce
  // CHECK: return
  func.func public @headroom(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 45>}) -> (!secret.secret<tensor<1x1024xf32>> {ckks.log_range = 0.0 : f64, mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 45>}, !secret.secret<tensor<1x1024xf32>> {ckks.log_range = 9.585 : f64, mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 45>}, !secret.secret<tensor<1x1024xf32>> {ckks.log_range = 70.0 : f64, mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 45>}, !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 45>}) attributes {heir.interface = {func_name = "headroom", roles = ["entry", "server.evaluate"]}} {
    return %arg0, %arg0, %arg0, %arg0 : !secret.secret<tensor<1x1024xf32>>, !secret.secret<tensor<1x1024xf32>>, !secret.secret<tensor<1x1024xf32>>, !secret.secret<tensor<1x1024xf32>>
  }
  // CHECK: func.func @headroom__decrypt__result0
  // CHECK-SAME: current = 0
  func.func @headroom__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "headroom", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
  // CHECK: func.func @headroom__decrypt__result1
  // CHECK-SAME: current = 1
  func.func @headroom__decrypt__result1(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "headroom", index = 1 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
  // CHECK: func.func @headroom__decrypt__result2
  // CHECK-SAME: current = 2
  func.func @headroom__decrypt__result2(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "headroom", index = 2 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
  // CHECK: func.func @headroom__decrypt__result3
  // CHECK-SAME: current = 3
  func.func @headroom__decrypt__result3(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "headroom", index = 3 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}

// -----

// A result spread over two ciphertexts: each is reduced on its own.

module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK: func.func public @pair(
  // CHECK-SAME: -> (tensor<2x!lwe.lwe_ciphertext<{{.*}}current = 0>>
  // CHECK: %[[E0:.*]] = tensor.extract %{{.*}}[%{{.*}}]
  // CHECK: %[[R0:.*]] = ckks.level_reduce %[[E0]]
  // CHECK: %[[E1:.*]] = tensor.extract %{{.*}}[%{{.*}}]
  // CHECK: %[[R1:.*]] = ckks.level_reduce %[[E1]]
  // CHECK: %[[T:.*]] = tensor.from_elements %[[R0]], %[[R1]]
  // CHECK: return %[[T]]
  func.func public @pair(%arg0: !secret.secret<tensor<2x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> (!secret.secret<tensor<2x1024xf32>> {ckks.log_range = 0.0 : f64, mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) attributes {heir.interface = {func_name = "pair", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<2x1024xf32>>
  }
  func.func @pair__decrypt__result0(%arg0: !secret.secret<tensor<2x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<2x1024xf32> attributes {heir.interface = {func_name = "pair", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<2x1024xf32>> -> tensor<2x1024xf32>
    return %0 : tensor<2x1024xf32>
  }
}

// -----

// A result already at level 0, and a result without a decrypt helper, stay
// unchanged.

module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK: func.func public @bottom(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 0>>{{.*}}tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 1>>
  // CHECK-NOT: ckks.level_reduce
  // CHECK: return
  func.func public @bottom(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0, scale = 45>}, %arg1: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> (!secret.secret<tensor<1x1024xf32>> {ckks.log_range = 0.0 : f64, mgmt.mgmt = #mgmt.mgmt<level = 0, scale = 45>}, !secret.secret<tensor<1x1024xf32>> {ckks.log_range = 0.0 : f64, mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) attributes {heir.interface = {func_name = "bottom", roles = ["entry", "server.evaluate"]}} {
    return %arg0, %arg1 : !secret.secret<tensor<1x1024xf32>>, !secret.secret<tensor<1x1024xf32>>
  }
  func.func @bottom__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 0, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "bottom", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}

// -----

// An entry with two exits returns the reduced result from both.

module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK: func.func public @branches(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 0>>
  // CHECK: cf.cond_br
  // CHECK: ckks.level_reduce
  // CHECK: return
  // CHECK: ckks.level_reduce
  // CHECK: return
  func.func public @branches(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}, %cond: i1) -> (!secret.secret<tensor<1x1024xf32>> {ckks.log_range = 0.0 : f64, mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) attributes {heir.interface = {func_name = "branches", roles = ["entry", "server.evaluate"]}} {
    cf.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  ^bb2:
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  func.func @branches__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "branches", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}

// -----

// A chain imported from a Cyclops parameter file, 32-bit primes, scale 2^35.
// ckks.scheme_param holds the model chain generate-param-ckks derives from
// it, rounded to whole bits per level: q0 is 50 bits and q1 to q3 are 35
// bits. The real level moduli, from cheddar.parameter_set, are smaller:
// level 0 (two terminal primes) is 49.84 bits and level 1 is 84.84 bits. The
// canonical scale is 2^35 at level 0, 2^35.004 at level 1 and 2^34.986 at
// level 2. Four results at level 3:
// - log2 range 0 needs 37 bits: level 0.
// - log2 range 12.5 needs 13 + 35 + 2 = 50 bits. The model q0 holds them,
//   the real level 0 does not: level 1.
// - log2 range 47.5 needs 48 + 35.004 + 2 = 85.004 bits at level 1. The model
//   level 1 (85.0001 bits) holds the 85 bits of the scale 2^35, the real
//   level 1 does not: level 2 (119.81 bits).
// - no recorded range: the result keeps level 3.

module attributes {cheddar.parameter_set = #cheddar.parameter_set<logN = 15, logScale = 35, mainPrimes = [969146369, 1172439041, 958136321, 1070727169], auxPrimes = [2147352577], terminalPrimes = [30539777, 32899073, 29884417, 31326209, 36175873], levelConfig = [0, 2, 2, 1, 4, 0, 1, 5], wordBits = 32>, ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [1125899908022273, 34362163201, 34362228737, 34362359809], P = [2148728833], logDefaultScale = 35>, scheme.ckks} {
  // CHECK: func.func public @file_chain(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 0>>{{.*}}tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 1>>{{.*}}tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 2>>{{.*}}tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 3>>
  // CHECK: ckks.level_reduce {{.*}} -> !lwe.lwe_ciphertext<{{.*}}current = 0>>
  // CHECK: ckks.level_reduce {{.*}} -> !lwe.lwe_ciphertext<{{.*}}current = 1>>
  // CHECK: ckks.level_reduce {{.*}} -> !lwe.lwe_ciphertext<{{.*}}current = 2>>
  // CHECK-NOT: ckks.level_reduce
  // CHECK: return
  func.func public @file_chain(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 35>}) -> (!secret.secret<tensor<1x1024xf32>> {ckks.log_range = 0.0 : f64, mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 35>}, !secret.secret<tensor<1x1024xf32>> {ckks.log_range = 12.5 : f64, mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 35>}, !secret.secret<tensor<1x1024xf32>> {ckks.log_range = 47.5 : f64, mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 35>}, !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 35>}) attributes {heir.interface = {func_name = "file_chain", roles = ["entry", "server.evaluate"]}} {
    return %arg0, %arg0, %arg0, %arg0 : !secret.secret<tensor<1x1024xf32>>, !secret.secret<tensor<1x1024xf32>>, !secret.secret<tensor<1x1024xf32>>, !secret.secret<tensor<1x1024xf32>>
  }
  func.func @file_chain__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 35>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "file_chain", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
  func.func @file_chain__decrypt__result1(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 35>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "file_chain", index = 1 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
  func.func @file_chain__decrypt__result2(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 35>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "file_chain", index = 2 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
  func.func @file_chain__decrypt__result3(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 3, scale = 35>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "file_chain", index = 3 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}

// -----

// A decrypt helper whose entry does not exist: the pass skips that entry
// with a warning and still reduces the result of the other entry.

// expected-warning@below {{output-level-reduce skips entry 'ghost': no entry interface for @ghost}}
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK: func.func public @present(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}current = 0>>
  // CHECK: ckks.level_reduce
  // CHECK: return
  func.func public @present(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> (!secret.secret<tensor<1x1024xf32>> {ckks.log_range = 0.0 : f64, mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) attributes {heir.interface = {func_name = "present", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  func.func @present__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "present", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
  func.func @ghost__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "ghost", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}
