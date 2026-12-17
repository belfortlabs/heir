// RUN: heir-opt --mlir-print-local-scope --ckks-output-ring-switch %s | FileCheck %s
// REQUIRES: cyclops-planner

// @main is an entry that returns the result of another entry, @logits. The
// result of @logits leaves through both entries, so it stays in the scheme's
// ring; @main switches its own result after the call.

!ct = tensor<1x!lwe.lwe_ciphertext<plaintext_space = <ring = <coefficientType = f64, polynomialModulus = <1 + x**32768>>, encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>>, ciphertext_space = <ring = <coefficientType = !rns.rns<!mod_arith.int<36028797019488257 : i64>, !mod_arith.int<35184372744193 : i64>, !mod_arith.int<35184373006337 : i64>, !mod_arith.int<35184373989377 : i64>, !mod_arith.int<35184376545281 : i64>, !mod_arith.int<35184377331713 : i64>, !mod_arith.int<35184378511361 : i64>, !mod_arith.int<35184378707969 : i64>>, polynomialModulus = <1 + x**32768>>, encryption_type = mix>, key = <>, modulus_chain = <elements = <36028797019488257 : i64, 35184372744193 : i64, 35184373006337 : i64, 35184373989377 : i64, 35184376545281 : i64, 35184377331713 : i64, 35184378511361 : i64, 35184378707969 : i64>, current = 7>>>

module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193, 35184373006337, 35184373989377, 35184376545281, 35184377331713, 35184378511361, 35184378707969], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks, scheme.requested_slot_count = 1024 : i64} {
  // CHECK: module attributes {{.*}}scheme.output_rings = {main = array<i64: 13>}
  // CHECK: func.func public @logits(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**32768{{.*}}current = 7>>
  // CHECK-NOT: ckks.ring_switch
  // CHECK: return
  func.func public @logits(%arg0: !ct {tensor_ext.original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">>}) -> (!ct {ckks.log_range = 0.000000e+00 : f64, tensor_ext.original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">>}) attributes {heir.interface = {func_name = "logits", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !ct
  }
  // CHECK: func.func @logits__decrypt__result0
  // CHECK-SAME: 1 + x**32768
  func.func @logits__decrypt__result0(%arg0: !ct, %sk: !lwe.lwe_secret_key<key = <>, ring = <coefficientType = !rns.rns<!mod_arith.int<36028797019488257 : i64>, !mod_arith.int<35184372744193 : i64>, !mod_arith.int<35184373006337 : i64>, !mod_arith.int<35184373989377 : i64>, !mod_arith.int<35184376545281 : i64>, !mod_arith.int<35184377331713 : i64>, !mod_arith.int<35184378511361 : i64>, !mod_arith.int<35184378707969 : i64>>, polynomialModulus = <1 + x**32768>>>) -> tensor<1x10xf32> attributes {heir.interface = {func_name = "logits", index = 0 : i64, roles = ["client.decrypt"]}} {
    %c1024 = arith.constant 1024 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<1x10xf32>
    %c0_0 = arith.constant 0 : index
    %extracted = tensor.extract %arg0[%c0_0] : !ct
    %pt = lwe.rlwe_decrypt %extracted, %sk : (!lwe.lwe_ciphertext<plaintext_space = <ring = <coefficientType = f64, polynomialModulus = <1 + x**32768>>, encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>>, ciphertext_space = <ring = <coefficientType = !rns.rns<!mod_arith.int<36028797019488257 : i64>, !mod_arith.int<35184372744193 : i64>, !mod_arith.int<35184373006337 : i64>, !mod_arith.int<35184373989377 : i64>, !mod_arith.int<35184376545281 : i64>, !mod_arith.int<35184377331713 : i64>, !mod_arith.int<35184378511361 : i64>, !mod_arith.int<35184378707969 : i64>>, polynomialModulus = <1 + x**32768>>, encryption_type = mix>, key = <>, modulus_chain = <elements = <36028797019488257 : i64, 35184372744193 : i64, 35184373006337 : i64, 35184373989377 : i64, 35184376545281 : i64, 35184377331713 : i64, 35184378511361 : i64, 35184378707969 : i64>, current = 7>>, !lwe.lwe_secret_key<key = <>, ring = <coefficientType = !rns.rns<!mod_arith.int<36028797019488257 : i64>, !mod_arith.int<35184372744193 : i64>, !mod_arith.int<35184373006337 : i64>, !mod_arith.int<35184373989377 : i64>, !mod_arith.int<35184376545281 : i64>, !mod_arith.int<35184377331713 : i64>, !mod_arith.int<35184378511361 : i64>, !mod_arith.int<35184378707969 : i64>>, polynomialModulus = <1 + x**32768>>>) -> !lwe.lwe_plaintext<plaintext_space = <ring = <coefficientType = f64, polynomialModulus = <1 + x**32768>>, encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>>>
    %0 = lwe.rlwe_decode %pt {encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>, ring = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**32768>>} : !lwe.lwe_plaintext<plaintext_space = <ring = <coefficientType = f64, polynomialModulus = <1 + x**32768>>, encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>>> -> tensor<1x1024xf32>
    %concat = tensor.concat dim(0) %0 : (tensor<1x1024xf32>) -> tensor<1x1024xf32>
    %1 = scf.for %arg1 = %c0 to %c1024 step %c1 iter_args(%arg2 = %cst) -> (tensor<1x10xf32>) {
      %2 = arith.addi %arg1, %c6 : index
      %3 = arith.remsi %2, %c16 : index
      %4 = arith.cmpi sge, %3, %c6 : index
      %5 = scf.if %4 -> (tensor<1x10xf32>) {
        %6 = arith.remsi %arg1, %c16 : index
        %extracted_1 = tensor.extract %concat[%c0, %arg1] : tensor<1x1024xf32>
        %inserted = tensor.insert %extracted_1 into %arg2[%c0, %6] : tensor<1x10xf32>
        scf.yield %inserted : tensor<1x10xf32>
      } else {
        scf.yield %arg2 : tensor<1x10xf32>
      }
      scf.yield %5 : tensor<1x10xf32>
    }
    return %1 : tensor<1x10xf32>
  }
  // CHECK: func.func public @main(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**8192{{.*}}current = 0>>
  // CHECK: call @logits
  // CHECK: ckks.level_reduce
  // CHECK: ckks.ring_switch
  // CHECK: return
  func.func public @main(%arg0: !ct {tensor_ext.original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">>}) -> (!ct {ckks.log_range = 0.000000e+00 : f64, tensor_ext.original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">>}) attributes {heir.interface = {func_name = "main", roles = ["entry", "server.evaluate"]}} {
    %0 = func.call @logits(%arg0) : (!ct) -> !ct
    return %0 : !ct
  }
  // CHECK: func.func @main__decrypt__result0
  // CHECK-SAME: 1 + x**8192
  func.func @main__decrypt__result0(%arg0: !ct, %sk: !lwe.lwe_secret_key<key = <>, ring = <coefficientType = !rns.rns<!mod_arith.int<36028797019488257 : i64>, !mod_arith.int<35184372744193 : i64>, !mod_arith.int<35184373006337 : i64>, !mod_arith.int<35184373989377 : i64>, !mod_arith.int<35184376545281 : i64>, !mod_arith.int<35184377331713 : i64>, !mod_arith.int<35184378511361 : i64>, !mod_arith.int<35184378707969 : i64>>, polynomialModulus = <1 + x**32768>>>) -> tensor<1x10xf32> attributes {heir.interface = {func_name = "main", index = 0 : i64, roles = ["client.decrypt"]}} {
    %c1024 = arith.constant 1024 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<1x10xf32>
    %c0_0 = arith.constant 0 : index
    %extracted = tensor.extract %arg0[%c0_0] : !ct
    %pt = lwe.rlwe_decrypt %extracted, %sk : (!lwe.lwe_ciphertext<plaintext_space = <ring = <coefficientType = f64, polynomialModulus = <1 + x**32768>>, encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>>, ciphertext_space = <ring = <coefficientType = !rns.rns<!mod_arith.int<36028797019488257 : i64>, !mod_arith.int<35184372744193 : i64>, !mod_arith.int<35184373006337 : i64>, !mod_arith.int<35184373989377 : i64>, !mod_arith.int<35184376545281 : i64>, !mod_arith.int<35184377331713 : i64>, !mod_arith.int<35184378511361 : i64>, !mod_arith.int<35184378707969 : i64>>, polynomialModulus = <1 + x**32768>>, encryption_type = mix>, key = <>, modulus_chain = <elements = <36028797019488257 : i64, 35184372744193 : i64, 35184373006337 : i64, 35184373989377 : i64, 35184376545281 : i64, 35184377331713 : i64, 35184378511361 : i64, 35184378707969 : i64>, current = 7>>, !lwe.lwe_secret_key<key = <>, ring = <coefficientType = !rns.rns<!mod_arith.int<36028797019488257 : i64>, !mod_arith.int<35184372744193 : i64>, !mod_arith.int<35184373006337 : i64>, !mod_arith.int<35184373989377 : i64>, !mod_arith.int<35184376545281 : i64>, !mod_arith.int<35184377331713 : i64>, !mod_arith.int<35184378511361 : i64>, !mod_arith.int<35184378707969 : i64>>, polynomialModulus = <1 + x**32768>>>) -> !lwe.lwe_plaintext<plaintext_space = <ring = <coefficientType = f64, polynomialModulus = <1 + x**32768>>, encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>>>
    %0 = lwe.rlwe_decode %pt {encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>, ring = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**32768>>} : !lwe.lwe_plaintext<plaintext_space = <ring = <coefficientType = f64, polynomialModulus = <1 + x**32768>>, encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>>> -> tensor<1x1024xf32>
    %concat = tensor.concat dim(0) %0 : (tensor<1x1024xf32>) -> tensor<1x1024xf32>
    %1 = scf.for %arg1 = %c0 to %c1024 step %c1 iter_args(%arg2 = %cst) -> (tensor<1x10xf32>) {
      %2 = arith.addi %arg1, %c6 : index
      %3 = arith.remsi %2, %c16 : index
      %4 = arith.cmpi sge, %3, %c6 : index
      %5 = scf.if %4 -> (tensor<1x10xf32>) {
        %6 = arith.remsi %arg1, %c16 : index
        %extracted_1 = tensor.extract %concat[%c0, %arg1] : tensor<1x1024xf32>
        %inserted = tensor.insert %extracted_1 into %arg2[%c0, %6] : tensor<1x10xf32>
        scf.yield %inserted : tensor<1x10xf32>
      } else {
        scf.yield %arg2 : tensor<1x10xf32>
      }
      scf.yield %5 : tensor<1x10xf32>
    }
    return %1 : tensor<1x10xf32>
  }
}
