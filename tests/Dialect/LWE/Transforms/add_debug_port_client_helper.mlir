// RUN: heir-opt --mlir-print-local-scope --lwe-add-debug-port=insert-debug-after-every-op=true %s | FileCheck %s

// Debug calls after every op cover the evaluated function. A client helper
// such as decryption keeps its signature: a client built apart from the server
// has no debug handler to pass.

!Z1095233372161_i64_ = !mod_arith.int<1095233372161 : i64>
!Z65537_i64_ = !mod_arith.int<65537 : i64>

!rns_L0_ = !rns.rns<!Z1095233372161_i64_>

#ring_Z65537_i64_1_x32_ = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**32>>
#ring_rns_L0_1_x32_ = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**32>>

#full_crt_packing_encoding = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key = #lwe.key<>

#modulus_chain_L5_C0_ = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64, 1005037682689 : i64, 998595133441 : i64, 972824936449 : i64, 959939837953 : i64>, current = 0>

#plaintext_space = #lwe.plaintext_space<ring = #ring_Z65537_i64_1_x32_, encoding = #full_crt_packing_encoding>

#ciphertext_space_L0_ = #lwe.ciphertext_space<ring = #ring_rns_L0_1_x32_, encryption_type = lsb>

!ty = !lwe.lwe_ciphertext<encoding = #full_crt_packing_encoding, ciphertext_space = #ciphertext_space_L0_, key = #key, modulus_chain = #modulus_chain_L5_C0_>

module {
  // CHECK: func @foo
  // CHECK-SAME: (%[[SK:[^:]*]]: !lwe.lwe_secret_key{{.*}}, %[[ARG:[^:]*]]: !lwe.lwe_ciphertext<{{.*}}>)
  // CHECK: call @__heir_debug_0(%[[SK]], %[[ARG]])
  func.func @foo(%arg0: !ty) -> !ty
      attributes {heir.interface = {func_name = "foo", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : !ty
  }

  // CHECK: func @foo__decrypt__result0
  // CHECK-SAME: (%[[ARG2:[^:]*]]: !lwe.lwe_ciphertext<{{.*}}>)
  // CHECK-NEXT: return %[[ARG2]]
  func.func @foo__decrypt__result0(%arg0: !ty) -> !ty
      attributes {heir.interface = {func_name = "foo", index = 0 : i64, roles = ["client.decrypt"]}} {
    return %arg0 : !ty
  }
}
