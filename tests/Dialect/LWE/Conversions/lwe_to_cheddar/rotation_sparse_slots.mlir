// RUN: heir-opt %s --lwe-to-cheddar=use-cyclops-runtime=true | FileCheck %s

// The ring has 32768 slots but the ciphertexts hold 16384 (sparse packing, as
// in a bootstrapping program). The runtime reduces a rotation distance modulo
// the slot count of the ciphertext, so the distance on the op, which also
// names the rotation key, must be reduced the same way.

#inverse_canonical_encoding = #lwe.inverse_canonical_encoding<scaling_factor = 1099511627776>
#key = #lwe.key<>
#modulus_chain_L10_C10 = #lwe.modulus_chain<elements = <36028797019488257 : i64, 1099512938497 : i64, 1099510054913 : i64, 1099507695617 : i64, 1099515691009 : i64, 1099516870657 : i64, 1099506515969 : i64, 1099504549889 : i64, 1099503894529 : i64, 1099503370241 : i64, 1099502714881 : i64>, current = 10>
#ring_f64_1_x65536 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**65536>>
!rns_L10 = !rns.rns<!mod_arith.int<36028797019488257 : i64>, !mod_arith.int<1099512938497 : i64>, !mod_arith.int<1099510054913 : i64>, !mod_arith.int<1099507695617 : i64>, !mod_arith.int<1099515691009 : i64>, !mod_arith.int<1099516870657 : i64>, !mod_arith.int<1099506515969 : i64>, !mod_arith.int<1099504549889 : i64>, !mod_arith.int<1099503894529 : i64>, !mod_arith.int<1099503370241 : i64>, !mod_arith.int<1099502714881 : i64>>
#ring_rns_L10_1_x65536 = #polynomial.ring<coefficientType = !rns_L10, polynomialModulus = <1 + x**65536>>
#ciphertext_space_L10 = #lwe.ciphertext_space<ring = #ring_rns_L10_1_x65536, encryption_type = ckks>
!ct_L10 = !lwe.lwe_ciphertext<encoding = #inverse_canonical_encoding, ciphertext_space = #ciphertext_space_L10, key = #key, modulus_chain = #modulus_chain_L10_C10>
!pt = !lwe.lwe_plaintext<plaintext_space = <ring = #ring_f64_1_x65536, encoding = #inverse_canonical_encoding>>

module attributes {scheme.ckks, scheme.requested_slot_count = 16384 : i64, ckks.schemeParam = #ckks.scheme_param<logN = 16, Q = [36028797019488257, 1099512938497, 1099510054913, 1099507695617, 1099515691009, 1099516870657, 1099506515969, 1099504549889, 1099503894529, 1099503370241, 1099502714881], P = [2305843009211596801, 2305843009210023937, 2305843009208713217], logDefaultScale = 40>} {
  // CHECK: func @negative_rotation
  // CHECK: cheddar.hrot
  // CHECK-SAME: static_distance = 16368
  func.func @negative_rotation(%ct: !ct_L10) -> !ct_L10 {
    %0 = ckks.rotate %ct <static_shift = -16> : !ct_L10
    return %0 : !ct_L10
  }

  // CHECK: func @rotation_above_slot_count
  // CHECK: cheddar.hrot
  // CHECK-SAME: static_distance = 16368
  func.func @rotation_above_slot_count(%ct: !ct_L10) -> !ct_L10 {
    %shift = arith.constant 32752 : index
    %0 = ckks.rotate %ct, %shift : index : !ct_L10
    return %0 : !ct_L10
  }

  // A rotation by the slot count of the ciphertext is the identity.
  // CHECK: func @identity_rotation
  // CHECK-NOT: cheddar.hrot
  // CHECK: return
  func.func @identity_rotation(%ct: !ct_L10) -> !ct_L10 {
    %0 = ckks.rotate %ct <static_shift = 16384> : !ct_L10
    return %0 : !ct_L10
  }
}
