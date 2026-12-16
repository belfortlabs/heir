// RUN: heir-opt --lwe-to-cheddar=use-cyclops-runtime=true %s | FileCheck %s
// RUN: not heir-opt --lwe-to-cheddar %s 2>&1 | FileCheck %s --check-prefix=CHEDDAR

// Cyclops bootstraps to a level below its profile's output level through the
// family's profile for that level; scale-snu CHEDDAR has no such bootstrap.

#enc = #lwe.inverse_canonical_encoding<scaling_factor = 1099511627776>
#key = #lwe.key<>
#chain1 = #lwe.modulus_chain<elements = <36028797019488257 : i64, 1099512938497 : i64>, current = 1>
#chain0 = #lwe.modulus_chain<elements = <36028797019488257 : i64, 1099512938497 : i64>, current = 0>
#ring_f64 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**65536>>
!rns1 = !rns.rns<!mod_arith.int<36028797019488257 : i64>, !mod_arith.int<1099512938497 : i64>>
!rns0 = !rns.rns<!mod_arith.int<36028797019488257 : i64>>
#ring_rns1 = #polynomial.ring<coefficientType = !rns1, polynomialModulus = <1 + x**65536>>
#ring_rns0 = #polynomial.ring<coefficientType = !rns0, polynomialModulus = <1 + x**65536>>
!ct1 = !lwe.lwe_ciphertext<plaintext_space = <ring = #ring_f64, encoding = #enc>, ciphertext_space = <ring = #ring_rns1, encryption_type = mix>, key = #key, modulus_chain = #chain1>
!ct0 = !lwe.lwe_ciphertext<plaintext_space = <ring = #ring_f64, encoding = #enc>, ciphertext_space = <ring = #ring_rns0, encryption_type = mix>, key = #key, modulus_chain = #chain0>

module attributes {
  scheme.ckks,
  ckks.schemeParam = #ckks.scheme_param<
    logN = 16,
    Q = [36028797019488257, 1099512938497],
    P = [2305843009211596801],
    logDefaultScale = 40
  >
} {
  // CHECK: func.func @main(
  // CHECK-SAME: !boot_context
  // CHECK: cheddar.boot %{{.*}} {level = 0 : i64}
  // CHEDDAR: failed to legalize operation 'ckks.bootstrap'
  func.func @main(%ct: !ct0) -> !ct0 {
    %booted = ckks.bootstrap %ct {targetLevel = 0 : i64} : !ct0 -> !ct0
    return %booted : !ct0
  }
}
