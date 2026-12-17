// RUN: heir-opt --lwe-to-cheddar=use-cyclops-runtime=true %s | FileCheck %s

// A level-0 ciphertext in the scheme's ring switches to a ring four times
// smaller with the scheme's context and evaluation keys.

#enc = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64>, current = 0>
#pt_16384 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**16384>>
#pt_4096 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**4096>>
!rns = !rns.rns<!mod_arith.int<36028797018652673 : i64>>
#ct_16384 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**16384>>
#ct_4096 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**4096>>
!ct_16384 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_16384, encoding = #enc>, ciphertext_space = <ring = #ct_16384, encryption_type = mix>, key = #key, modulus_chain = #chain>
!ct_4096 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_4096, encoding = #enc>, ciphertext_space = <ring = #ct_4096, encryption_type = mix>, key = #key, modulus_chain = #chain>

module attributes {backend.cheddar, ckks.schemeParam = #ckks.scheme_param<logN = 14, Q = [36028797018652673, 35184372121601], P = [1152921504606994433], logDefaultScale = 45, encryptionTechnique = extended>, scheme.ckks} {
  // CHECK: func.func @direct(
  // CHECK: cheddar.ring_switch
  // CHECK-SAME: {ringLogDegree = 12 : i64}
  func.func @direct(%ct: !ct_16384) -> !ct_4096 {
    %0 = ckks.ring_switch %ct : !ct_16384 -> !ct_4096
    return %0 : !ct_4096
  }
}
