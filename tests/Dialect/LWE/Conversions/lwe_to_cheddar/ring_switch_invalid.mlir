// RUN: heir-opt --split-input-file --verify-diagnostics --lwe-to-cheddar=use-cyclops-runtime=true %s

// Cyclops builds the smaller ring of a ring switch with the level-0 prime only,
// so a switch above level 0 cannot run.

#enc = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64>, current = 1>
#pt_1024 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**1024>>
#pt_256 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**256>>
!rns = !rns.rns<!mod_arith.int<36028797018652673 : i64>, !mod_arith.int<35184372121601 : i64>>
#ct_1024 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**1024>>
#ct_256 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**256>>
!ct_1024 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_1024, encoding = #enc>, ciphertext_space = <ring = #ct_1024, encryption_type = mix>, key = #key, modulus_chain = #chain>
!ct_256 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_256, encoding = #enc>, ciphertext_space = <ring = #ct_256, encryption_type = mix>, key = #key, modulus_chain = #chain>

module attributes {backend.cheddar, ckks.schemeParam = #ckks.scheme_param<logN = 10, Q = [36028797018652673, 35184372121601], P = [1152921504606994433], logDefaultScale = 45, encryptionTechnique = extended>, scheme.ckks} {
  func.func @above_level_zero(%ct: !ct_1024) -> !ct_256 {
    // expected-error@+2 {{the Cyclops runtime switches rings only at level 0}}
    // expected-error@+1 {{failed to legalize operation 'ckks.ring_switch'}}
    %0 = ckks.ring_switch %ct : !ct_1024 -> !ct_256
    return %0 : !ct_256
  }
}

// -----

// The switch runs on the scheme's context and evaluation keys, so a second
// switch from an already smaller ring cannot run.

#enc = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64>, current = 0>
#pt_16384 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**16384>>
#pt_8192 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**8192>>
#pt_4096 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**4096>>
!rns = !rns.rns<!mod_arith.int<36028797018652673 : i64>>
#ct_16384 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**16384>>
#ct_8192 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**8192>>
#ct_4096 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**4096>>
!ct_16384 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_16384, encoding = #enc>, ciphertext_space = <ring = #ct_16384, encryption_type = mix>, key = #key, modulus_chain = #chain>
!ct_8192 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_8192, encoding = #enc>, ciphertext_space = <ring = #ct_8192, encryption_type = mix>, key = #key, modulus_chain = #chain>
!ct_4096 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_4096, encoding = #enc>, ciphertext_space = <ring = #ct_4096, encryption_type = mix>, key = #key, modulus_chain = #chain>

module attributes {backend.cheddar, ckks.schemeParam = #ckks.scheme_param<logN = 14, Q = [36028797018652673, 35184372121601], P = [1152921504606994433], logDefaultScale = 45, encryptionTechnique = extended>, scheme.ckks} {
  func.func @chained(%ct: !ct_16384) -> !ct_4096 {
    %0 = ckks.ring_switch %ct : !ct_16384 -> !ct_8192
    // expected-error@+2 {{the Cyclops runtime switches rings only from the scheme's ring}}
    // expected-error@+1 {{failed to legalize operation 'ckks.ring_switch'}}
    %1 = ckks.ring_switch %0 : !ct_8192 -> !ct_4096
    return %1 : !ct_4096
  }
}

// -----

// The Cyclops GPU runtime has NTT kernels for rings of degree 2^12 and up
// only.

#enc = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64>, current = 0>
#pt_16384 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**16384>>
#pt_2048 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**2048>>
!rns = !rns.rns<!mod_arith.int<36028797018652673 : i64>>
#ct_16384 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**16384>>
#ct_2048 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**2048>>
!ct_16384 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_16384, encoding = #enc>, ciphertext_space = <ring = #ct_16384, encryption_type = mix>, key = #key, modulus_chain = #chain>
!ct_2048 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_2048, encoding = #enc>, ciphertext_space = <ring = #ct_2048, encryption_type = mix>, key = #key, modulus_chain = #chain>

module attributes {backend.cheddar, ckks.schemeParam = #ckks.scheme_param<logN = 14, Q = [36028797018652673, 35184372121601], P = [1152921504606994433], logDefaultScale = 45, encryptionTechnique = extended>, scheme.ckks} {
  func.func @too_small(%ct: !ct_16384) -> !ct_2048 {
    // expected-error@+2 {{the Cyclops runtime has no ring of degree 2^11 (the smallest is 2^12)}}
    // expected-error@+1 {{failed to legalize operation 'ckks.ring_switch'}}
    %0 = ckks.ring_switch %ct : !ct_16384 -> !ct_2048
    return %0 : !ct_2048
  }
}

// -----

// The entry interface serializes each output in the ring scheme.output_rings
// records, so an entry result in a smaller ring needs a matching record.

#enc = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64>, current = 0>
#pt_16384 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**16384>>
#pt_8192 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**8192>>
!rns = !rns.rns<!mod_arith.int<36028797018652673 : i64>>
#ct_16384 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**16384>>
#ct_8192 = #polynomial.ring<coefficientType = !rns, polynomialModulus = <1 + x**8192>>
!ct_16384 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_16384, encoding = #enc>, ciphertext_space = <ring = #ct_16384, encryption_type = mix>, key = #key, modulus_chain = #chain>
!ct_8192 = !lwe.lwe_ciphertext<plaintext_space = <ring = #pt_8192, encoding = #enc>, ciphertext_space = <ring = #ct_8192, encryption_type = mix>, key = #key, modulus_chain = #chain>

module attributes {backend.cheddar, ckks.schemeParam = #ckks.scheme_param<logN = 14, Q = [36028797018652673, 35184372121601], P = [1152921504606994433], logDefaultScale = 45, encryptionTechnique = extended>, scheme.ckks} {
  // expected-error@+1 {{returns result 0 in the ring of log2 degree 13 (0 for the scheme's), but scheme.output_rings records 0}}
  func.func @unrecorded(%ct: !ct_16384) -> !ct_8192 attributes {heir.interface = {func_name = "unrecorded", roles = ["entry", "server.evaluate"]}} {
    %0 = ckks.ring_switch %ct : !ct_16384 -> !ct_8192
    return %0 : !ct_8192
  }
}
