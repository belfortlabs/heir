// RUN: heir-opt --cheddar-fold-bootstrap-target-level=log-message-ratio=5 %s | FileCheck %s --check-prefix=SAME
// RUN: heir-opt --cheddar-fold-bootstrap-target-level=log-message-ratio=7 %s | FileCheck %s --check-prefix=OVERRIDE

// The bootstrap config gives no ratio, so the program's bootstrap runs with
// Cyclops' default of 5, as do the family's lower profiles. Overriding the
// program's ratio with the same value still folds; overriding it with another
// keeps every bootstrap on the program's profile.

!Z1095233372161_i64_ = !mod_arith.int<1095233372161 : i64>
!Z1032955396097_i64_ = !mod_arith.int<1032955396097 : i64>
!Z1005037682689_i64_ = !mod_arith.int<1005037682689 : i64>
!Z998595133441_i64_ = !mod_arith.int<998595133441 : i64>
!Z65537_i64_ = !mod_arith.int<65537 : i64>

!rns_L0_ = !rns.rns<!Z1095233372161_i64_>
!rns_L1_ = !rns.rns<!Z1095233372161_i64_, !Z1032955396097_i64_>
!rns_L2_ = !rns.rns<!Z1095233372161_i64_, !Z1032955396097_i64_, !Z1005037682689_i64_>
!rns_L3_ = !rns.rns<!Z1095233372161_i64_, !Z1032955396097_i64_, !Z1005037682689_i64_, !Z998595133441_i64_>

#ring_Z65537_i64_1_x1024_ = #polynomial.ring<coefficientType = !Z65537_i64_, polynomialModulus = <1 + x**1024>>
#ring_rns_L0_1_x1024_ = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**1024>>
#ring_rns_L1_1_x1024_ = #polynomial.ring<coefficientType = !rns_L1_, polynomialModulus = <1 + x**1024>>
#ring_rns_L2_1_x1024_ = #polynomial.ring<coefficientType = !rns_L2_, polynomialModulus = <1 + x**1024>>
#ring_rns_L3_1_x1024_ = #polynomial.ring<coefficientType = !rns_L3_, polynomialModulus = <1 + x**1024>>

#inverse_canonical_encoding = #lwe.inverse_canonical_encoding<scaling_factor = 0>
#key = #lwe.key<>

#plaintext_space = #lwe.plaintext_space<ring = #ring_Z65537_i64_1_x1024_, encoding = #inverse_canonical_encoding>

!pt = !lwe.lwe_plaintext<plaintext_space = #plaintext_space>

#ciphertext_space_L0_ = #lwe.ciphertext_space<ring = #ring_rns_L0_1_x1024_, encryption_type = lsb>
#ciphertext_space_L1_ = #lwe.ciphertext_space<ring = #ring_rns_L1_1_x1024_, encryption_type = lsb>
#ciphertext_space_L2_ = #lwe.ciphertext_space<ring = #ring_rns_L2_1_x1024_, encryption_type = lsb>
#ciphertext_space_L3_ = #lwe.ciphertext_space<ring = #ring_rns_L3_1_x1024_, encryption_type = lsb>

#modulus_chain_L3_C3_ = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64, 1005037682689 : i64, 998595133441 : i64>, current = 3>
#modulus_chain_L3_C2_ = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64, 1005037682689 : i64, 998595133441 : i64>, current = 2>
#modulus_chain_L3_C1_ = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64, 1005037682689 : i64, 998595133441 : i64>, current = 1>
#modulus_chain_L3_C0_ = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64, 1005037682689 : i64, 998595133441 : i64>, current = 0>

!ct3 = !lwe.lwe_ciphertext<plaintext_space = #plaintext_space, ciphertext_space = #ciphertext_space_L3_, key = #key, modulus_chain = #modulus_chain_L3_C3_>
!ct2 = !lwe.lwe_ciphertext<plaintext_space = #plaintext_space, ciphertext_space = #ciphertext_space_L2_, key = #key, modulus_chain = #modulus_chain_L3_C2_>
!ct1 = !lwe.lwe_ciphertext<plaintext_space = #plaintext_space, ciphertext_space = #ciphertext_space_L1_, key = #key, modulus_chain = #modulus_chain_L3_C1_>
!ct0 = !lwe.lwe_ciphertext<plaintext_space = #plaintext_space, ciphertext_space = #ciphertext_space_L0_, key = #key, modulus_chain = #modulus_chain_L3_C0_>

#family = #cheddar.parameter_family<definition = "{}", profile = "3lvl", outputLevels = [0, 1]>

// SAME: ckks.bootstrap %{{.*}} {targetLevel = 1 : i64}
// SAME-NOT: ckks.level_reduce
// OVERRIDE: ckks.bootstrap
// OVERRIDE-NOT: targetLevel
// OVERRIDE: ckks.level_reduce
module attributes {cheddar.bootstrap_config = #cheddar.bootstrap_config<numCtsLevels = 1, numStcLevels = 1, numEvalModLevels = 1>, cheddar.parameter_family = #family} {
  func.func @fold(%x: !ct0) -> !ct1 {
    %b = ckks.bootstrap %x : !ct0 -> !ct3
    %r = ckks.level_reduce %b {levelToDrop = 2} : !ct3 -> !ct1
    return %r : !ct1
  }
}
