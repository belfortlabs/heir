// RUN: heir-opt --cheddar-fold-bootstrap-target-level --split-input-file %s | FileCheck %s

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

// A level reduction right after a bootstrap becomes the bootstrap's target
// level when the family has a profile for that level (here, levels 0 and 1
// below the family's output level 3).
#family = #cheddar.parameter_family<definition = "{}", profile = "3lvl", outputLevels = [0, 1]>

// CHECK: func.func @fold
// CHECK-SAME: (%[[X:.*]]: !ct
// CHECK-NEXT: %[[B:.*]] = ckks.bootstrap %[[X]] {targetLevel = 1 : i64}
// CHECK-NEXT: return %[[B]]
module attributes {cheddar.parameter_family = #family} {
  func.func @fold(%x: !ct0) -> !ct1 {
    %b = ckks.bootstrap %x : !ct0 -> !ct3
    %r = ckks.level_reduce %b {levelToDrop = 2} : !ct3 -> !ct1
    return %r : !ct1
  }

  // The family has no profile landing at level 2.
  // CHECK: func.func @missing_profile
  // CHECK-NEXT: ckks.bootstrap
  // CHECK-NOT: targetLevel
  // CHECK-NEXT: ckks.level_reduce
  func.func @missing_profile(%x: !ct0) -> !ct2 {
    %b = ckks.bootstrap %x : !ct0 -> !ct3
    %r = ckks.level_reduce %b : !ct3 -> !ct2
    return %r : !ct2
  }

  // The bootstrap's output at level 3 has another use.
  // CHECK: func.func @multi_use
  // CHECK-NEXT: %[[B:.*]] = ckks.bootstrap
  // CHECK-NOT: targetLevel
  // CHECK-NEXT: ckks.level_reduce %[[B]]
  // CHECK-NEXT: return %[[B]]
  func.func @multi_use(%x: !ct0) -> (!ct3, !ct1) {
    %b = ckks.bootstrap %x : !ct0 -> !ct3
    %r = ckks.level_reduce %b {levelToDrop = 2} : !ct3 -> !ct1
    return %b, %r : !ct3, !ct1
  }

  // A bootstrap that already has a target level is left alone, and so is the
  // reduction after it.
  // CHECK: func.func @already_targeted
  // CHECK-NEXT: ckks.bootstrap %{{.*}} {targetLevel = 1 : i64}
  // CHECK-NEXT: ckks.level_reduce
  func.func @already_targeted(%x: !ct0) -> !ct0 {
    %b = ckks.bootstrap %x {targetLevel = 1 : i64} : !ct0 -> !ct1
    %r = ckks.level_reduce %b : !ct1 -> !ct0
    return %r : !ct0
  }

  // The folded bootstrap stays where the bootstrap was, outside the loop that
  // holds the reduction.
  // CHECK: func.func @reduce_in_loop
  // CHECK: %[[B:.*]] = ckks.bootstrap %{{.*}} {targetLevel = 1 : i64}
  // CHECK-NEXT: scf.for
  // CHECK-NOT: ckks.bootstrap
  // CHECK: ckks.add %{{.*}}, %[[B]]
  func.func @reduce_in_loop(%x: !ct0, %init: !ct1) -> !ct1 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %b = ckks.bootstrap %x : !ct0 -> !ct3
    %sum = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> (!ct1) {
      %r = ckks.level_reduce %b {levelToDrop = 2} : !ct3 -> !ct1
      %s = ckks.add %acc, %r : (!ct1, !ct1) -> !ct1
      scf.yield %s : !ct1
    }
    return %sum : !ct1
  }
}

// -----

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

// Without a bootstrap family the pair stays: the parameter set fixes a single
// bootstrap.
// CHECK: func.func @no_family
// CHECK-NEXT: ckks.bootstrap
// CHECK-NOT: targetLevel
// CHECK-NEXT: ckks.level_reduce
module {
  func.func @no_family(%x: !ct0) -> !ct1 {
    %b = ckks.bootstrap %x : !ct0 -> !ct3
    %r = ckks.level_reduce %b {levelToDrop = 2} : !ct3 -> !ct1
    return %r : !ct1
  }
}
