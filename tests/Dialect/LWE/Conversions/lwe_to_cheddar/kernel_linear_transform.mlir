// RUN: heir-opt --lwe-to-cheddar %s | FileCheck %s
// RUN: heir-opt --lwe-to-cheddar=enable-min-ks=false %s | FileCheck %s --check-prefix=NO-MIN-KS
// RUN: heir-opt --lwe-to-cheddar='enable-min-ks=false use-cyclops-runtime=true' %s | FileCheck %s --check-prefix=CYCLOPS

#enc = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#chain_in = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64>, current = 1>
#chain_out = #lwe.modulus_chain<elements = <36028797018652673 : i64, 35184372121601 : i64>, current = 0>
#rf = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**1024>>
!rns_in = !rns.rns<!mod_arith.int<36028797018652673 : i64>, !mod_arith.int<35184372121601 : i64>>
!rns_out = !rns.rns<!mod_arith.int<36028797018652673 : i64>>
#rr_in = #polynomial.ring<coefficientType = !rns_in, polynomialModulus = <1 + x**1024>>
#rr_out = #polynomial.ring<coefficientType = !rns_out, polynomialModulus = <1 + x**1024>>
#cs_in = #lwe.ciphertext_space<ring = #rr_in, encryption_type = mix>
#cs_out = #lwe.ciphertext_space<ring = #rr_out, encryption_type = mix>
!ct_in = !lwe.lwe_ciphertext<plaintext_space = <ring = #rf, encoding = #enc>, ciphertext_space = #cs_in, key = #key, modulus_chain = #chain_in>
!ct_out = !lwe.lwe_ciphertext<plaintext_space = <ring = #rf, encoding = #enc>, ciphertext_space = #cs_out, key = #key, modulus_chain = #chain_out>
!prepared = !kernel.prepared_linear_transform<level = 1, slots = 512, log_bsgs_ratio = 0>

module attributes {backend.cheddar, ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = [36028797018652673, 35184372121601], P = [1152921504606994433], logDefaultScale = 45, encryptionTechnique = extended>, scheme.ckks} {
  // CHECK: func.func @linear_transform
  // CHECK: arith.constant dense<
  // CHECK: cheddar.linear_transform
  // CHECK-SAME: bs = 4 : i64
  // CHECK-SAME: diagonal_indices = array<i32: 0, 1, 3>
  // CHECK-SAME: gs = 1 : i64
  // CHECK-SAME: level = 1 : i64
  // CHECK-NOT: log_pt_size_per_prime
  func.func @linear_transform(%ct: !ct_in) -> !ct_out {
    %diagonals = arith.constant dense<1.0> : tensor<3x8xf64>
    %0 = kernel.linear_transform %ct, %diagonals {diagonal_indices = array<i64: 0, 1, 3>} : !ct_in, tensor<3x8xf64> -> !ct_out
    return %0 : !ct_out
  }

  // Complete baby- and giant-step progressions select scale-snu's minimum-key
  // switch path and plan only the two progression-stride keys.
  // CHECK: func.func @linear_transform_min_ks
  // CHECK: cheddar.linear_transform
  // CHECK-SAME: bs = 4 : i64
  // CHECK-SAME: diagonal_indices = array<i32: 0, 1, 2, 3, 4, 5, 6, 7>
  // CHECK-SAME: gs = 2 : i64
  // CHECK-SAME: level = 1 : i64
  // CHECK-SAME: min_ks = true
  // NO-MIN-KS: func.func @linear_transform_min_ks
  // NO-MIN-KS: cheddar.linear_transform
  // NO-MIN-KS-NOT: min_ks = true
  // NO-MIN-KS: func.func @prepare_linear_transform
  func.func @linear_transform_min_ks(%ct: !ct_in) -> !ct_out {
    %diagonals = arith.constant dense<1.0> : tensor<8x8xf64>
    %0 = kernel.linear_transform %ct, %diagonals {diagonal_indices = array<i64: 0, 1, 2, 3, 4, 5, 6, 7>} : !ct_in, tensor<8x8xf64> -> !ct_out
    return %0 : !ct_out
  }

  // CHECK: func.func @prepare_linear_transform(
  // CHECK-SAME: !context
  // CHECK: cheddar.prepare_linear_transform
  // CHECK-SAME: bs = 4 : i64
  // CHECK-SAME: diagonal_indices = array<i32: 0, 1, 3>
  // CHECK-SAME: gs = 1 : i64
  // CHECK-SAME: level = 1 : i64
  // CHECK-SAME: source_row_indices = array<i32: 0, 2, 4>
  // CYCLOPS: func.func @prepare_linear_transform(
  // CYCLOPS: cheddar.prepare_linear_transform
  // CYCLOPS-SAME: bs = 0 : i64
  // CYCLOPS-SAME: gs = 0 : i64
  // CYCLOPS-SAME: log_pt_size_per_prime = 4 : i64
  func.func @prepare_linear_transform(%diagonals: tensor<5x8xf64>) -> !prepared {
    %0 = kernel.prepare_linear_transform %diagonals {diagonal_indices = array<i64: 0, 1, 3>, source_row_indices = array<i64: 0, 2, 4>} : tensor<5x8xf64> -> !prepared
    return %0 : !prepared
  }

  // CHECK: func.func @apply_linear_transform(
  // CHECK: cheddar.apply_prepared_linear_transform
  // CHECK-SAME: min_ks = true
  func.func @apply_linear_transform(%ct: !ct_in, %prepared: !prepared) -> !ct_out {
    %0 = kernel.apply_linear_transform %ct, %prepared {diagonal_indices = array<i64: 0, 1, 2, 3, 4, 5, 6, 7>, diagonal_width = 8 : i64} : !ct_in, !prepared -> !ct_out
    return %0 : !ct_out
  }

  // Cyclops plans its own baby/giant split and offers no way to pin one, so the
  // grid is handed over as (0, 0) and the keys are requested from the runtime
  // in key generation instead.
  // CYCLOPS: func.func @sparse_linear_transform
  // CYCLOPS: cheddar.linear_transform
  // CYCLOPS-SAME: bs = 0 : i64
  // CYCLOPS-SAME: gs = 0 : i64
  // CYCLOPS-SAME: log_pt_size_per_prime = 11 : i64
  func.func @sparse_linear_transform(%ct: !ct_in) -> !ct_out {
    %diagonals = arith.constant dense<1.0> : tensor<54x1024xf64>
    %0 = kernel.linear_transform %ct, %diagonals {diagonal_indices = array<i64: 0, 47, 48, 95, 96, 143, 144, 191, 192, 239, 240, 287, 288, 335, 336, 383, 384, 431, 432, 479, 480, 495, 496, 527, 528, 543, 544, 575, 576, 591, 592, 623, 624, 639, 640, 671, 672, 687, 688, 719, 720, 735, 736, 783, 784, 831, 832, 879, 880, 927, 928, 975, 976, 1023>} : !ct_in, tensor<54x1024xf64> -> !ct_out
    return %0 : !ct_out
  }

  // Cyclops discards any period at or above log_degree - 1 (a repetition ratio
  // of 2 or less loses more to strided loads than it saves), so width 2048 at
  // logN 13 -- ratio exactly 2 -- records nothing rather than a period the
  // runtime would ignore. Width 4096 is past the ring's slot capacity entirely.
  // CYCLOPS: func.func @ratio_two_linear_transform
  // CYCLOPS: cheddar.linear_transform
  // CYCLOPS-NOT: log_pt_size_per_prime
  func.func @ratio_two_linear_transform(%ct: !ct_in) -> !ct_out {
    %diagonals = arith.constant dense<1.0> : tensor<3x2048xf64>
    %0 = kernel.linear_transform %ct, %diagonals {diagonal_indices = array<i64: 0, 1, 3>} : !ct_in, tensor<3x2048xf64> -> !ct_out
    return %0 : !ct_out
  }
  // CYCLOPS: func.func @full_width_linear_transform
  // CYCLOPS: cheddar.linear_transform
  // CYCLOPS-NOT: log_pt_size_per_prime
  // CYCLOPS: return
  func.func @full_width_linear_transform(%ct: !ct_in) -> !ct_out {
    %diagonals = arith.constant dense<1.0> : tensor<3x4096xf64>
    %0 = kernel.linear_transform %ct, %diagonals {diagonal_indices = array<i64: 0, 1, 3>} : !ct_in, tensor<3x4096xf64> -> !ct_out
    return %0 : !ct_out
  }

  // The baby steps here are {1, 2} and the giant steps {0, 3}. Both progressions
  // are complete, but the minimum-key-switch path derives each baby step from
  // the unrotated input, which this transform does not use.
  // CHECK: func.func @linear_transform_no_zero_baby_step
  // CHECK: cheddar.linear_transform
  // CHECK-NOT: min_ks = true
  // CHECK: return
  func.func @linear_transform_no_zero_baby_step(%ct: !ct_in) -> !ct_out {
    %diagonals = arith.constant dense<1.0> : tensor<2x8xf64>
    %0 = kernel.linear_transform %ct, %diagonals <diagonal_indices = [1, 5]> : !ct_in, tensor<2x8xf64> -> !ct_out
    return %0 : !ct_out
  }
}
