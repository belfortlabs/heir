// RUN: heir-opt --mlir-print-local-scope --lwe-add-debug-port=insert-debug-after-every-op=true %s | FileCheck %s

// The result of an insertion into a ciphertext tensor is not reported: the
// tensor may be partly filled, and the inserted value is reported by the op
// that produced it.

!Z1095233372161_i64_ = !mod_arith.int<1095233372161 : i64>
!Z65537_i64_ = !mod_arith.int<65537 : i64>
!rns_L0_ = !rns.rns<!Z1095233372161_i64_>
#ring_rns_L0_1_x32_ = #polynomial.ring<coefficientType = !rns_L0_, polynomialModulus = <1 + x**32>>
#full_crt_packing_encoding = #lwe.full_crt_packing_encoding<scaling_factor = 0>
#key = #lwe.key<>
#modulus_chain_L5_C0_ = #lwe.modulus_chain<elements = <1095233372161 : i64, 1032955396097 : i64, 1005037682689 : i64, 998595133441 : i64, 972824936449 : i64, 959939837953 : i64>, current = 0>
#ciphertext_space_L0_ = #lwe.ciphertext_space<ring = #ring_rns_L0_1_x32_, encryption_type = lsb>
!ty = !lwe.lwe_ciphertext<encoding = #full_crt_packing_encoding, ciphertext_space = #ciphertext_space_L0_, key = #key, modulus_chain = #modulus_chain_L5_C0_>

// CHECK: func.func @fill
// CHECK: bgv.add
// CHECK-NEXT: call @__heir_debug
// CHECK-NEXT: tensor.insert
// CHECK-NOT: call @__heir_debug
// CHECK: return
func.func @fill(%arg0: !ty) -> tensor<4x!ty> {
  %c1 = arith.constant 1 : index
  %empty = tensor.empty() : tensor<4x!ty>
  %0 = bgv.add %arg0, %arg0 : (!ty, !ty) -> !ty
  %1 = tensor.insert %0 into %empty[%c1] : tensor<4x!ty>
  return %1 : tensor<4x!ty>
}
