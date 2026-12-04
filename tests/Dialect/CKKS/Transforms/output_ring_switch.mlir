// RUN: heir-opt --mlir-print-local-scope --split-input-file --secret-to-ckks --ckks-output-ring-switch %s | FileCheck %s

// Ten logits repeating every 16 slots in 1024 decoded slots, N = 2^15. The
// period allows a ring of degree 32, one switch allows 2^15 / 16 = 2048, and
// log2(q0 * P) ~ 112 bits needs 8192 for 128-bit security, so the result
// leaves in the 8192 ring at level 0.

#layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : i0 = 0 and ct = 0 and (-i1 + slot) mod 16 = 0 and 0 <= i1 <= 9 and 0 <= slot <= 1023 }">
#original_type = #tensor_ext.original_type<originalType = tensor<1x10xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193, 35184373006337, 35184373989377, 35184376545281, 35184377331713, 35184378511361, 35184378707969], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK: module attributes {{.*}}scheme.output_rings = {logits = array<i64: 13>}
  // CHECK: func.func public @logits(
  // CHECK-SAME: -> (tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**8192{{.*}}current = 0>>
  // CHECK: %[[REDUCED:.*]] = ckks.level_reduce %{{.*}} {levelToDrop = 7 : i64}
  // CHECK: %[[SWITCHED:.*]] = ckks.ring_switch %[[REDUCED]]
  // CHECK: return %[[SWITCHED]]
  func.func public @logits(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>, tensor_ext.original_type = #original_type}) {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  // CHECK: func.func @logits__decrypt__result0
  // CHECK-SAME: %{{.*}}: tensor<1x!lwe.lwe_ciphertext<{{.*}}1 + x**8192{{.*}}current = 0>>
  // CHECK: lwe.rlwe_decrypt
  // CHECK-SAME: 1 + x**8192
  // CHECK: lwe.rlwe_decode
  func.func @logits__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 7, scale = 45>}) -> tensor<1x10xf32> attributes {heir.interface = {func_name = "logits", index = 0 : i64, roles = ["client.decrypt"]}} {
    %c1024 = arith.constant 1024 : index
    %c16 = arith.constant 16 : index
    %c6 = arith.constant 6 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<1x10xf32>
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    %1 = scf.for %arg1 = %c0 to %c1024 step %c1 iter_args(%arg2 = %cst) -> (tensor<1x10xf32>) {
      %2 = arith.addi %arg1, %c6 : index
      %3 = arith.remsi %2, %c16 : index
      %4 = arith.cmpi sge, %3, %c6 : index
      %5 = scf.if %4 -> (tensor<1x10xf32>) {
        %6 = arith.remsi %arg1, %c16 : index
        %extracted = tensor.extract %0[%c0, %arg1] : tensor<1x1024xf32>
        %inserted = tensor.insert %extracted into %arg2[%c0, %6] : tensor<1x10xf32>
        scf.yield %inserted : tensor<1x10xf32>
      } else {
        scf.yield %arg2 : tensor<1x10xf32>
      }
      scf.yield %5 : tensor<1x10xf32>
    }
    return %1 : tensor<1x10xf32>
  }
}

// -----

// A dense layout of 16384 values in all 16384 slots of N = 2^15 has no period
// shorter than the slot count, so no smaller ring holds it.

#layout = #tensor_ext.layout<"{ [i0] -> [ct, slot] : ct = 0 and slot = i0 and 0 <= i0 <= 16383 }">
#original_type = #tensor_ext.original_type<originalType = tensor<16384xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK-NOT: scheme.output_rings
  // CHECK: func.func public @dense(
  // CHECK-NOT: ckks.ring_switch
  // CHECK: return
  func.func public @dense(%arg0: !secret.secret<tensor<1x16384xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x16384xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) {
    return %arg0 : !secret.secret<tensor<1x16384xf32>>
  }
  func.func @dense__decrypt__result0(%arg0: !secret.secret<tensor<1x16384xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x16384xf32> attributes {heir.interface = {func_name = "dense", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x16384xf32>> -> tensor<1x16384xf32>
    return %0 : tensor<1x16384xf32>
  }
}

// -----

// A strided layout is not periodic below the full slot count; it still fits
// a ring whose M / 2 slots cover all 1024 decoded slots, since sparse
// encoding repeats them.

#layout = #tensor_ext.layout<"{ [i0] -> [ct, slot] : ct = 0 and 0 <= i0 <= 3 and slot = 2 * i0 }">
#original_type = #tensor_ext.original_type<originalType = tensor<4xf32>, layout = #layout>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 15, Q = [36028797019488257, 35184372744193], P = [36028797020209153], logDefaultScale = 45>, scheme.ckks} {
  // CHECK: module attributes {{.*}}scheme.output_rings = {shifted = array<i64: 13>}
  // CHECK: func.func public @shifted(
  // CHECK: ckks.ring_switch
  // CHECK-SAME: 1 + x**8192
  func.func public @shifted(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) -> (!secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>, tensor_ext.original_type = #original_type}) {
    return %arg0 : !secret.secret<tensor<1x1024xf32>>
  }
  func.func @shifted__decrypt__result0(%arg0: !secret.secret<tensor<1x1024xf32>> {mgmt.mgmt = #mgmt.mgmt<level = 1, scale = 45>}) -> tensor<1x1024xf32> attributes {heir.interface = {func_name = "shifted", index = 0 : i64, roles = ["client.decrypt"]}} {
    %0 = secret.reveal %arg0 : !secret.secret<tensor<1x1024xf32>> -> tensor<1x1024xf32>
    return %0 : tensor<1x1024xf32>
  }
}
