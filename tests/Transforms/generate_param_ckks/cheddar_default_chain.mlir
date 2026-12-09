// RUN: heir-opt --generate-param-ckks="min-slot-count=1024" %s | FileCheck %s
// RUN: not heir-opt --generate-param-ckks="min-slot-count=1024 scaling-mod-bits=45" %s 2>&1 | FileCheck %s --check-prefix=SCALE

// A Cheddar backend module with no parameter file gets the built-in Cyclops
// chain: 32-bit words, a 35-bit scale, and the smallest ring of the set that
// holds the slots and levels the program needs.

// CHECK: module attributes {
// CHECK-SAME: backend.cheddar, cheddar.parameter_set = #cheddar.parameter_set<logN = 13, logScale = 35
// CHECK-SAME: levelConfig = [0, 2, 2, 1, 4, 0]
// CHECK-SAME: wordBits = 32
// CHECK-SAME: defaultEncryptionLevel = 2
// CHECK-SAME: ckks.schemeParam = #ckks.scheme_param<logN = 13
// CHECK-SAME: logDefaultScale = 35
// CHECK-SAME: mgmt.top_level = 2 : i64
// CHECK-SAME: scheme.actual_slot_count = 4096 : i64

// SCALE: scaling-mod-bits=45 conflicts with the 35-bit scale of the built-in Cyclops parameter set
module attributes {backend.cheddar, scheme.ckks} {
  func.func @square_twice(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 2>}) -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %0 = secret.generic(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 2>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 2>}} {
    ^body(%input0: f32):
      %1 = arith.mulf %input0, %input0 {mgmt.mgmt = #mgmt.mgmt<level = 2>} : f32
      %2 = mgmt.relinearize %1 {mgmt.mgmt = #mgmt.mgmt<level = 2>} : f32
      %3 = mgmt.modreduce %2 {mgmt.mgmt = #mgmt.mgmt<level = 1>} : f32
      %4 = arith.mulf %3, %3 {mgmt.mgmt = #mgmt.mgmt<level = 1>} : f32
      %5 = mgmt.relinearize %4 {mgmt.mgmt = #mgmt.mgmt<level = 1>} : f32
      %6 = mgmt.modreduce %5 {mgmt.mgmt = #mgmt.mgmt<level = 0>} : f32
      secret.yield %6 : f32
    } -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %0 : !secret.secret<f32>
  }
}
