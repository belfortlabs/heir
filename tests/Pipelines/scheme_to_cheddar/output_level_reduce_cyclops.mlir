// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=8192 greedy-level-budget=15 greedy-bootstrap-waterline=1 cheddar-parameter-file=%S/../../Parameters/cyclops/bootparam_35bit_14lvl.json" --scheme-to-cheddar="entry-function=bootstrap runtime=cyclops output-level-reduce=true" %s | FileCheck %s
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=8192 greedy-level-budget=15 greedy-bootstrap-waterline=1 cheddar-parameter-file=%S/../../Parameters/cyclops/bootparam_35bit_14lvl.json" --scheme-to-cheddar="entry-function=bootstrap runtime=cyclops" %s | FileCheck %s --check-prefix=OFF
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=8192 greedy-level-budget=15 greedy-bootstrap-waterline=1 input-range=2 cheddar-parameter-file=%S/../../Parameters/cyclops/bootparam_35bit_14lvl.json" --scheme-to-cheddar="entry-function=bootstrap runtime=cyclops output-level-reduce=true" %s | FileCheck %s --check-prefix=RANGE
// REQUIRES: cyclops-planner

// A bootstrapping program on the 32-bit chain: its result is at level 11, two
// multiplications after the bootstrap. Its cleartext stays in [-1, 1], so
// with output-level-reduce=true the server reduces it to level 0 before it
// returns it. The real level-0 modulus of the file (49.8 bits) holds the
// 0 + 35 + 2 bits it needs.

// CHECK: func.func @bootstrap(
// CHECK: cheddar.boot
// CHECK: %[[REDUCED:.*]] = cheddar.level_down %{{.*}} {targetLevel = 0 : i64}
// CHECK-NEXT: tensor.empty
// CHECK-NEXT: tensor.insert_slice %[[REDUCED]]
// CHECK-NEXT: return

// By default the pass does not run, and the result leaves at level 11.
// OFF: func.func @bootstrap(
// OFF-NOT: targetLevel = 0
// OFF: return

// With input-range=2, the inputs are in [-2, 2], so the result can reach
// 2^65537. No level holds that, and the result leaves at level 11.
// RANGE: func.func @bootstrap(
// RANGE-NOT: targetLevel = 0
// RANGE: return

func.func @bootstrap(%input: tensor<1024xf32> {secret.secret})
    -> tensor<1024xf32> {
  %0 = arith.mulf %input, %input : tensor<1024xf32>
  %1 = arith.mulf %0, %0 : tensor<1024xf32>
  %2 = arith.mulf %1, %1 : tensor<1024xf32>
  %3 = arith.mulf %2, %2 : tensor<1024xf32>
  %4 = arith.mulf %3, %3 : tensor<1024xf32>
  %5 = arith.mulf %4, %4 : tensor<1024xf32>
  %6 = arith.mulf %5, %5 : tensor<1024xf32>
  %7 = arith.mulf %6, %6 : tensor<1024xf32>
  %8 = arith.mulf %7, %7 : tensor<1024xf32>
  %9 = arith.mulf %8, %8 : tensor<1024xf32>
  %10 = arith.mulf %9, %9 : tensor<1024xf32>
  %11 = arith.mulf %10, %10 : tensor<1024xf32>
  %12 = arith.mulf %11, %11 : tensor<1024xf32>
  %13 = arith.mulf %12, %12 : tensor<1024xf32>
  %14 = arith.mulf %13, %13 : tensor<1024xf32>
  %15 = arith.mulf %14, %14 : tensor<1024xf32>
  %result = arith.mulf %15, %input : tensor<1024xf32>
  return %result : tensor<1024xf32>
}
