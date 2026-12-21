// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=1024 cheddar-parameter-file=%S/../../Parameters/cyclops/bootparam_35bit_14lvl.json" %s | FileCheck %s --check-prefix=DEFAULT
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=1024 input-range=4 cheddar-parameter-file=%S/../../Parameters/cyclops/bootparam_35bit_14lvl.json" %s | FileCheck %s --check-prefix=FOUR
// RUN: not heir-opt --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=1024 input-range=0 cheddar-parameter-file=%S/../../Parameters/cyclops/bootparam_35bit_14lvl.json" %s 2>&1 | FileCheck %s --check-prefix=ZERO

// mlir-to-ckks sends input-range to generate-param-ckks, whose range analysis
// records the bound of each entry result as ckks.log_range. With inputs in
// [-1, 1], the square is in [0, 1] (log2 bound 0). With inputs in [-4, 4],
// it is in [0, 16] (log2 bound 4). A bound below 1 is an error.

// DEFAULT: func.func @square(
// DEFAULT-SAME: -> (tensor<1x!ct_L0> {ckks.log_range = 0.000000e+00 : f64

// FOUR: func.func @square(
// FOUR-SAME: -> (tensor<1x!ct_L0> {ckks.log_range = 4.000000e+00 : f64

// ZERO: error: input-range must be at least 1, but is 0

func.func @square(%input: tensor<1024xf32> {secret.secret}) -> tensor<1024xf32> {
  %0 = arith.mulf %input, %input : tensor<1024xf32>
  return %0 : tensor<1024xf32>
}
