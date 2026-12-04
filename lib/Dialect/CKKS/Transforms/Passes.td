#ifndef LIB_DIALECT_CKKS_TRANSFORMS_PASSES_TD_
#define LIB_DIALECT_CKKS_TRANSFORMS_PASSES_TD_

include "mlir/Pass/PassBase.td"

def DecomposeRelinearize : Pass<"ckks-decompose-relinearize"> {
  let summary = "Decomposes ckks:relinearize into ckks:keyswitchinner and addition";
  let description = [{
  (* example filepath=tests/Dialect/CKKS/Transforms/decompose_relinearize.mlir *)
  }];
  let dependentDialects = ["mlir::heir::ckks::CKKSDialect"];
}

def CKKSToLWE : Pass<"ckks-to-lwe"> {
  let summary = "Lower `ckks` to `lwe` dialect.";

  let description = [{
    This pass lowers the `ckks` dialect to `lwe` dialect.
    Note that some scheme specific ops (e.g., rescale) that
    have no direct analogue in the `lwe` dialect are left unchanged.
    TODO (#1193): support both "common" and "full" lwe lowering
  }];

  let dependentDialects = [
    "mlir::heir::ckks::CKKSDialect",
    "mlir::heir::lwe::LWEDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def OutputRingSwitch : Pass<"ckks-output-ring-switch", "::mlir::ModuleOp"> {
  let summary = "Return entry results in the smallest ring their layout allows.";

  let description = [{
    Shrinks the ciphertexts an entry function returns, so the client downloads
    less. For each entry result that has a `client.decrypt` helper, the pass
    reads the result's `tensor_ext.original_type` layout and finds the
    smallest power-of-two period `T` with which the layout repeats across the
    `L` slots the client decodes. A ring of degree `M = N / 2^k` holds `M / 2`
    slots, and `ckks.ring_switch` averages the input's slots `M / 2` apart,
    which leaves a layout of period `T <= M / 2` intact.

    The result is first reduced to level 0 and then switched to the smallest
    degree `M` that

    * is at least `2 * T`,
    * is at least `N / 16` (one key switch spans at most a factor of 16),
    * keeps `log2(q_0 * P)` within the 128-bit RLWE security bound for `M`,
      since the switching key lives in the smaller ring, and
    * is at least `2^min-log-degree`.

    Results whose smallest such ring is not smaller than `N` are left
    unchanged. The decrypt helper's types move to the smaller ring with the
    result.

    Run this after `secret-to-ckks`. Only the Cheddar backend with the Cyclops
    runtime lowers `ckks.ring_switch`.
  }];

  let options = [
    Option<"minLogDegree", "min-log-degree", "int64_t", /*default=*/"0",
           "Never switch to a ring of degree below 2^min-log-degree">,
  ];

  let dependentDialects = [
    "mlir::heir::ckks::CKKSDialect",
    "mlir::heir::lwe::LWEDialect",
  ];
}

#endif  // LIB_DIALECT_CKKS_TRANSFORMS_PASSES_TD_
