#ifndef LIB_DIALECT_KERNEL_TRANSFORMS_PASSES_TD_
#define LIB_DIALECT_KERNEL_TRANSFORMS_PASSES_TD_

include "mlir/Pass/PassBase.td"

def PrepareLinearTransforms : Pass<"prepare-linear-transforms", "ModuleOp"> {
  let summary = "Split kernel.linear_transform into prepare and apply";
  let description = [{
    Splits each `kernel.linear_transform` into a
    `kernel.prepare_linear_transform` of its diagonals and a
    `kernel.apply_linear_transform` of the resulting prepared transform, when
    the module's target declares `has_prepared_linear_transform`.

    Preparing a transform (row gathers, float conversion, plaintext encoding)
    is pure cleartext work that today runs inside the hot function on every
    inference; only the application needs the ciphertext. The prepare op
    implements PlaintextEncodeOpInterface, so a later split-preprocessing pass
    hoists it into the `__preprocessing` helper with no backend-specific
    machinery, and an inference pays only for the application.

    The prepared type records the level, slot count, and BSGS split baked into
    the encoded diagonals, taken here from the consuming ciphertext's type.
    Backends currently read these off the ciphertext at runtime, where a
    mismatch silently evaluates a wrongly-scaled transform; carrying them in
    the type makes a mismatch a verifier error instead.

    The pass runs after the scheme lowering has materialized ciphertext types
    (which carry the modulus chain the level is read from) and must run before
    split-preprocessing. A `kernel.linear_transform` whose input type does not
    determine a level is left untouched, as is every op when the target does
    not declare support, so `kernel.linear_transform` remains valid sugar for
    backends that lower it directly.
  }];
  let dependentDialects = [
    "mlir::heir::ckks::CKKSDialect",
    "mlir::heir::kernel::KernelDialect",
    "mlir::heir::lwe::LWEDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def PrepareMaxPools : Pass<"prepare-max-pools", "ModuleOp"> {
  let summary = "Split kernel.max_pool into prepare and apply";
  let description = [{
    Splits each `kernel.max_pool` into a `kernel.prepare_max_pool` and a
    `kernel.apply_max_pool` of the prepared pool, when the module's target
    declares `has_kernel_max_pool` and the scheme is CKKS.

    For Cyclops, the preparation constructs and compiles a `MaxPool<word>`,
    which encodes its selection matrices. This work does not depend on the
    input. The prepare op implements PlaintextEncodeOpInterface, so a later
    split-preprocessing pass moves it into the `__preprocessing` helper, and
    an inference only applies the prepared pool.

    The prepared type records the input level and the level drop, from the
    LWE types of the pool. The pass checks them against the pool's level
    model, which the Cheddar target attaches from the Cyclops planner. The
    pass runs after the CKKS level analysis, which gives the LWE types their
    modulus chains, and before split-preprocessing. The Cheddar lowering
    accepts only the prepared form.
  }];
  let dependentDialects = [
    "mlir::heir::kernel::KernelDialect"
  ];
}

#endif  // LIB_DIALECT_KERNEL_TRANSFORMS_PASSES_TD_
