#ifndef LIB_DIALECT_CHEDDAR_TRANSFORMS_FOLDBOOTSTRAPTARGETLEVEL_TD_
#define LIB_DIALECT_CHEDDAR_TRANSFORMS_FOLDBOOTSTRAPTARGETLEVEL_TD_

include "mlir/Pass/PassBase.td"

def CheddarFoldBootstrapTargetLevel
    : Pass<"cheddar-fold-bootstrap-target-level", "mlir::ModuleOp"> {
  let summary = "Fold a level reduction after a bootstrap into its target level.";

  let description = [{
    Bootstrap placement lowers a ciphertext below the bootstrap's output level
    by following the `ckks.bootstrap` with a `ckks.level_reduce`. When the
    parameter set comes from a Cyclops bootstrap family (the module carries
    `cheddar.parameter_family`), Cyclops can instead run a bootstrap that
    lands at the lower level directly, through the family's built-in profile
    for that level, which skips the levels the reduction would drop.

    This pass rewrites

    ```mlir
    %b = ckks.bootstrap %x : !ct14
    %r = ckks.level_reduce %b {levelToDrop = 4} : !ct14 -> !ct10
    ```

    into `%r = ckks.bootstrap %x {targetLevel = 10} : !ct10` when the
    bootstrap's only use is the reduction and the family lists the reduced
    level among its `outputLevels` (which are all below the level the
    family's own profile lands at). Other pairs are left as they are, and
    without the module attribute the pass changes nothing.

    A folded bootstrap runs on the lower profile, with that profile's message
    ratio, which the family's `outputLevels` match to the module's
    `cheddar.bootstrap_config`. When `log-message-ratio` overrides that ratio
    for the program's own bootstrap, the pass folds nothing, so that every
    bootstrap keeps the overriding ratio.
  }];

  let options = [
    Option<"logMessageRatio", "log-message-ratio", "int64_t", /*default=*/"-1",
           "The message ratio cheddar-configure-crypto-context gives the "
           "program's bootstrap, or -1 to keep the bootstrap config's">,
  ];

  let dependentDialects = [
    "mlir::heir::ckks::CKKSDialect",
  ];
}

#endif  // LIB_DIALECT_CHEDDAR_TRANSFORMS_FOLDBOOTSTRAPTARGETLEVEL_TD_
