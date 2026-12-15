# Cyclops bootstraps to lower levels: end-to-end test

`two_levels.mlir` drops two inputs to level 0 and bootstraps them on the `14lvl`
profile of `tests/Parameters/cyclops/param_35.json`, a Cyclops bootstrap family.
One result is level-reduced to 4 and the other to 9. Both levels have a profile
in the family (`4lvl`, `9lvl`), so HEIR folds each level reduction into its
bootstrap: the generated server calls
`BootContext::GetOutputLevelProfile(L)->Boot`, and the generated client prepares
the keys of each profile as a bootstrap plan.

The model gives its management explicitly and is compiled with
`enable-arithmetization=false`, because greedy management bootstraps to the top
of the chain.

The server checks that its two results are at levels 4 and 9. The client
decrypts them and compares them with the inputs, uniform values in \[-1, 1\],
with a tolerance of 1e-3.

## Requirements

The same as `../max_pool/README.md`: a CUDA GPU for the server, Cyclops main at
6caea7b8 or later, CMake 3.30 or later, Ninja, Clang with a C++20 standard
library, and libtommath.

## Run

```sh
bazel build //tools:heir-opt //tools:heir-translate
tests/Examples/cyclops/bootstrap_target_level/run_bootstrap_target_level_e2e.sh \
  /path/to/cyclops bazel-bin/tools /path/with/space/heir-bootstrap-target-level
```

<!-- mdformat global-off -->
