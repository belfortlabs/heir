#!/bin/bash
# Runs the lit tests of the debug fix, and by hand the Cyclops pipeline tests
# that lit skips because the cyclops-planner feature is not configured.
export PATH=$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$HOME/cyclops-planner-install:${LD_LIBRARY_PATH:-}
cd ~/sky_workdir
bazel test -c opt --noshow_progress //tests/Dialect/LWE/Transforms:all //tests/Pipelines/scheme_to_cheddar:all 2>&1 | grep -a "PASSED\|FAILED\|UNSUPPORTED\|Executed\|ERROR\|error:" | cut -c1-200
B="bazel run -c opt --noshow_progress --ui_event_filters=-info,-stdout,-stderr"
for t in split_debug_every_op split_debug split_debug_ckks; do
  f=tests/Pipelines/scheme_to_cheddar/$t.mlir
  pipeline=$(grep -o -- '--torch-linalg-to-ckks="[^"]*"\|--mlir-to-ckks="[^"]*"' $f | head -1 | sed 's/"//g')
  cheddar=$(grep -o -- '--scheme-to-cheddar="[^"]*"' $f | head -1 | sed 's/"//g')
  $B --run_under="env LD_LIBRARY_PATH=$LD_LIBRARY_PATH" //tools:heir-opt -- $PWD/$f --annotate-module="backend=cheddar scheme=ckks" \
    "$pipeline" "$cheddar" --cheddar-to-emitc --cheddar-emitc-entry-interface="runtime=cyclops" -o /tmp/$t.emitc.mlir 2> /tmp/$t.opt.log
  echo "$t heir-opt rc=$? ($pipeline | $cheddar)"; grep -a "rror" /tmp/$t.opt.log | head -3
  $B //tools:heir-translate -- --mlir-to-cpp --file-id=server_source -o /tmp/$t.server.cpp /tmp/$t.emitc.mlir 2> /tmp/$t.tr.log
  echo "$t heir-translate rc=$?"
  $B @llvm-project//llvm:FileCheck -- $PWD/$f --implicit-check-not=UserInterface --implicit-check-not=SecretKey < /tmp/$t.server.cpp
  echo "$t FileCheck rc=$?"
done
