#!/bin/bash
# usage: lower.sh Model [runtime]; lowers a corpus model to Cheddar EmitC and C++
m=$1; rt=${2:-cheddar}
src=~/sky_workdir/tmp_linear_kernel_proto/corpus/michiel_$m.mlir
fn=$(grep -o 'func.func @[A-Za-z0-9_]*' $src | head -1 | cut -d@ -f2)
out=~/chd/$m; mkdir -p $out
cd ~/sky_workdir
s=$(date +%s)
bazel run -c opt --noshow_progress --ui_event_filters=-info,-stdout,-stderr //tools:heir-opt -- \
  --annotate-module="backend=cheddar scheme=ckks" \
  --torch-linalg-to-ckks="min-slot-count=${SLOTS:-16384} $CKKS_OPTS" \
  --ext-const-output-dir=$out --ext-const-threshold=64 \
  --scheme-to-cheddar="entry-function=$fn runtime=$rt $([ "${DEBUG:-0}" = 1 ] && echo insert-debug-handler-calls=true)" \
  -o $out/cheddar.mlir $src > $out/opt1.log 2>&1
echo "== $m scheme-to-cheddar rc=$? $(( $(date +%s) - s ))s"; grep -a "error" $out/opt1.log | head -5 | cut -c1-400
[ -s $out/cheddar.mlir ] || exit 1
bazel run -c opt --noshow_progress --ui_event_filters=-info,-stdout,-stderr //tools:heir-opt -- --cheddar-to-emitc -o $out/emitc.mlir $out/cheddar.mlir > $out/opt2.log 2>&1
echo "== $m cheddar-to-emitc rc=$?"; grep -a "error" $out/opt2.log | head -5 | cut -c1-400
[ -s $out/emitc.mlir ] || exit 1
bazel run -c opt --noshow_progress --ui_event_filters=-info,-stdout,-stderr //tools:heir-translate -- --mlir-to-cpp -o $out/$fn.cc $out/emitc.mlir > $out/tr.log 2>&1
echo "== $m mlir-to-cpp rc=$?"; grep -a "error" $out/tr.log | head -5 | cut -c1-400
grep -n "^[a-zA-Z].*$fn__[a-z_0-9]*(" $out/$fn.cc | cut -c1-300 | head -20
