#!/bin/bash
# usage: debug_stages.sh <model.mlir> <tag> "<torch-linalg-to-ckks options>" "<scheme-to-cheddar options>"
# Compile only: counts the debug calls that survive each stage of the Cyclops
# lowering. Output in ~/dbgstages/<tag>.
src=$1; tag=$2; ckks=$3; ched=$4
fn=$(grep -o 'func.func @[A-Za-z0-9_]*' $src | head -1 | cut -d@ -f2)
out=~/dbgstages/$tag; rm -rf $out; mkdir -p $out/data
export PATH=$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$HOME/cyclops-planner-install:${LD_LIBRARY_PATH:-}
cd ~/sky_workdir
B="bazel run -c opt --noshow_progress --ui_event_filters=-info,-stdout,-stderr"
count() { # file, label
  printf '%-22s validate=%s debug_calls=%s debug_decls=%s per_function=[%s]\n' "$2" \
    "$(grep -c 'debug.validate' $1)" "$(grep -c 'call @__heir_debug\|emitCheckpoint' $1)" \
    "$(grep -c 'func.func private @__heir_debug' $1)" \
    "$(awk '/func.func|emitc.func/{f=$0; sub(/\(.*/,"",f); sub(/.*@/,"",f)} /call @__heir_debug|emitCheckpoint/{c[f]++} END{for(k in c) printf "%s:%d ", k, c[k]}' $1)"
}
echo "== $tag entry=$fn ckks=\"$ckks\" cheddar=\"$ched\""
$B --run_under="env LD_LIBRARY_PATH=$LD_LIBRARY_PATH" //tools:heir-opt -- \
  --annotate-module="backend=cheddar scheme=ckks" \
  --torch-linalg-to-ckks="min-slot-count=${SLOTS:-16384} greedy-bootstrap-waterline=1 $ckks" \
  -o $out/ckks.mlir $src > $out/opt0.log 2>&1
echo "ckks rc=$?"; grep -a "rror" $out/opt0.log | head -3 | cut -c1-300
[ -s $out/ckks.mlir ] || exit 1
count $out/ckks.mlir torch-linalg-to-ckks
$B --run_under="env LD_LIBRARY_PATH=$LD_LIBRARY_PATH" //tools:heir-opt -- \
  --ext-const-output-dir=$out/data --ext-const-runtime-load-dir=data --ext-const-threshold=64 \
  --scheme-to-cheddar="entry-function=$fn runtime=cyclops $ched" \
  -o $out/cheddar.mlir $out/ckks.mlir > $out/opt1.log 2>&1
echo "cheddar rc=$?"; grep -a "rror" $out/opt1.log | head -3 | cut -c1-300
[ -s $out/cheddar.mlir ] || exit 1
count $out/cheddar.mlir scheme-to-cheddar
$B //tools:heir-opt -- --cheddar-to-emitc -o $out/emitc0.mlir $out/cheddar.mlir > $out/opt2a.log 2>&1
echo "emitc rc=$?"; grep -a "rror" $out/opt2a.log | head -3 | cut -c1-300
[ -s $out/emitc0.mlir ] && count $out/emitc0.mlir cheddar-to-emitc
$B //tools:heir-opt -- --cheddar-to-emitc --cheddar-emitc-entry-interface=entry-function=$fn -o $out/emitc.mlir $out/cheddar.mlir > $out/opt2.log 2>&1
echo "entry-interface rc=$?"; grep -a "rror" $out/opt2.log | head -3 | cut -c1-300
[ -s $out/emitc.mlir ] || exit 1
count $out/emitc.mlir entry-interface
for side in client server; do for kind in header source; do
  ext=h; [ $kind = source ] && ext=cpp
  $B //tools:heir-translate -- --mlir-to-cpp --file-id=${side}_$kind -o $out/${fn}_$side.$ext $out/emitc.mlir >> $out/tr.log 2>&1 || echo "translate $side $kind failed"
done; done
for f in $out/${fn}_client.cpp $out/${fn}_server.cpp; do
  echo "$(basename $f): emitCheckpoint=$(grep -c emitCheckpoint $f) DebugSink=$(grep -c DebugSink $f)"
done
grep -n "Evaluate\|DebugSink" $out/${fn}_server.h | cut -c1-220
