#!/bin/bash
# usage: ckks_ir.sh <dir> [variant]   Writes the CKKS-level IR that
# scheme-to-cheddar receives to ~/wrong/<dir>/ckks_<variant>.mlir.
m=$1; v=${2:-model}
W=~/wrong/$m
export PATH=$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$HOME/cyclops-planner-install:${LD_LIBRARY_PATH:-}
cd ~/sky_workdir
mkdir -p $W/ckks_data
bazel run -c opt --noshow_progress --ui_event_filters=-info,-stdout,-stderr \
  --run_under="env LD_LIBRARY_PATH=$LD_LIBRARY_PATH" //tools:heir-opt -- \
  --annotate-module="backend=cheddar scheme=ckks" \
  --torch-linalg-to-ckks="min-slot-count=${SLOTS:-16384} greedy-bootstrap-waterline=1 ${CKKS_OPTS:-enable-split-preprocessing=true}" \
  --ext-const-output-dir=$W/ckks_data --ext-const-runtime-load-dir=data --ext-const-threshold=64 \
  -o $W/ckks_$v.mlir $W/$v.mlir > $W/ckks_$v.log 2>&1
echo "== $m/$v rc=$?"
grep -a "ckks.rotate\|ckks.bootstrap" $W/ckks_$v.mlir | head -${HEAD:-6} | cut -c1-500
grep -ao "^![A-Za-z0-9_]* = .*" $W/ckks_$v.mlir | grep -a "ct\|ring\|rlwe" | head -12 | cut -c1-400
