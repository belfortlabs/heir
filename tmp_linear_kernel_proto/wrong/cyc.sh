#!/bin/bash
# usage: cyc.sh <dir> [variant] [row]   e2e_cyclops/run.sh for
# ~/wrong/<dir>/<variant>.mlir: lowers it for the Cyclops runtime, builds the
# runners and runs input row <row> (default 0) of ~/wrong/<dir>/input.txt on
# the GPU, comparing with the same row of ref.txt. CKKS_OPTS as in run.sh.
# DEBUG=1 inserts a debug call after every operation and prints the values the
# client decrypted at each (DEBUG_WIDTH characters of each line).
# FOLD_ROT=<slots> reduces every rotation distance modulo <slots> (fold_rot.py).
m=$1; v=${2:-model}; row=${3:-0}
E=~/sky_workdir/tmp_linear_kernel_proto/e2e_cyclops
W=~/wrong/$m; src=$W/$v.mlir
fn=$(grep -o 'func.func @[A-Za-z0-9_]*' $src | head -1 | cut -d@ -f2)
out=$W/cyc_$v; rm -rf $out; mkdir -p $out/data
export PATH=$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$HOME/cyclops-planner-install:${LD_LIBRARY_PATH:-}
cd ~/sky_workdir
B="bazel run -c opt --noshow_progress --ui_event_filters=-info,-stdout,-stderr"
s=$(date +%s)
$B --run_under="env LD_LIBRARY_PATH=$LD_LIBRARY_PATH" //tools:heir-opt -- \
  --annotate-module="backend=cheddar scheme=ckks" \
  --torch-linalg-to-ckks="min-slot-count=${SLOTS:-16384} greedy-bootstrap-waterline=1 ${CKKS_OPTS:-enable-split-preprocessing=true}" \
  --ext-const-output-dir=$out/data --ext-const-runtime-load-dir=data --ext-const-threshold=64 \
  --scheme-to-cheddar="entry-function=$fn runtime=cyclops $([ "${DEBUG:-0}" = 1 ] && echo insert-debug-handler-calls=true)" \
  -o $out/cheddar.mlir $src > $out/opt1.log 2>&1
echo "== $m/$v scheme-to-cheddar rc=$? $(( $(date +%s) - s ))s"; grep -a "error" $out/opt1.log | head -5 | cut -c1-400
[ -s $out/cheddar.mlir ] || exit 1
[ -n "${FOLD_ROT:-}" ] && python3 $(dirname $0)/fold_rot.py $out/cheddar.mlir $FOLD_ROT
$B //tools:heir-opt -- --cheddar-to-emitc --cheddar-emitc-entry-interface=entry-function=$fn -o $out/emitc.mlir $out/cheddar.mlir > $out/opt2.log 2>&1
echo "== $m/$v cheddar-to-emitc rc=$?"; grep -a "error" $out/opt2.log | head -5 | cut -c1-400
[ -s $out/emitc.mlir ] || exit 1
for side in client server; do
  $B //tools:heir-translate -- --mlir-to-cpp --file-id=${side}_header -o $out/${fn}_$side.h $out/emitc.mlir >> $out/tr.log 2>&1 &&
  $B //tools:heir-translate -- --mlir-to-cpp --file-id=${side}_source -o $out/${fn}_$side.cpp $out/emitc.mlir >> $out/tr.log 2>&1 ||
    { echo "== $m/$v mlir-to-cpp failed"; grep -a "error" $out/tr.log | head -5 | cut -c1-400; exit 1; }
done
sed -n "$((row + 1))p" $W/input.txt > $out/input.txt
sed -n "$((row + 1))p" $W/ref.txt > $out/expected.txt
python3 -c "
import struct, sys
v = [float(x) for x in open(sys.argv[1]).read().split()]
open(sys.argv[2], 'wb').write(struct.pack('<%dd' % len(v), *v))" $out/input.txt $out/data/input_0_arg0.bin

ns=$(echo "$fn" | sed 's/[^A-Za-z0-9]/_/g')
cache=~/cyc_build
s=$(date +%s)
for side in client server; do
  cxx=$(which clang++); cc=$(which clang); extra=""
  if [ $side = server ]; then
    extra="-DMEDUSA_CYCLOPS_SERVER=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-native} -DCMAKE_CUDA_HOST_COMPILER=$cxx -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc"
  fi
  cmake -S ~/medusa-runner/src/cyclops_runner -B $cache/$side -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=$cxx -DCMAKE_C_COMPILER=$cc \
    -DCYCLOPS_SOURCE_DIR=$HOME/cyclops-src -DHEIR_RUNTIME_DIR=$HOME/sky_workdir/include \
    -DHEIR_GENERATED_DIR=$out -DHEIR_ENTRY=$fn -DHEIR_NAMESPACE=$ns $extra > $out/cmake_$side.log 2>&1 &&
  cmake --build $cache/$side --target runner --parallel 32 >> $out/cmake_$side.log 2>&1 ||
    { echo "== $m/$v $side build failed"; grep -a "error\|Error" $out/cmake_$side.log | head -8 | cut -c1-400; exit 1; }
done
echo "== $m/$v build rc=0 $(( $(date +%s) - s ))s"
s=$(date +%s)
RUNNER_DEBUG=${DEBUG:-0} python3 $E/relay.py $out $fn $out/expected.txt 2>&1 | sed "s|^|== $m/$v |"
rc=${PIPESTATUS[0]}
echo "== $m/$v rc=$rc wall=$(( $(date +%s) - s ))s"
[ $rc -eq 0 ] || for side in server client; do echo "-- $side stderr"; tail -6 $out/${side}_stderr.log | cut -c1-300; done
if [ "${DEBUG:-0}" = 1 ]; then
  echo "== $m/$v checkpoints decrypted by the client: $(grep -ac __HEIR_DEBUG__ $out/client_stderr.log)"
  grep -a __HEIR_DEBUG__ $out/client_stderr.log | cut -c1-${DEBUG_WIDTH:-260} | sed "s|^|== |"
fi
