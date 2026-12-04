#!/bin/bash
# usage: debug_run.sh <model.mlir> <tag>; run.sh for a debug build: lowers the
# model for the Cyclops runtime with debug calls, builds medusa's client and
# server runners and runs them in debug mode on a random input. Prints the
# checkpoints the client decrypted. CKKS_OPTS and CHEDDAR_OPTS are further
# torch-linalg-to-ckks and scheme-to-cheddar options; the defaults ask
# scheme-to-cheddar for a debug call after every operation.
# CYC_OUT is the output root (default ~/cyc). CUDA_ARCH names the GPU architecture (e.g. 120) when the build runs in a job
# that cannot see the GPU. Needs setup.sh to have run, and medusa's runner sources in ~/medusa-runner/src
# (cyclops_runner/ and cheddar_runner/cheddar_runner.h).
src=$1; m=$2
E=~/sky_workdir/tmp_linear_kernel_proto/e2e_cyclops
fn=$(grep -o 'func.func @[A-Za-z0-9_]*' $src | head -1 | cut -d@ -f2)
out=${CYC_OUT:-$HOME/cyc}/$m; rm -rf $out; mkdir -p $out/data
export PATH=$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$HOME/cyclops-planner-install:${LD_LIBRARY_PATH:-}
cd ~/sky_workdir
B="bazel run -c opt --noshow_progress --ui_event_filters=-info,-stdout,-stderr"
s=$(date +%s)
$B --run_under="env LD_LIBRARY_PATH=$LD_LIBRARY_PATH" //tools:heir-opt -- \
  --annotate-module="backend=cheddar scheme=ckks" \
  --torch-linalg-to-ckks="min-slot-count=${SLOTS:-16384} greedy-bootstrap-waterline=1 ${CKKS_OPTS:-enable-split-preprocessing=true}" \
  --ext-const-output-dir=$out/data --ext-const-runtime-load-dir=data --ext-const-threshold=64 \
  --scheme-to-cheddar="entry-function=$fn runtime=cyclops ${CHEDDAR_OPTS-insert-debug-handler-calls=true}" \
  -o $out/cheddar.mlir $src > $out/opt1.log 2>&1
echo "== $m scheme-to-cheddar rc=$? $(( $(date +%s) - s ))s"; grep -a "error" $out/opt1.log | head -5 | cut -c1-400
[ -s $out/cheddar.mlir ] || exit 1
$B //tools:heir-opt -- --cheddar-to-emitc --cheddar-emitc-entry-interface=entry-function=$fn -o $out/emitc.mlir $out/cheddar.mlir > $out/opt2.log 2>&1
echo "== $m cheddar-to-emitc rc=$?"; grep -a "error" $out/opt2.log | head -5 | cut -c1-400
[ -s $out/emitc.mlir ] || exit 1
for side in client server; do
  $B //tools:heir-translate -- --mlir-to-cpp --file-id=${side}_header -o $out/${fn}_$side.h $out/emitc.mlir >> $out/tr.log 2>&1 &&
  $B //tools:heir-translate -- --mlir-to-cpp --file-id=${side}_source -o $out/${fn}_$side.cpp $out/emitc.mlir >> $out/tr.log 2>&1 ||
    { echo "== $m mlir-to-cpp failed"; grep -a "error" $out/tr.log | head -5 | cut -c1-400; exit 1; }
done
echo "== $m mlir-to-cpp rc=0"
# A random input of the entry's shape, as little-endian float64.
python3 -c "
import random, re, struct, sys
shape = re.search(r'func.func @\\w+\\(%\\w+: tensor<([0-9x]+)xf32>', open(sys.argv[1]).read()).group(1)
n = 1
for d in shape.split('x'): n *= int(d)
random.seed(0)
open(sys.argv[2], 'wb').write(struct.pack('<%dd' % n, *[random.uniform(0, 1) for _ in range(n)]))" $src $out/data/input_0_arg0.bin || exit 1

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
    { echo "== $m $side build failed"; grep -a "error\|Error" $out/cmake_$side.log | head -8 | cut -c1-400; exit 1; }
done
echo "== $m build rc=0 $(( $(date +%s) - s ))s"
[ "${BUILD_ONLY:-0}" = 1 ] && exit 0

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > $out/gpu_mem.log 2>/dev/null & smi=$!
s=$(date +%s)
RUNNER_DEBUG=1 python3 $E/relay.py $out $fn /dev/null
rc=$?
kill $smi 2>/dev/null
echo "== $m rc=$rc wall=$(( $(date +%s) - s ))s gpu_mem_peak=$(sort -n $out/gpu_mem.log | tail -1)MiB"
echo "== $m checkpoints in generated server: $(grep -c emitCheckpoint $out/${fn}_server.cpp), decrypted by client: $(grep -c __HEIR_DEBUG__ $out/client_stderr.log)"
grep -a __HEIR_DEBUG__ $out/client_stderr.log | cut -c1-${DEBUG_WIDTH:-230} | head -${DEBUG_LINES:-12}
grep -a __HEIR_DEBUG__ $out/client_stderr.log | cut -c1-${DEBUG_WIDTH:-230} | tail -2
[ $rc -eq 0 ] || for side in server client; do echo "-- $side stderr"; tail -6 $out/${side}_stderr.log | cut -c1-300; done
