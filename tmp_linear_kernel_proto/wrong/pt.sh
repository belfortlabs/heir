#!/bin/bash
# usage: pt.sh <dir> [variant]   Runs ~/wrong/<dir>/<variant>.mlir (default
# model) through the plaintext backend on ~/wrong/<dir>/input.txt (one example
# per line) and compares with ref.txt. Output in ~/wrong/<dir>/<variant>/.
# IR=1 also dumps the IR after every pass to <variant>/ir. REF=1 also runs the
# same pipeline cut before strided-layout-propagation, lowered to loops as a
# plain tensor program (the same polynomials, no packing), and compares the
# two: a difference there is a layout or kernel bug.
cd ~/sky_workdir
# The LLVM lowering of the largest models overflows the default stack.
ulimit -s unlimited
m=$1; v=${2:-model}
W=~/wrong/$m; src=$W/$v.mlir; d=$W/$v; rm -rf $d; mkdir -p $d
Q="-c opt --noshow_progress --ui_event_filters=-info,-warning,-stdout,-stderr"
extra=""
[ "${IR:-0}" = 1 ] && extra="--mlir-print-ir-after-all --mlir-print-ir-tree-dir=$d/ir"
s=$(date +%s)
bazel run $Q //tools:heir-opt -- "--mlir-to-plaintext-backend=plaintext-size=${SLOTS:-16384}" $extra $src -o $d/fhe.mlir > $d/opt.log 2>&1 || { echo "== $m/$v heir-opt failed"; grep -a "error" $d/opt.log | head -5 | cut -c1-400; exit 1; }
bazel run $Q @llvm-project//mlir:mlir-translate -- --mlir-to-llvmir $d/fhe.mlir -o $d/fhe.ll > $d/tr.log 2>&1 || { echo "== $m/$v mlir-translate failed"; tail -3 $d/tr.log; exit 1; }
bazel run $Q @llvm-project//llvm:llc -- -filetype=obj -relocation-model=pic $d/fhe.ll -o $d/fhe.o > $d/llc.log 2>&1 || { echo "== $m/$v llc failed"; tail -3 $d/llc.log; exit 1; }
rm -f $d/fhe.ll
python3 tmp_linear_kernel_proto/wrong/gen_real_driver.py $src > $d/driver.cpp || exit 1
clang++ -std=c++20 -O1 $d/driver.cpp tests/llvm_runner/memrefCopy.cpp -I . $d/fhe.o -o $d/run > $d/cc.log 2>&1 || { echo "== $m/$v link failed"; tail -5 $d/cc.log; exit 1; }
head -${N:-16} $W/input.txt > $d/in.txt
$d/run $d/in.txt > $d/out.txt 2> $d/run.err
echo "== $m/$v rc=$? $(( $(date +%s) - s ))s $(python3 tmp_linear_kernel_proto/wrong/cmp.py $d/out.txt $W/ref.txt)"
if [ "${REF:-0}" = 1 ]; then
  fn=$(grep -o 'func.func @[A-Za-z0-9_]*' $src | head -1 | cut -d@ -f2)
  bazel run $Q //tools:heir-opt -- "--mlir-to-plaintext-backend=plaintext-size=${SLOTS:-16384}" --dump-pass-pipeline - < /dev/null > $d/pipeline.txt 2>&1
  REFP=$(python3 - $d/pipeline.txt <<'PY'
import re, sys
t = re.search(r'builtin\.module\(.*?\n\)', open(sys.argv[1]).read(), re.S).group(0)
t = t[:t.index('strided-layout-propagation')].rstrip().rstrip(',')
print(t + ')' * (t.count('(') - t.count(')')))
PY
)
  ( bazel run $Q //tools:heir-opt -- "--pass-pipeline=$REFP" $src -o $d/ref0.mlir &&
    bazel run $Q //tools:heir-opt -- --secret-forget-secrets --heir-polynomial-to-llvm $d/ref0.mlir -o $d/ref.mlir &&
    bazel run $Q @llvm-project//mlir:mlir-translate -- --mlir-to-llvmir $d/ref.mlir -o $d/ref.ll &&
    bazel run $Q @llvm-project//llvm:llc -- -filetype=obj -relocation-model=pic $d/ref.ll -o $d/ref.o ) > $d/ref.log 2>&1 || { echo "== $m/$v reference pipeline failed"; grep -a "error" $d/ref.log | head -3 | cut -c1-300; exit 1; }
  rm -f $d/ref.ll
  python3 tmp_linear_kernel_proto/wrong/gen_real_driver.py $src ref > $d/ref_driver.cpp
  clang++ -std=c++20 -O1 $d/ref_driver.cpp tests/llvm_runner/memrefCopy.cpp -I . $d/ref.o -o $d/refrun > $d/refcc.log 2>&1 || { echo "== $m/$v reference link failed"; tail -5 $d/refcc.log; exit 1; }
  $d/refrun $d/in.txt > $d/refout.txt 2> $d/refrun.err
  echo "== $m/$v reference pipeline vs PyTorch: $(python3 tmp_linear_kernel_proto/wrong/cmp.py $d/refout.txt $W/ref.txt)"
  echo "== $m/$v plaintext backend vs reference pipeline: $(python3 tmp_linear_kernel_proto/wrong/cmp.py $d/out.txt $d/refout.txt)"
fi
