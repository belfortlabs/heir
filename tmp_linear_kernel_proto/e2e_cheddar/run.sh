#!/bin/bash
# usage: run.sh Model...
# Lowers each corpus model to Cheddar C++, builds a driver against the Cheddar
# runtime and runs it on the GPU. Needs ~/e2e/<Model>/{input,expected}.txt (and
# args.txt for models with cleartext arguments) from the reference run.
E=~/sky_workdir/tmp_linear_kernel_proto/e2e_cheddar
for m in "$@"; do
  src=~/sky_workdir/tmp_linear_kernel_proto/corpus/michiel_$m.mlir
  fn=$(grep -o 'func.func @[A-Za-z0-9_]*' $src | head -1 | cut -d@ -f2)
  out=~/chd/$m
  # SKIP_LOWER=1 reuses the generated C++ of an earlier run (for experiments
  # on hand-edited code).
  [ "${SKIP_LOWER:-0}" = 1 ] || bash $E/lower.sh $m | grep -v "^[0-9]*:void"
  [ -s $out/$fn.cc ] || continue
  P=tests/Examples/cheddar/corpus_$fn
  pkg=~/sky_workdir/$P; mkdir -p $pkg
  {
    cat <<'PRELUDE'
// AUTO-GENERATED: do not edit.
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include "UserInterface.h"
#include "core/Context.h"
#include "core/Encode.h"
#include "core/Parameter.h"
#include "extension/BootContext.h"
#include "extension/EvalPoly.h"
#include "extension/LinearTransform.h"
using namespace cheddar;
using word = uint64_t;
using Complex = std::complex<double>;
// Debug handler for DEBUG=1 builds: decrypts and prints a summary of each
// intermediate ciphertext.
#include <cmath>
#include <cstdio>
inline void __heir_debug(const Encoder<word>& encoder, UserInterface<word>* ui,
                         const Ciphertext<word>& ct, const char* name,
                         const char* metadata) {
  Plaintext<word> pt;
  ui->Decrypt(pt, ct);
  std::vector<Complex> values;
  encoder.Decode(values, pt);
  double maxRe = 0, maxIm = 0;
  for (const Complex& v : values) {
    maxRe = std::max(maxRe, std::abs(v.real()));
    maxIm = std::max(maxIm, std::abs(v.imag()));
  }
  std::printf("DBG %s log2scale=%.4f slots=%zu maxre=%.4g maxim=%.3g first=%.5g %.5g %.5g | %s\n",
              name, std::log2(ct.GetScale()), values.size(), maxRe, maxIm,
              values[0].real(), values[1].real(), values[2].real(), metadata);
}
inline void __heir_debug(const Encoder<word>& encoder, UserInterface<word>* ui,
                         const Ciphertext<word>* cts, size_t count,
                         const char* name, const char* metadata) {
  for (size_t i = 0; i < count; ++i)
    __heir_debug(encoder, ui, cts[i], name, metadata);
}
// Tracing for TRACE=1 builds (see trace.py). The driver sets the pointers.
UserInterface<word>* __heir_trace_ui = nullptr;
const Encoder<word>* __heir_trace_encoder = nullptr;
inline void __heir_trace(const Ciphertext<word>& ct, const char* name) {
  __heir_debug(*__heir_trace_encoder, __heir_trace_ui, ct, name, "");
}
PRELUDE
    if [ "${TRACE:-0}" = 1 ]; then python3 $E/trace.py $fn < $out/$fn.cc; else cat $out/$fn.cc; fi
  } > $pkg/${fn}_lib.cc
  python3 $E/gentest.py $fn $out/$fn.cc ~/e2e/$m/input.txt ~/e2e/$m/expected.txt $out > $pkg/${fn}_main.cc || { echo "== $m: driver generation failed"; continue; }
  cat > $pkg/BUILD <<BUILD
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

package(default_applicable_licenses = ["@heir//:license"])

cc_binary(
    name = "${fn}_e2e",
    srcs = [
        "${fn}_lib.cc",
        "${fn}_main.cc",
    ],
    # The generated code is glue around library calls; full optimization of
    # its very large functions takes clang tens of minutes.
    copts = ["${GEN_COPT:--O0}"],
    linkstatic = False,
    deps = [
        "//include/heir/runtime:CheddarRuntime",
        "//include/heir/runtime:CleartextResource",
        "@cheddar",
    ],
)
BUILD
  cd ~/sky_workdir
  bazel build -c opt --config=cheddar --noshow_progress //$P:${fn}_e2e > $out/build.log 2>&1 || { echo "== $m: build failed"; grep -a "error" $out/build.log | head -8 | cut -c1-300; continue; }
  s=$(date +%s)
  ( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $out/gpu_mem.log 2>/dev/null & echo $! > $out/smi.pid )
  ./bazel-bin/$P/${fn}_e2e > $out/run.log 2>&1
  rc=$?
  kill $(cat $out/smi.pid) 2>/dev/null
  echo "== $m rc=$rc wall=$(( $(date +%s) - s ))s gpu_mem_peak=$(sort -n $out/gpu_mem.log | tail -1)MiB"
  grep -a "^E2E" $out/run.log | cut -c1-200
  [ "${DEBUG:-0}" = 1 -o "${TRACE:-0}" = 1 ] && grep -a "^DBG" $out/run.log | cut -c1-${DEBUG_WIDTH:-330} | head -${DEBUG_LINES:-200}
  [ $rc -eq 0 ] || tail -5 $out/run.log | cut -c1-300
done
