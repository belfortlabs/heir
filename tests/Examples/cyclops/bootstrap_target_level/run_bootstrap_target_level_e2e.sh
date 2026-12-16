#!/usr/bin/env bash
# Builds and runs the bootstrap target level end-to-end test (see README.md):
# the CPU client and the GPU server exchange keys, inputs and outputs as files.
#
# Usage: run_bootstrap_target_level_e2e.sh CYCLOPS_SOURCE_DIR HEIR_BIN_DIR BUILD_DIR
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 CYCLOPS_SOURCE_DIR HEIR_BIN_DIR BUILD_DIR" >&2
  exit 2
fi
cyclops=$(realpath "$1")
heir_bin=$(realpath "$2")
build=$(realpath -m "$3")
source_dir=$(dirname "$(realpath "$0")")
cc=${CC:-clang}
cxx=${CXX:-clang++}
cuda_architectures=${CUDA_ARCHITECTURES:-native}

# heir-opt loads Cyclops' CPU planner library to plan the keys.
cmake -S "$cyclops/planner" -B "$build/planner" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" \
  -DBUILD_PLANNER_TEST=OFF
cmake --build "$build/planner" --target cyclops_planner

configure_and_build() {
  local side=$1
  shift
  cmake -S "$source_dir" -B "$build/$side" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" \
    -DCYCLOPS_SOURCE_DIR="$cyclops" -DHEIR_BIN_DIR="$heir_bin" \
    -DCYCLOPS_PLANNER_DIR="$build/planner" "$@"
  cmake --build "$build/$side" --target "two_levels_$side"
}

configure_and_build client -DBOOTSTRAP_SERVER=OFF
configure_and_build server -DBOOTSTRAP_SERVER=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_architectures" \
  -DCMAKE_CUDA_HOST_COMPILER="$cxx"

# The evaluation keys are several gigabytes, so the exchange directory is in
# BUILD_DIR, not in /tmp.
exchange="$build/exchange"
rm -rf "$exchange"
mkdir -p "$exchange"
trap 'rm -rf "$exchange"' EXIT

# The client needs no GPU. Each side waits for the other's files, so when one
# fails, the other is stopped instead of waiting out the exchange timeout.
CUDA_VISIBLE_DEVICES="" "$build/client/two_levels_client" "$exchange" &
client=$!
"$build/server/two_levels_server" "$exchange" &
server=$!
while kill -0 "$client" 2>/dev/null && kill -0 "$server" 2>/dev/null; do
  sleep 1
done
if kill -0 "$server" 2>/dev/null; then
  first=$client second=$server
else
  first=$server second=$client
fi
if ! wait "$first"; then
  kill "$second" 2>/dev/null || true
  wait "$second" || true
  exit 1
fi
wait "$second"
