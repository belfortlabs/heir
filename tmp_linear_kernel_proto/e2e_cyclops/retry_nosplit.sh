#!/bin/bash
# usage: TAG=<tag> retry_nosplit.sh <batch output>... [-- Model...]
# Reruns, with split preprocessing disabled, every model that did not pass in
# the given batch outputs, followed by the models named after "--". Results go
# to ~/cyc_<tag>.out and the per-model files to ~/cyc_nosplit/.
E=~/sky_workdir/tmp_linear_kernel_proto/e2e_cyclops
models=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  for m in $(grep -a "^== .* batch rc=" "$1" | awk '{print $2}'); do
    awk -v m="$m" '$0 ~ "^== " m " rc=0 wall" {ok=1} END {exit !ok}' "$1" || models+=("$m")
  done
  shift
done
[ "$1" = "--" ] && shift
models+=("$@")
echo "retrying without split preprocessing: ${models[*]}"
CYC_OUT=~/cyc_nosplit CKKS_OPTS="enable-split-preprocessing=false" bash $E/batch.sh "${models[@]}"
