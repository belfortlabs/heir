#!/bin/bash
# usage: debug_matrix.sh <prefix>; runs debug_stages.sh over the option matrix.
E=~/sky_workdir/tmp_linear_kernel_proto/e2e_cyclops
M=~/sky_workdir/tmp_linear_kernel_proto/dbg_models/michiel_${MODEL:-CMnistMLP269K}.mlir
p=$1
$E/debug_stages.sh $M ${p}_split_both "enable-split-preprocessing=true debug=true" "insert-debug-handler-calls=true"
$E/debug_stages.sh $M ${p}_split_cheddar "enable-split-preprocessing=true" "insert-debug-handler-calls=true"
$E/debug_stages.sh $M ${p}_split_ckks "enable-split-preprocessing=true debug=true" ""
$E/debug_stages.sh $M ${p}_nosplit_both "enable-split-preprocessing=false debug=true" "insert-debug-handler-calls=true"
$E/debug_stages.sh $M ${p}_nosplit_cheddar "enable-split-preprocessing=false" "insert-debug-handler-calls=true"
