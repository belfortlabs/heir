#!/bin/bash
# usage: gpu_batch.sh model[/variant] ...   cyc.sh for each (input row 0),
# summary lines to ~/wrong/gpu_<TAG>.out.
export CUDA_ARCH=${CUDA_ARCH:-89}
log=~/wrong/gpu_${TAG:-g}.out
: > $log
for mv in "$@"; do
  m=${mv%%/*}; v=${mv#*/}; [ "$v" = "$mv" ] && v=model
  bash ~/sky_workdir/tmp_linear_kernel_proto/wrong/cyc.sh $m $v 2>&1 | grep -a "^==\|^--\|error" | cut -c1-300 | tee -a $log
done
echo ALLDONE >> $log
