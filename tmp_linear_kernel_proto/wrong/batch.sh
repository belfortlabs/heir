#!/bin/bash
# usage: batch.sh model[/variant] ...   pt.sh for each, summary lines to
# ~/wrong/batch_<TAG>.out.
log=~/wrong/batch_${TAG:-b}.out
: > $log
for mv in "$@"; do
  m=${mv%%/*}; v=${mv#*/}; [ "$v" = "$mv" ] && v=model
  bash ~/sky_workdir/tmp_linear_kernel_proto/wrong/pt.sh $m $v 2>&1 | grep -a "^==" | tee -a $log
done
echo ALLDONE >> $log
