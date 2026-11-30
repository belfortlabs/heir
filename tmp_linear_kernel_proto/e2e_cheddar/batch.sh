#!/bin/bash
# usage: TAG=<tag> [TMO=<seconds>] [CKKS_OPTS=...] batch.sh Model...
# Runs run.sh for each model in turn (one model on the GPU at a time) and
# appends the result lines to ~/chd_<tag>.out, ending with ALLDONE.
E=~/sky_workdir/tmp_linear_kernel_proto/e2e_cheddar
out=~/chd_${TAG:-batch}.out
: > $out
for m in "$@"; do
  s=$(date +%s)
  timeout ${TMO:-14400} bash $E/run.sh $m >> $out 2>&1
  rc=$?
  [ $rc -eq 124 ] && pkill -f "_e2e$" 2>/dev/null
  echo "== $m batch rc=$rc total=$(( $(date +%s) - s ))s" >> $out
done
echo ALLDONE >> $out
