#!/bin/bash
# usage: TAG=<tag> [GPU_GB=<n>] budget_batch.sh <no-split batch output>... -- Model...
# Reruns each model with split preprocessing under a memory budget. The budget
# is what the GPU has left over the peak the model reached without split
# preprocessing (taken from the given batch outputs), less a margin for
# fragmentation; models with no recorded peak or no room are skipped. Results
# go to ~/cyc_<tag>.out and the per-model files to ~/cyc_budget/.
E=~/sky_workdir/tmp_linear_kernel_proto/e2e_cyclops
outs=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do outs+=("$1"); shift; done
shift
out=~/cyc_${TAG:-budget}.out
: > $out
for m in "$@"; do
  peak=$(cat "${outs[@]}" | grep -a "^== $m rc=0 wall" | tail -1 | grep -o "gpu_mem_peak=[0-9]*" | cut -d= -f2)
  if [ -z "$peak" ]; then echo "== $m skipped: no passing run without split preprocessing" >> $out; continue; fi
  budget=$(( (${GPU_GB:-97} * 1024 - peak) * 92 / 100 ))
  if [ $budget -le 1024 ]; then echo "== $m skipped: peak ${peak}MiB leaves no room" >> $out; continue; fi
  echo "== $m budget=${budget}MiB (peak without split preprocessing ${peak}MiB)" >> $out
  s=$(date +%s)
  CYC_OUT=~/cyc_budget CKKS_OPTS="enable-split-preprocessing=true preprocessing-memory-budget=$(( budget * 1048576 ))" \
    timeout ${TMO:-14400} bash $E/run.sh $m >> $out 2>&1
  rc=$?
  [ $rc -eq 124 ] && pkill -f "_run$" 2>/dev/null
  grep -a "remark: preprocessing" ~/cyc_budget/$m/opt1.log | head -1 | sed 's/.*remark: /== '$m' /' >> $out
  echo "== $m batch rc=$rc total=$(( $(date +%s) - s ))s" >> $out
done
echo ALLDONE >> $out
