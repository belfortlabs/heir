#!/bin/bash
# usage: build_test.sh <bazel test targets...>   Builds heir-opt and runs the
# given lit tests at -c opt; the summary goes to ~/wrong/build_test.out.
cd ~/sky_workdir
log=~/wrong/build_test.out
bazel test -c opt --noshow_progress --test_output=errors "$@" > ~/wrong/build_test.log 2>&1
echo "bazel test rc=$?" > $log
grep -a "PASSED\|FAILED\|error:\|ERROR" ~/wrong/build_test.log | cut -c1-300 | head -40 >> $log
cat $log
