"""Experiment: rewrites rotation distances in a lowered Cheddar module (ops and
the evaluation-key plan) modulo the slot count given as argv[2], for distances
above the slot count.

usage: fold_rot.py cheddar.mlir <slots>
"""

import re
import sys

path, slots = sys.argv[1], int(sys.argv[2])
src = open(path).read()


def fold(d):
  # The bootstrap asks for a rotation by exactly `slots`; leave it alone.
  return d % slots if d > slots else d


src = re.sub(
    r'(distance = )(\d+)',
    lambda m: m.group(1) + str(fold(int(m.group(2)))),
    src,
)


def keys(m):
  v = [int(x) for x in m.group(2).split(',')]
  seen, out = set(), []
  for i in range(0, len(v), 5):
    t = list(v[i : i + 5])
    if t[0] == 0:
      t[1] = fold(t[1])
    if tuple(t) not in seen:
      seen.add(tuple(t))
      out.extend(t)
  return m.group(1) + ', '.join(map(str, out)) + '>'


src = re.sub(r'(cheddar\.evaluation_keys = array<i64: )([^>]*)>', keys, src)
open(path, 'w').write(src)
