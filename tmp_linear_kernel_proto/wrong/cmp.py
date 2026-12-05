"""usage: cmp.py out.txt ref.txt   Compares rows of floats (no numpy)."""

import sys

got = [[float(x) for x in l.split()] for l in open(sys.argv[1]) if l.strip()]
ref = [[float(x) for x in l.split()] for l in open(sys.argv[2]) if l.strip()]
n = len(got)
if n == 0:
  print('no output rows')
  sys.exit(1)
ref = ref[:n]
import math

bad = sum(not math.isfinite(a) for g in got for a in g)
err = max(
    abs(a - b) if math.isfinite(a) else math.inf
    for g, r in zip(got, ref)
    for a, b in zip(g, r)
)
mx = max(abs(b) for r in ref for b in r)


def arg(row, f):
  return row.index(f(row))


amax = sum(arg(g, max) == arg(r, max) for g, r in zip(got, ref))
amin = sum(arg(g, min) == arg(r, min) for g, r in zip(got, ref))
sign = sum((g[0] > 0) == (r[0] > 0) for g, r in zip(got, ref))
print(
    f'n={n} max|err|={err:.4g} max|ref|={mx:.4g} rel={err / max(mx, 1e-12):.3g}'
    f' argmax={amax}/{n} argmin={amin}/{n} sign={sign}/{n} nonfinite={bad}'
)
