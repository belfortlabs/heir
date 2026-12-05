"""usage: variant.py model.mlir [degree=D] [unpad=exp|all] [relu=D] > variant.mlir

degree=D   adds `degree = D` to every annotated generic without a select
           (sigmoid, tanh, exp, ...), which the export leaves at the default.
unpad=exp  shrinks the domain of every generic that is a bare math.exp back
           to the calibrated range (the export widens it by 2 about its
           centre); unpad=all does that for every annotated generic.
relu=D     replaces the degree of every select.
"""

import re
import sys

text = open(sys.argv[1]).read()
opts = dict(a.split('=') for a in sys.argv[2:])
lines = text.split('\n')
out = []
i = 0
pat = re.compile(
    r'attrs = +\{domain_lower = ([-+.\de]+) : f64, domain_upper = ([-+.\de]+)'
    r' : f64\}'
)
for i, line in enumerate(lines):
  m = pat.search(line)
  if m and 'linalg.generic' in line:
    body = []
    for l in lines[i + 1 :]:
      if l.strip().startswith('}'):
        break
      body.append(l)
    body = '\n'.join(body)
    ops = set(re.findall(r'= (\w+\.\w+)', body))
    lo, hi = float(m.group(1)), float(m.group(2))
    bare_exp = ops == {'math.exp'}
    if opts.get('unpad') == 'all' or (opts.get('unpad') == 'exp' and bare_exp):
      c, h = (lo + hi) / 2, (hi - lo) / 4
      lo, hi = c - h, c + h
    attrs = f'domain_lower = {lo!r} : f64, domain_upper = {hi!r} : f64'
    if 'degree' in opts and 'arith.select' not in ops:
      attrs = f'degree = {opts["degree"]} : i32, ' + attrs
    line = line[: m.start()] + 'attrs = {' + attrs + '}' + line[m.end() :]
  if 'relu' in opts:
    line = re.sub(
        r'\{degree = \d+ : i32\}', f'{{degree = {opts["relu"]} : i32}}', line
    )
  out.append(line)
sys.stdout.write('\n'.join(out))
