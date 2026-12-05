"""Builds the GPU results table from the batch outputs on a GPU box.

usage: gpu_results.py > GPU_RESULTS.md   (run on the box; reads ~/chd_r*.out,
the outputs of e2e_cheddar/batch.sh, and ~/cyc_p1.out and ~/cyc_p2.out, the
outputs of e2e_cyclops/batch.sh with and without split preprocessing; the
earlier Cyclops runs in ~/cyc_c*.out give the "eval, before" column)
"""

import os
import re

HOME = os.path.expanduser('~')


def parse(files):
  results = {}
  for name in files:
    path = os.path.join(HOME, name)
    if not os.path.exists(path):
      continue
    cur = {}
    for line in open(path, errors='replace'):
      m = re.match(r'E2E (\w+) ([\d.]+)s(?: bootstrapCalls=(\d+))?', line)
      if m:
        cur[m.group(1)] = float(m.group(2))
        if m.group(3):
          cur['boots'] = int(m.group(3))
      m = re.match(
          r'E2E result maxerr=(\S+) maxref=(\S+) argmax got/want=(\S+)', line
      )
      if m:
        cur['err'], cur['ref'], cur['arg'] = m.groups()
      if 'out_of_memory' in line or 'out of memory' in line:
        cur['fail'] = 'out of GPU memory'
      elif 'preprocessing.load' in line:
        cur.setdefault('fail', 'compile: preprocessing.load')
      elif 'entry interface requires' in line:
        cur.setdefault('fail', 'compile: cleartext entry argument')
      elif 'driver generation failed' in line:
        cur.setdefault('fail', 'test driver generation')
      m = re.match(r'== (\S+) rc=(\d+) wall=(\d+)s gpu_mem_peak=(\d+)MiB', line)
      if m:
        cur['rc'], cur['gpu'] = int(m.group(2)), int(m.group(4))
      m = re.match(r'== (\S+) batch rc=', line)
      if m:
        results[m.group(1)] = cur
        cur = {}
  return results


def status(c):
  if c is None:
    return 'not run'
  if c.get('rc') == 0:
    return 'pass'
  if 'err' in c:
    got, want = c['arg'].split('/')
    if float(c['ref']) < 1e-9:
      return 'runs (broken reference)'
    return 'fail: error too large' if got == want else 'fail: wrong result'
  return 'fail: ' + c.get('fail', 'unknown')


def num(value, fmt):
  return '–' if value is None else fmt % value


def cell(c, key):
  if c is None or 'err' not in c:
    return '–'
  if key == 'err':
    return '%s / %s' % (c['err'], c['ref'])
  if key == 'gpu':
    return '%.1f' % (c['gpu'] / 1024)
  value = c.get(key)
  if value is None:
    return '–'
  return '%.0f' % value if value >= 100 else '%.3g' % value


chd = parse(['chd_r%d.out' % i for i in (1, 2, 3, 4, 6, 9, 10, 13)])
split = parse(['cyc_p1.out'])
nosplit = parse(['cyc_p2.out'])
old_split = parse(['cyc_c1.out', 'cyc_c2.out', 'cyc_c4.out'])
old_nosplit = parse(['cyc_c3.out', 'cyc_c5.out', 'cyc_c7.out'])
models = sorted(set(chd) | set(split) | set(nosplit))

print('# GPU results, RTX PRO 6000 (97 GB)\n')
print(
    'Times in seconds, memory in GiB. "split" is split preprocessing; '
    'without it every diagonal is encoded during evaluation. A Cyclops model '
    'is listed with split preprocessing when that passed, otherwise with the '
    'run without it.\n'
)
print(
    'The Cyclops columns are one run of all models in each mode at Cyclops '
    '6e1ef9f (main 2b5eb18 with "Encode linear transform diagonals on the '
    'device" and "Build the lane inputs of EvalPoly with Clang"), with the '
    'runner built with Clang, on the HEIR branch before its rebase onto '
    'e80042a83. "eval, before" is the evaluation time of the same mode at '
    'Cyclops 68bd672 with host encoding and a GCC build. The scale-snu '
    'columns are the earlier measurements.\n'
)
print(
    '| Model | Boots | scale-snu | mode | prep | eval | GPU | max err / ref '
    '| Cyclops | mode | prep | eval | eval, before | GPU | max err / ref |'
)
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
counts = {'chd': 0, 'cyc': 0, 'split': 0}
for m in models:
  a = chd.get(m)
  s, n = split.get(m), nosplit.get(m)
  b, mode = (
      (s, 'split')
      if s and s.get('rc') == 0
      else (n, 'no split')
      if n
      else (s, 'split')
  )
  old = (old_split if mode == 'split' else old_nosplit).get(m)
  amode = 'split' if a and a.get('preprocessing', 0) > 0 else 'no split'
  counts['chd'] += status(a) == 'pass'
  counts['cyc'] += status(b) == 'pass'
  counts['split'] += status(s) == 'pass'
  note = ''
  if b is n and s is not None:
    note = ' (split: %s)' % status(s).replace('fail: ', '')
  print(
      '| %s | %s | %s | %s | %s | %s | %s | %s | %s%s | %s | %s | %s | %s |'
      ' %s | %s |'
      % (
          m,
          num(a.get('boots') if a else None, '%d'),
          status(a),
          amode,
          cell(a, 'preprocessing'),
          cell(a, 'eval'),
          cell(a, 'gpu'),
          cell(a, 'err'),
          status(b),
          note,
          mode,
          cell(b, 'preprocessing'),
          cell(b, 'inference'),
          cell(old, 'inference'),
          cell(b, 'gpu'),
          cell(b, 'err'),
      )
  )
print(
    '\nPassing: scale-snu %d of %d, Cyclops %d of %d (%d with split '
    'preprocessing).'
    % (counts['chd'], len(models), counts['cyc'], len(models), counts['split'])
)
