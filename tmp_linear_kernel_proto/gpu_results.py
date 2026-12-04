"""Builds the GPU results table from the batch outputs on a GPU box.

usage: gpu_results.py > GPU_RESULTS.md   (run on the box; reads ~/chd_r*.out
~/cyc_c*.out and ~/cyc_d*.out, the outputs of e2e_cheddar/batch.sh and of batch.sh,
retry_nosplit.sh and budget_batch.sh in e2e_cyclops)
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
      m = re.match(r'== \S+ budget=(\d+)MiB', line)
      if m:
        cur['budget'] = int(m.group(1))
      m = re.match(
          r'== \S+ preprocessing (\d+) of (\d+) encode sites, (\d+) of (\d+)',
          line,
      )
      if m:
        cur['sites'] = '%s of %s' % m.group(1, 2)
        cur['share'] = 100.0 * int(m.group(3)) / int(m.group(4))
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
split = parse(['cyc_c1.out', 'cyc_c2.out', 'cyc_c4.out'])
nosplit = parse(['cyc_c3.out', 'cyc_c5.out', 'cyc_c7.out'])
budget = parse(['cyc_c6.out', 'cyc_c8.out'])
device = parse(['cyc_d1.out', 'cyc_d2.out'])
models = sorted(set(chd) | set(split) | set(nosplit))

print('# GPU results, RTX PRO 6000 (97 GB)\n')
print(
    'Times in seconds, memory in GiB. "split" is split preprocessing; '
    'without it every diagonal is encoded during evaluation. A Cyclops model '
    'is listed with split preprocessing when that passed, otherwise with the '
    'rerun without it. The second table reruns the models that only pass '
    'without split preprocessing under a preprocessing memory budget.\n'
)
print(
    '| Model | Boots | scale-snu | mode | prep | eval | GPU | max err / ref '
    '| Cyclops | mode | prep | eval | GPU | max err / ref |'
)
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
counts = {'chd': 0, 'cyc': 0}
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
  amode = 'split' if a and a.get('preprocessing', 0) > 0 else 'no split'
  counts['chd'] += status(a) == 'pass'
  counts['cyc'] += status(b) == 'pass'
  note = ''
  if b is n and s is not None:
    note = ' (split: %s)' % status(s).replace('fail: ', '')
  print(
      '| %s | %s | %s | %s | %s | %s | %s | %s | %s%s | %s | %s | %s | %s |'
      ' %s |'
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
          cell(b, 'gpu'),
          cell(b, 'err'),
      )
  )
print(
    '\nPassing: scale-snu %d of %d, Cyclops %d of %d.'
    % (counts['chd'], len(models), counts['cyc'], len(models))
)

print('\n## Cyclops with a preprocessing memory budget\n')
print(
    'The budget is 92% of what the GPU has left over the peak of the run '
    'without split preprocessing. Encode sites are preprocessed in ascending '
    'limb count until the budget is full; the rest are encoded during '
    'evaluation. "stored" is the share of all encoded bytes that is '
    'preprocessed.\n'
)
print(
    '| Model | budget | sites preprocessed | stored | result | prep | eval '
    '| eval, no split | GPU | GPU, no split | max err / ref |'
)
print('|---|---|---|---|---|---|---|---|---|---|---|')
passing = 0
for m in sorted(budget):
  b, n = budget[m], nosplit.get(m)
  passing += status(b) == 'pass'
  print(
      '| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |'
      % (
          m,
          num(b['budget'] / 1024 if 'budget' in b else None, '%.1f'),
          b.get('sites', '–'),
          num(b.get('share'), '%.1f%%'),
          status(b),
          cell(b, 'preprocessing'),
          cell(b, 'inference'),
          cell(n, 'inference'),
          cell(b, 'gpu'),
          cell(n, 'gpu'),
          cell(b, 'err'),
      )
  )
print('\nPassing under a budget: %d of %d.' % (passing, len(budget)))

print('\n## Cyclops with transform diagonals encoded on the device\n')
print(
    'Cyclops patched with e2e_cyclops/cyclops_device_encode.py, so that the '
    'diagonals of a linear transform are encoded by its device encoder. All '
    'runs are without split preprocessing. "before" is the best earlier '
    'Cyclops result of the model in any mode, named in the next column.\n'
)
print(
    '| Model | result | eval | GPU | eval, host encode, no split '
    '| eval, before | mode | GPU, before | max err / ref |'
)
print('|---|---|---|---|---|---|---|---|---|')
passing = 0
for m in sorted(device):
  d, n = device[m], nosplit.get(m)
  best, mode = None, '–'
  for c, name in (
      (split.get(m), 'split'),
      (budget.get(m), 'budget'),
      (n, 'no split'),
  ):
    if (
        c
        and c.get('rc') == 0
        and (best is None or c['inference'] < best['inference'])
    ):
      best, mode = c, name
  passing += status(d) == 'pass'
  print(
      '| %s | %s | %s | %s | %s | %s | %s | %s | %s |'
      % (
          m,
          status(d),
          cell(d, 'inference'),
          cell(d, 'gpu'),
          cell(n, 'inference'),
          cell(best, 'inference'),
          mode,
          cell(best, 'gpu'),
          cell(d, 'err'),
      )
  )
print('\nPassing with device encoding: %d of %d.' % (passing, len(device)))
