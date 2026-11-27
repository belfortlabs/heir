"""Inserts a decrypt-and-print call after every ciphertext operation of the
evaluation function in generated Cheddar C++ (for debugging wrong results).

usage: trace.py <func name> < generated.cc > traced.cc

The traced function is <func>__preprocessed when it exists and <func>
otherwise. The prints go through __heir_trace, defined in the prelude that
run.sh puts in front of the generated code.
"""

import re
import sys

fn = sys.argv[1]
lines = sys.stdin.read().split('\n')
src = '\n'.join(lines)
target = fn + '__preprocessed' if f'void {fn}__preprocessed(' in src else fn
CALL = re.compile(r'^\s*v\d+->(\w+)\((v\d+(?:\[\d+\])?),')
EVAL = re.compile(r'^\s*(?:v\d+->|_ep\.)Evaluate\(_\w+, (v\d+(?:\[\d+\])?),')
out, inside, pending, n = [], False, None, 0
for line in lines:
  if line.startswith(f'void {target}('):
    inside = True
  elif inside and line == '}':
    inside = False
  if 'std::make_shared<LinearTransform<word>>(' in line:
    # Checksum of the diagonals a transform is built from.
    out.append(
        '  { double _s = 0; size_t _n = 0; for (const auto& _kv : _lt_matrix)'
        ' for (const auto& _c : _kv.second) { _s += std::abs(_c); ++_n; }'
        ' std::printf("LTSUM diagonals=%zu entries=%zu sum=%.6f\\n",'
        ' _lt_matrix.size(), _n, _s); }'
    )
  out.append(line)
  if not inside:
    continue
  m = CALL.match(line)
  if m:
    n += 1
    out.append(f'  __heir_trace({m.group(2)}, "{n} {m.group(1)}");')
    continue
  m = EVAL.match(line)
  if m:
    n += 1
    kind = 'EvalPoly' if '_ep.' in line else 'LinearTransform'
    # The call sits in a scoped block; print after the block closes.
    pending = f'  __heir_trace({m.group(1)}, "{n} {kind}");'
    continue
  if pending and line.strip() == '}':
    out.append(pending)
    pending = None
print('\n'.join(out))
