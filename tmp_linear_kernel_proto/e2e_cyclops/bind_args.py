"""Binds a corpus model's cleartext entry arguments to constants.

usage: bind_args.py <model.mlir> <args.txt> > <bound.mlir>

Some corpus models were exported with their batch-norm running statistics as
cleartext entry arguments. The client/server entry interface only takes
encrypted inputs, and medusa's own export turns such buffers into constants.
This does the same on the exported text: every non-secret argument listed in
args.txt (lines of "argN <type> <values...>") is dropped from the signature and
defined as an arith.constant at the top of the function body.
"""

import re
import sys

src, argfile = sys.argv[1:3]
values = {}
for line in open(argfile):
  parts = line.split()
  if parts:
    values[parts[0]] = parts[2:]

lines = open(src).read().split('\n')
index = next(i for i, l in enumerate(lines) if 'func.func' in l)
head = lines[index]
param = re.compile(r'%(arg\d+): (tensor<([^<>]*)>)( \{secret\.secret\})?')
kept, constants = [], []
for name, tensor, shape, secret in param.findall(head):
  if secret:
    kept.append(f'%{name}: {tensor}{secret}')
    continue
  dims = shape.split('x')[:-1]
  elements = values[name]
  count = 1
  for dim in dims:
    count *= int(dim)
  if len(elements) != count:
    sys.exit(f'{name}: expected {count} values, found {len(elements)}')
  if dims and len(dims) != 1:
    sys.exit(f'{name}: only rank 0 and rank 1 arguments are supported')
  literal = '[' + ', '.join(elements) + ']' if dims else elements[0]
  constants.append(f'    %{name} = arith.constant dense<{literal}> : {tensor}')
start = head.index('(')
end = head.index(') ->')
lines[index] = head[: start + 1] + ', '.join(kept) + head[end:]
lines[index + 1 : index + 1] = constants
sys.stdout.write('\n'.join(lines))
