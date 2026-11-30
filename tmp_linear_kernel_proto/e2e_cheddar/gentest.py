"""Writes a C++ driver that runs one compiled corpus model on the Cheddar runtime.

usage: gentest.py <func name> <generated.cc> <input.txt> <expected.txt> <resource dir> > <func>_main.cc

The driver calls the facade functions the compiler generates
(<func>__configure, __encrypt_inputs, __preprocess, __evaluate,
__decrypt_outputs) and compares the decrypted output with expected.txt.
Cleartext arguments are read from args.txt next to input.txt.
"""

import os
import re
import sys

fn, lib, inp, exp, resources = sys.argv[1:6]
src = open(lib).read()


def split_params(s):
  out, depth, cur = [], 0, ''
  for ch in s:
    if ch in '<([':
      depth += 1
    if ch in '>)]':
      depth -= 1
    if ch == ',' and depth == 0:
      out.append(cur.strip())
      cur = ''
    else:
      cur += ch
  if cur.strip():
    out.append(cur.strip())
  return out


def has(name):
  return re.search(r'^void ' + fn + '__' + name + r'\(', src, re.M) is not None


def signature(name):
  m = re.search(r'^void ' + fn + '__' + name + r'\((.*?)\) \{', src, re.M)
  assert m, name
  return split_params(m.group(1))


# The facade functions for encryption and preprocessing exist only for
# programs without cleartext arguments. Otherwise the driver calls the
# per-argument encryption helper and the preprocessing function directly.
ENCRYPT = 'encrypt_inputs'
if not has(ENCRYPT):
  ENCRYPT = re.search(
      r'^void ' + fn + r'__(encrypt__arg\d+)\(', src, re.M
  ).group(1)
# Without split preprocessing there is no preprocessing function at all.
PREPROCESS = next((n for n in ('preprocess', 'preprocessing') if has(n)), None)


ARRAY = re.compile(r'^(const )?(.*?) v\d+\[(\d+)\]$')
PTR = re.compile(r'^(const )?(\w+)\* v\d+$')
arrays = {}  # variable name -> (element type, size)
decls = {
    'Ciphertext<word>': 'ct',
    'std::shared_ptr<LinearTransform<word>>': 'lt',
    'Plaintext<word>': 'pt',
}

argfile = os.path.join(os.path.dirname(inp), 'args.txt')
argvals = (
    [l.split() for l in open(argfile).read().splitlines() if l.strip()]
    if os.path.exists(argfile)
    else []
)


def args_for(name, cipher_in, cipher_out, scalars):
  """Returns the call arguments of one facade function."""
  out = []
  scalars = list(scalars)
  for p in signature(name):
    if p.startswith('std::shared_ptr<Context<word>>&') or p.startswith(
        'std::shared_ptr<BootContext<word>>&'
    ):
      out.append('ctx')
    elif p.startswith('std::unique_ptr<UserInterface<word>>&'):
      out.append('ui')
    elif p.startswith('Context<word>*') or p.startswith('BootContext<word>*'):
      out.append('ctx.get()')
    elif p.startswith('UserInterface<word>*'):
      out.append('ui.get()')
    elif p.startswith('const Encoder<word>&'):
      out.append('heir::getEncoder(ctx.get())')
    elif p.startswith('const EvkMap<word>&'):
      out.append('ui->GetEvkMap()')
    elif p.startswith('std::string_view'):
      out.append('resources')
    elif m := ARRAY.match(p):
      const, elem, size = m.group(1), m.group(2), int(m.group(3))
      if elem == 'Ciphertext<word>':
        var = cipher_in if const else cipher_out
      else:
        base = decls.get(elem)
        assert base, p
        var = base + 's'
      assert var, (name, p)
      old = arrays.get(var, (elem, 0))
      arrays[var] = (elem, max(old[1], size))
      out.append(var + '.data()')
    elif m := PTR.match(p):
      assert scalars, (name, p)
      out.append(scalars.pop(0))
    else:
      raise SystemExit(f'{name}: unhandled parameter {p}')
  assert not scalars, (name, scalars)
  return ', '.join(out)


ctx_type = (
    'BootContext<word>'
    if 'BootContext' in signature('configure')[0]
    else 'Context<word>'
)
clear = [f'arg{i}.data()' for i in range(len(argvals))]
n_eval_ptrs = sum(1 for p in signature('evaluate') if PTR.match(p))
n_pre_ptrs = (
    sum(1 for p in signature(PREPROCESS) if PTR.match(p)) if PREPROCESS else 0
)
assert n_eval_ptrs == len(clear), (n_eval_ptrs, len(clear))
# The preprocessing function takes the entry arguments listed in its
# heir.interface attribute, in that order. Entry argument indices count the
# secret argument too.
pre_clear = []
if n_pre_ptrs:
  mlir = open(os.path.join(os.path.dirname(lib), 'cheddar.mlir')).read()
  line = re.search(r'func\.func @' + fn + r'__preprocessing\(.*', mlir).group(0)
  idx = re.search(r'entry_arg_indices = array<i64: ([\d, ]+)>', line).group(1)
  secret = int(re.search(r'__encrypt__arg(\d+)\(', src).group(1))
  for i in (int(x) for x in idx.split(',')):
    pre_clear.append(clear[i if i < secret else i - 1])
assert len(pre_clear) == n_pre_ptrs, (len(pre_clear), n_pre_ptrs)
configure = args_for('configure', None, None, [])
encrypt = args_for(ENCRYPT, None, 'enc', ['input.data()'])
preprocess = args_for(PREPROCESS, None, None, pre_clear) if PREPROCESS else ''
evaluate = args_for('evaluate', 'enc', 'res', clear)
decrypt = args_for('decrypt_outputs', 'res', None, ['output.data()'])

protos = '\n'.join(
    re.search(r'^void ' + fn + '__' + n + r'\(.*?\)(?= \{)', src, re.M).group(0)
    + ';'
    for n in ('configure', ENCRYPT, PREPROCESS, 'evaluate', 'decrypt_outputs')
    if n
)
preprocess_call = f'{fn}__{PREPROCESS}({preprocess});' if PREPROCESS else ''
ctypes = {'float': 'float', 'double': 'double', 'int64_t': 'int64_t'}
arg_decls = '\n'.join(
    f'  std::vector<{a[1]}> arg{i} = {{{", ".join(a[2:])}}};'
    for i, a in enumerate(argvals)
)
array_decls = '\n'.join(
    f'  std::vector<{elem}> {var}({size});'
    for var, (elem, size) in arrays.items()
)
nboot = len(re.findall(r'(?:[Bb]ootstrap|->Boot)\(', src))

print(f"""// Generated by tmp_linear_kernel_proto/e2e_cheddar/gentest.py.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "UserInterface.h"
#include "core/Context.h"
#include "core/Encode.h"
#include "core/Parameter.h"
#include "extension/BootContext.h"
#include "extension/EvalPoly.h"
#include "extension/LinearTransform.h"
#include "heir/runtime/CheddarRuntime.h"
using namespace cheddar;
using word = uint64_t;

{protos}
extern UserInterface<word>* __heir_trace_ui;
extern const Encoder<word>* __heir_trace_encoder;

namespace {{
std::vector<float> readValues(const std::string& path) {{
  std::ifstream in(path);
  std::vector<float> values;
  for (double v; in >> v;) values.push_back(static_cast<float>(v));
  return values;
}}
double since(std::chrono::steady_clock::time_point start) {{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}}
double peakRssGb() {{
  std::ifstream in("/proc/self/status");
  for (std::string key; in >> key;) {{
    if (key == "VmHWM:") {{
      double kb;
      in >> kb;
      return kb / 1048576.0;
    }}
  }}
  return 0;
}}
}}  // namespace

int main() {{
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string_view resources = "{resources}";
  std::vector<float> input = readValues("{inp}");
  std::vector<float> expected = readValues("{exp}");
  std::vector<float> output(expected.size());
{arg_decls}

  // Declared before the ciphertext and plaintext arrays so that those are
  // destroyed while the context's memory pool still exists.
  std::shared_ptr<{ctx_type}> ctx;
  std::unique_ptr<UserInterface<word>> ui;
{array_decls}
  auto t = std::chrono::steady_clock::now();
  {fn}__configure({configure});
  __heir_trace_ui = ui.get();
  __heir_trace_encoder = &heir::getEncoder(ctx.get());
  std::printf("E2E keygen %.3fs bootstrapCalls={nboot}\\n", since(t));
  t = std::chrono::steady_clock::now();
  {fn}__{ENCRYPT}({encrypt});
  std::printf("E2E encrypt %.3fs\\n", since(t));
  t = std::chrono::steady_clock::now();
  {preprocess_call}
  std::printf("E2E preprocessing %.3fs\\n", since(t));
  t = std::chrono::steady_clock::now();
  {fn}__evaluate({evaluate});
  std::printf("E2E eval %.3fs\\n", since(t));
  t = std::chrono::steady_clock::now();
  {fn}__decrypt_outputs({decrypt});
  std::printf("E2E decrypt %.3fs\\n", since(t));
  std::printf("E2E mem host=%.1fGB\\n", peakRssGb());

  double maxerr = 0, maxref = 0;
  size_t got = 0, want = 0;
  bool finite = true;
  for (size_t i = 0; i < expected.size(); ++i) {{
    finite &= std::isfinite(output[i]);
    maxerr = std::max(maxerr, std::abs(double(output[i]) - expected[i]));
    maxref = std::max(maxref, std::abs(double(expected[i])));
    if (output[i] > output[got]) got = i;
    if (expected[i] > expected[want]) want = i;
  }}
  std::printf("E2E result maxerr=%.3g maxref=%.3g argmax got/want=%zu/%zu\\n",
              maxerr, maxref, got, want);
  bool ok = finite && got == want && maxerr <= 0.05 * std::max(maxref, 1e-3);
  std::printf(ok ? "E2E PASS\\n" : "E2E FAIL\\n");
  return ok ? 0 : 3;
}}""")
