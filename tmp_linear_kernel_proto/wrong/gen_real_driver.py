"""Writes a C++ driver that runs a model compiled by the plaintext backend on
given inputs: `driver input.txt > out.txt`, one example per line in both.

usage: gen_real_driver.py model.mlir [ref] > driver.cpp

With `ref` the driver calls the model lowered as a plain tensor program
(one function from the input tensor to the output tensor).
"""

import re
import sys

src = open(sys.argv[1]).read()
sig = re.search(
    r'func\.func @(\w+)\(%\w+: tensor<([\dx]*?)x?f32> \{secret\.secret\}\)'
    r' -> tensor<([\dx]*?)x?f32>',
    src,
)
fn = sig.group(1)
in_dims = [int(d) for d in sig.group(2).split('x') if d]
out_dims = [int(d) for d in sig.group(3).split('x') if d]


ref = len(sys.argv) > 2


def prod(dims):
  p = 1
  for d in dims:
    p *= d
  return p


def strides(dims):
  s, out = 1, []
  for d in reversed(dims):
    out.insert(0, s)
    s *= d
  return out


def memref(rank):
  return f'MemRef<float, {rank}>'


print(f"""#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

template <typename T, int N>
struct MemRef {{
  T* basePtr;
  T* data;
  int64_t offset;
  int64_t sizes[N];
  int64_t strides[N];
}};
template <typename T>
struct MemRef<T, 0> {{
  T* basePtr;
  T* data;
  int64_t offset;
}};
using Ct = MemRef<float, 2>;
extern "C" {{
{f"void plain_{fn}({memref(len(out_dims))}* res, {memref(len(in_dims))}* x) asm(\"_mlir_ciface_{fn}\");" if ref else f"""void _mlir_ciface_{fn}(Ct* res, Ct*);
void _mlir_ciface_{fn}__encrypt__arg0(Ct* res, {memref(len(in_dims))}* x);
void _mlir_ciface_{fn}__decrypt__result0({memref(len(out_dims))}* res, Ct* x);"""}
}}

int main(int argc, char** argv) {{
  std::ifstream in(argv[1]);
  std::string line;
  while (std::getline(in, line)) {{
    std::istringstream ss(line);
    std::vector<float> data;
    double v;
    while (ss >> v) data.push_back((float)v);
    if (data.size() != {prod(in_dims)}) {{
      std::fprintf(stderr, "bad input row of %zu values\\n", data.size());
      return 1;
    }}
    {memref(len(in_dims))} x{{data.data(), data.data(), 0{"".join(f", {{{', '.join(map(str, d))}}}" for d in (in_dims, strides(in_dims)) if in_dims)}}};
    {memref(len(out_dims))} out;
    {"plain_" + fn + "(&out, &x);" if ref else f"""Ct enc, res;
    _mlir_ciface_{fn}__encrypt__arg0(&enc, &x);
    _mlir_ciface_{fn}(&res, &enc);
    _mlir_ciface_{fn}__decrypt__result0(&out, &res);"""}
    for (int64_t i = 0; i < {prod(out_dims)}; ++i)
      std::printf("%.9g ", (double)out.data[out.offset + i]);
    std::printf("\\n");
    std::fflush(stdout);
  }}
  return 0;
}}""")
