"""Runs the Cyclops client and server runners of one model and checks the result.

usage: relay.py <output dir> <func name> <expected.txt>

RUNNER_DEBUG=1 runs both runners in debug mode: the server sends each
checkpoint of a debug build to the client, which logs the decrypted values to
client_stderr.log. An empty expected.txt skips the comparison.

The relay between the two processes follows medusa's src/cyclops.py: a message
is one kind byte followed by length-prefixed chunks and a zero-length end, and
each side finishes with a JSON summary message that is consumed here.
"""

import json
import os
import struct
import subprocess
import sys
import threading

KEYS, SUMMARY, CHUNK_LIMIT = 2, 6, 65536
out, fn, expected_path = sys.argv[1:4]


def read_exact(stream, size, side):
  data = bytearray()
  while len(data) < size:
    chunk = stream.read(size - len(data))
    if not chunk:
      raise RuntimeError(f'truncated frame from {side}')
    data.extend(chunk)
  return bytes(data)


def relay(source, destination, summaries, side):
  try:
    while kind := source.read(1):
      if not KEYS <= kind[0] <= SUMMARY:
        raise RuntimeError(f'unknown message kind {kind[0]} from {side}')
      summary = bytearray() if kind[0] == SUMMARY else None
      if summary is None:
        destination.write(kind)
      while True:
        header = read_exact(source, 4, side)
        size = struct.unpack('<I', header)[0]
        if size > CHUNK_LIMIT:
          raise RuntimeError(f'oversized chunk from {side}')
        data = read_exact(source, size, side)
        if summary is None:
          destination.write(header)
          destination.write(data)
          destination.flush()
        else:
          summary.extend(data)
        if not size:
          break
      if summary is not None:
        summaries.append(json.loads(summary))
  except Exception as error:  # reported through the missing summary
    print(f'relay from {side}: {error}', file=sys.stderr)
  finally:
    try:
      destination.close()
    except OSError:
      pass


processes, summaries, threads = {}, {'client': [], 'server': []}, []
for side in ('client', 'server'):
  env = os.environ.copy()
  if side == 'client':
    env['CUDA_VISIBLE_DEVICES'] = ''
  processes[side] = subprocess.Popen(
      [
          os.path.join(out, f'{fn}_{side}_run'),
          out,
          '1',
          os.environ.get('RUNNER_DEBUG', '0'),
      ],
      stdin=subprocess.PIPE,
      stdout=subprocess.PIPE,
      stderr=open(os.path.join(out, f'{side}_stderr.log'), 'wb'),
      env=env,
      cwd=out,
  )
for side, peer in (('client', 'server'), ('server', 'client')):
  thread = threading.Thread(
      target=relay,
      args=(
          processes[side].stdout,
          processes[peer].stdin,
          summaries[side],
          side,
      ),
  )
  thread.start()
  threads.append(thread)
# When one side exits, the other can block forever on a full or silent pipe.
# Stop it once its peer is gone and the relays have had time to drain.
import time

while any(thread.is_alive() for thread in threads):
  exited = [
      side for side, process in processes.items() if process.poll() is not None
  ]
  if exited and any(processes[side].returncode for side in exited):
    time.sleep(2)
    for process in processes.values():
      if process.poll() is None:
        process.terminate()
  time.sleep(0.2)
for thread in threads:
  thread.join()
# With both relays closed, a side that has not finished can only be blocked on
# a pipe that nobody reads any more.
codes = {}
for side, process in processes.items():
  try:
    codes[side] = process.wait(timeout=10)
  except subprocess.TimeoutExpired:
    process.kill()
    codes[side] = process.wait()
if any(codes.values()) or any(len(s) != 1 for s in summaries.values()):
  print(f'E2E runner exit codes {codes}')
  sys.exit(2)

result = summaries['client'][0] | summaries['server'][0]
for key in (
    'keygen',
    'key_upload',
    'encrypt',
    'preprocessing',
    'warmup',
    'inference',
    'decrypt',
):
  if f'{key}_ms' in result:
    print(f'E2E {key} {result[key + "_ms"] / 1000:.3f}s')
expected = [float(x) for x in open(expected_path).read().split()]
if not expected:
  for key in ('debug_exchange_ms',):
    print(f'E2E {key} {result.get(key)}')
  print(
      'E2E result (no reference) '
      + ' '.join(f'{float(x):.4g}' for x in result['result'][:10])
  )
  sys.exit(0)
got = [float(x) for x in result['result']][: len(expected)]
if len(got) < len(expected):
  print(f'E2E result has {len(got)} values, expected {len(expected)}')
  sys.exit(3)
maxerr = max(abs(a - b) for a, b in zip(got, expected))
maxref = max(abs(b) for b in expected)
arg = lambda v: max(range(len(v)), key=v.__getitem__)
print(
    f'E2E result maxerr={maxerr:.3g} maxref={maxref:.3g} '
    f'argmax got/want={arg(got)}/{arg(expected)}'
)
ok = arg(got) == arg(expected) and maxerr <= 0.05 * max(maxref, 1e-3)
print('E2E PASS' if ok else 'E2E FAIL')
sys.exit(0 if ok else 3)
