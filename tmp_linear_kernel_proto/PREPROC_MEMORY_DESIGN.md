# Memory-budgeted preprocessing of plaintext weights and evaluation keys in HEIR: design

Tree: `/Users/a.viand/Code/heir-worktrees/linalg-generic-coverage-d774e9` (read
only; nothing built or run). Claims are marked **\[read\]** when I checked them
in code and **\[inferred\]** when they are my reasoning or an estimate.

## 0. Summary

- **Paper:** the reference is almost certainly "KeyMemRT Compiler and Runtime:
  Unlocking Memory-Scalable FHE" (arXiv 2601.18445, Jan 2026; Ünay, Franke,
  Woodruff, Edinburgh). It is built on HEIR with an Orion frontend and OpenFHE
  backend. I read it only through a fetch tool's extraction of the arXiv HTML,
  so wording-level details below are second-hand.
- **Core idea:** every preprocessed object becomes a resource with a static byte
  size, a static first and last use, and a producer. The compiler emits a
  budget-independent schedule plus explicit acquire/release points; a small
  runtime runs producers ahead of evaluation through a bounded buffer measured
  in bytes.
- **Why it works for plaintexts:** weights are almost all single-use, in a
  statically known order, so a sliding window is near-optimal. Keys are reused
  heavily, so they need a cache with eviction instead.
- **Smallest first step:** one late pass that segments `__preprocessing` per
  linear transform and inserts acquire/release, plus about 300 lines of Go
  runtime. Whether keys also need paging in that step depends on a number I
  could not get from the tree (distinct rotation keys per ImageNet-size model).
- **Biggest behavioural change to accept:** with a budget below the total, every
  inference re-pays all encoding in the background, where today it is paid once.

## 1. KeyMemRT: mechanism and what transfers

### Mechanism (as extracted)

- **Compile time:**
  - Each rotation key is a dataflow value. The CKKS-to-OpenFHE lowering gives
    every rotation its own load/clear pair.
  - Later passes merge nearby clear/load pairs of the same index, keep baby-step
    keys live across the inner BSGS loop, and wrap bootstraps in load/clear of
    the keys their setup parameters imply.
  - A separate liveness pass inserts clears for ciphertext and plaintext
    variables.
- **IR:** a `kmrt` dialect with `load_key`, `clear_key`, `prefetch_key`,
  `use_key`, `assume_key` and a type `!kmrt.rot_key<index>`. The OpenFHE
  rotation op takes the key as an operand.
- **Runtime:**
  - Keys are serialized on disk by the client; `load_key` deserializes into the
    OpenFHE context and `clear_key` erases it.
  - "Low-Memory" mode executes directives in order.
  - "Balanced" mode has a loader thread that works through the `prefetch_key`
    list (emitted as a flat list at program start) and stalls when loaded keys
    reach a user-given limit, until clears free room.
- **Cost model:** none. The only knob is the user limit; its unit is not stated
  and appears to be a key count.
- **Scale:** about 130 MB per key at N=2^16, depth 30; 27 to 442 keys per model.

### What transfers to plaintext weights

- Lifetimes as explicit IR ops placed by a late pass, after all optimization.
- A prefetch list in use order, a background loader, and a user cap.
- Merging of adjacent clear/load pairs. In this design the byte window does that
  implicitly.

### What does not transfer, or changes

- **Unit of accounting.** Keys there are uniform, so a count cap works.
  Plaintext size varies with level and a transform is hundreds to thousands of
  diagonals. The cap must be in bytes and the unit of scheduling is a segment
  (one transform).
- **Source.** Keys need the secret key, so they exist only as client-provided
  bytes. Plaintexts are deterministic functions of cleartext weights and can be
  recomputed or reloaded. The producer therefore costs CPU, not only IO, and
  competes with evaluation for cores.
- **Reuse pattern.** Keys are a caching problem (eviction matters). Weights are
  a streaming problem (release at last use, no eviction decisions).
- **Runtime hook.** KeyMemRT erases from OpenFHE's context map. Lattigo's
  evaluator fetches keys through the `rlwe.EvaluationKeySet` interface
  (`GetGaloisKey(galEl)`) **\[read: lattigo v6.1.0 `core/rlwe/keys.go:604`,
  `evaluator.go:107`\]**, so a budgeted key set is a drop-in with no fork.

## 2. What exists today (all \[read\])

### Split preprocessing and storage

- `split-preprocessing` runs in the scheme pipeline at
  `lib/Pipelines/ArithmeticPipelineRegistration.cpp:608`, right after
  `PrepareLinearTransforms` and before `ElementwiseToAffine`.
- It clones the backward slice of every `PlaintextEncodeOpInterface` op into
  `<fn>__preprocessing`, which returns one `!preprocessing.storage<types...>`.
  `<fn>__preprocessed` takes it as a trailing argument.
- Each encode becomes `preprocessing.store`/`preprocessing.load` keyed by
  `site_id` plus enclosing loop induction variables.
- `PreprocessingStorageLayoutAnalysis` assigns each (type, site) an offset and
  size in one flat memref per element type. Constant trip counts are required
  (`Util.cpp` `getLinearIndex`).
- The slice computation `computeDependenciesToClone(encodeOps, func)` in
  `SplitPreprocessing.cpp` works on any seed set.

### Linear transforms

- `kernel.prepare_linear_transform` implements `PlaintextEncodeOpInterface`; its
  result type carries `level`, `slots`, `log_bsgs_ratio`.
- `kernel.apply_linear_transform` verifies the level matches.
- Diagonals are an operand computed at run time by pack helpers from the
  weights, not constants (`tmp_linear_kernel_proto/PLAN.md`).
- On scheme backends the block transform is unrolled into one-block ops, so on
  Lattigo each transform is its own site and not in a rolled loop (`PLAN.md`).

### Lattigo

- `PreprocessingToLattigo` lowers storage to flat memrefs. The emitter prints
  `make([]T, n)`, and the two halves go into two Go packages
  (`--emit-lattigo-preprocessing` / `--emit-lattigo-preprocessed`,
  `tests/Examples/lattigo/test.bzl`).
- A prepared transform is emitted as `lintrans.NewTransformation` plus
  `lintrans.Encode[float64]`, with `LevelQ` = use level, `LevelP = MaxLevelP()`,
  `Scale = Q[levelQ]` (`LattigoEmitter.cpp:2398-2450`).
- In Lattigo, `LinearTransformation.Vec` is a `map[int]ringqp.Poly` with one QP
  polynomial per diagonal, allocated at `(levelQ, levelP)`.
- Nothing is ever released: the emitter has no nil-ing or free.
- Externalized constants are loaded eagerly as package globals in `init`
  (`collectResourcesToLoad`).
- `__configure` generates one Galois key per distinct rotation index at full
  level, in process (`Lattigo/Transforms/ConfigureCryptoContext.cpp:307-341`).
- Lattigo supports per-key
  `EvaluationKeyParameters{LevelQ, LevelP, Compressed}`, and `GaloisKey` and
  `ringqp.Poly` have `WriteTo`/`ReadFrom`. `LinearTransformation` has no
  serializer.

### Cheddar C++ path

- `PreprocessingToCheddar` uses the same flat-memref model with move-only
  payloads borrowed through subviews.
- `cheddar.prepare_linear_transform` / `apply_prepared_linear_transform` emit
  `LinearTransform<word>` objects.
- With the Cyclops runtime, `ConfigureCryptoContext` records (distance, level)
  rotation requests and transform shapes, and `PlanEvaluationKeys` resolves them
  by `dlopen`-ing the Cyclops planner.
- `CyclopsRuntime.h::readKeys` already decodes one key at a time.
- `load_resource` is emitted as a local `heir::loadResource(dir, path, data, n)`
  call, so it is already lazy.
- The emitted Cyclops constructor mentions `PlaintextCacheConfig()` and
  `PlaintextMode::kCompiled`. I could not read the Cyclops sources, so their
  semantics are unknown.

### Compiler-native GPU path

- PR 3580 is open, experimental, authored by copybara, +32.6k lines. Its diff is
  too large for `gh pr diff`; I read files at the head ref through the API.
- Already on `google/main`: the `cheddar_gpu` dialect IR and `CheddarGPUToGPU`.
- Only in the PR: `LWEToCheddarGPU`, the `Expand*` passes, `CheddarGPUToSCF`,
  `lib/Utils/CheddarRef`.
- Entry ABI is
  `(outs..., args..., pts..., keys...[, boot consts slab, boot evk slab]) -> ()`:
  - every plaintext is its own `memref<(level+1) x N x iW>` argument;
  - every key is `2*beta` memrefs of `numLimbs x N` (full level, one per
    distinct distance);
  - a `cheddar_gpu.abi` attribute describes them.
- All kernels run on legacy stream 0 with no async tokens. A one-time
  `__cheddar_gpu_init` allocates a scratch arena whose offsets are assigned by a
  liveness-based allocator (`arena_liveness.mlir`).
- No host loader or harness is in the PR.
- `LWEToCheddarGPU` has no handling of the preprocessing dialect or of
  `kernel.linear_transform`. Only the bootstrap path uses a slab plus offsets
  (`hoist_gs_fused` has `consts_slab` and `pt_word_offsets`).
- `CheddarRef::Encoder` is a GMP-based reference encoder, not a production one.

### Size model

- **Lattigo diagonal:** `(levelQ+1 + levelP+1) * N * 8` bytes.
  - At logN 15 that is 256 KiB per limb, so about 3.3 MiB at 13 limbs.
  - 87,718 diagonals (CResNet18Cifar) at that size is about 280 GiB, consistent
    with the measured 150-350 GB **\[inferred; I did not read the actual limb
    counts\]**.
  - A diagonal's cleartext is `N/2 * 4` bytes (f32), so the encoded form is
    `4 * limbs` times larger (about 50x).
- **Lattigo Galois key:** `ceil(q/p) * 2 * (q+p) * N * 8` for q Q-limbs and p
  P-limbs, for example about 30 MiB at q=12, p=3, logN 15 **\[inferred formula,
  example values assumed\]**.
- **GPU key in PR 3580's bootstrap parameters** (logN 16, 26 main, 7 aux
  **\[read\]**): about 138 MB. A 24 GB card holds roughly 170 such keys.
- `corpus_16384.tsv` columns are: ops, max ciphertexts, total diagonals, summed
  BSGS rotations, key-computation seconds **\[read: `corpus_sim.py`\]**. It does
  not give distinct rotation keys or per-level breakdowns.

## 3. IR-level representation

### Unit and schedule

- A **segment** is one prepare site (all diagonals of one transform) or a run of
  small plaintext sites adjacent in use order (biases, masks).
- Each segment has:
  - an outlined producer function
    `<fn>__preprocessing__seg_<k>(cleartext inputs..., storage)` containing
    exactly the slice that feeds its stores;
  - a schedule entry `{id, sites, bytes, transient_bytes, first_use, last_use}`,
    stored as an attribute on `<fn>__preprocessed`.
- The schedule does not depend on the budget.

### New ops in the preprocessing dialect

- `preprocessing.acquire %storage segment k`: blocks until segment k is
  materialized.
- `preprocessing.release %storage segment k`: ends its lifetime.
- Both carry memory effects on the storage, so CSE and reordering cannot move a
  `preprocessing.load` across them.
- `ValidatePreprocessing` gains two checks: every load is dominated by an
  acquire of its segment, and no load follows that segment's release.

### Placement

- `__preprocessed` is structured (straight-line plus loops with static trip
  counts).
- The acquire goes immediately before the first top-level op, in the nearest
  common ancestor block of all uses, that contains a use. The release goes after
  the last such op. Both are in the same block, so no path sensitivity is
  needed.

### Loops

- A prepared transform applied over a tensor of ciphertexts is loaded outside
  the loop that `ElementwiseToAffine` creates, so acquire/release bracket the
  loop.
- A site indexed by loop induction variables is one segment in v1 (bracket the
  outermost loop). Lattigo does not need more, because its transforms are
  unrolled.
- v2 for rolled transforms: `acquire ... [%i]` inside the loop, and a producer
  taking an index range.

### Where the analysis runs

- One new late pass, `preprocessing-plan-lifetimes`, in each backend pipeline
  just before `preprocessing-to-<backend>` (after `LWEToLattigo`, after
  `LWEToCheddar` plus `ExternalizeConstants`).
- At that point the producing ops have final backend form, so sizes come from
  the producer op through a small `getMaterializedBytes()` hook on
  `lattigo.ckks.prepare_linear_transform`, encode ops and the Cheddar
  equivalents.
- `split-preprocessing` is unchanged apart from exporting its slicing helper.
- With the pass disabled the pipeline is bit-identical to today.

### Storage and site model

- Unchanged. The flat slices of handles stay; they are small.
- Materialize means the producer stores into its slots. Release means zeroing
  those slots: `clear(slice[off:off+n])` in Go, move-assigning an empty object
  in C++.
- The monolithic `__preprocessing` remains as a driver that calls the segment
  functions, so existing callers still work.

### Constant externalization

- Segment functions inherit `load_resource` ops through the slice.
- On Lattigo, resources are init-time globals, so cleartext weights stay
  resident and outside the budget. That is acceptable because they are tens of
  MB.
- A later stage makes them lazy per segment, as the Cheddar path already is.
- `UseDynamicResourceDir` runs after the plan pass, so segment functions get the
  directory argument automatically.

## 4. Budgeting algorithm for CPU (Lattigo)

### Inputs

- Segments in first-use order, with `bytes` and `transient_bytes` (the cleartext
  `K x N` tensor and the diagonals map, up to about 1 GB for the largest ops
  **\[inferred\]**).
- The pinned set at each first use.
- The budget B in bytes, given at run time (argument or environment variable),
  with an optional compile-time default.

### Algorithm (bounded buffer, release at last use)

1. The producer walks segments in first-use order.
1. Before segment k it waits until `live + bytes(k) <= B`, or until nothing is
   live (a single oversize segment is always admitted).
1. It runs the segment function and marks it ready. Up to W workers run
   consecutive segments concurrently, each with its own `Encoder.ShallowCopy()`
   **\[read: exists\]**.
1. `acquire(k)` waits for ready. `release(k)` zeroes the slots, subtracts the
   bytes and wakes the producer.
1. The preprocessing call fills the buffer until the producer first blocks, then
   returns. Evaluation latency starts after that.

### Outputs

- **Preloaded:** the prefix of the use order that fits in B.
- **Freed:** each segment at its last use.
- **Encoded during evaluation:** everything after the prefix, in the background.

### Extremes

- **B >= total:** the producer never blocks, everything is encoded before
  evaluation and nothing needs to be released early. This equals today.
- **B = 0:** only one segment is ever live, and it is encoded when the previous
  one is released. This is on-the-fly at transform granularity. Per-diagonal
  on-the-fly would need different codegen.
- **Smallest useful budget:** about twice the largest segment.

### Feasibility

- The compiler computes
  `minB = max over k of bytes(pinned set at first use of k) + bytes(k)` and
  reports it.
- If B is below `minB` the runtime admits over budget and logs it, so it never
  deadlocks. The budget is therefore soft in that case.

### Optimality given up

- **Preload choice.** The prefix of the use order is preloaded, not the segments
  where the producer would fall behind.
- **Multi-use resources.** A plaintext merged by CSE and used far apart stays
  pinned from first to last use. The fix is to duplicate its schedule entry when
  the gap is large (stage 2).
- **Cross-kind tradeoff.** No trading of keys against plaintexts by cost per
  byte, and no reordering of evaluation for locality.
- **Stalls.** If the workers cannot keep pace, `acquire` waits and encoding
  shows up in latency. A stage-2 offline simulation with two calibrated
  constants (encode seconds per limb, evaluation seconds per rotation) reports
  the smallest stall-free budget.
- **Go heap.** GC can hold about twice the live size. Stage 1 sets `GOMEMLIMIT`.
  Stage 2 pools polynomial buffers by limb count and builds
  `LinearTransformation` over pooled polys (its fields are exported
  **\[read\]**), which gives a hard bound.

## 5. Keys under the same budget

- **Level.** Generate each Galois key at the maximum level it is used at, not
  the top level. The Cheddar path already records (distance, level) pairs
  **\[read\]**; Lattigo needs the same in its `ConfigureCryptoContext` plus a
  `LevelQ` on the gen op. Size falls roughly quadratically with level.
- **Storage.** Keygen writes each key to its own file with `WriteTo`, so keygen
  peak memory is one key. The server never needs them all resident. Keys cannot
  be re-derived on the server, so disk is the only source.
- **Runtime.** A budgeted `rlwe.EvaluationKeySet`:
  - `GetGaloisKey` returns a resident key or loads it;
  - the Galois elements each transform needs are computed at start-up from the
    schedule with Lattigo's own `lintrans.GaloisElements` **\[read: exists\]**,
    which avoids duplicating the BSGS planner in the compiler;
  - eviction is furthest-next-use over the static trace, never evicting keys of
    the current or next segment;
  - the same producer prefetches.
- **Accounting.** One byte counter, two policies: plaintext segments are a FIFO
  window, keys are a cache evicted under pressure.
- **Pinned in early stages.** The relinearization key and the bootstrapping key
  set, which the Lattigo bootstrapping evaluator owns separately **\[read\]**.
  Swapping bootstrap keys out between bootstraps is a later stage.
- **Unknown.** The corpus gives only summed BSGS rotations (9k-33k for
  ImageNet-size models), which is an upper bound on distinct keys. Distinct
  counts by level must be measured.

## 6. GPU design

### Tiers and budgets

- Three tiers: source (disk cache or cleartext), host staging, device.
- Two budgets: `B_host` for pinned staging plus any pageable cache, and `B_dev`
  for VRAM left after the scratch arena and ciphertexts.

### Loading and synchronization (compiler-native path)

1. A loader thread reads segment k into a pinned staging ring (`cudaHostAlloc`,
   sized to a few segments).
1. It issues `cudaMemcpyAsync` on a dedicated loader stream. That stream must be
   created with `cudaStreamNonBlocking`, because legacy stream 0 otherwise
   serializes with it; the PR's own comment notes this property **\[read\]**.
1. It records event `ready[k]`.
1. The evaluation stream calls `cudaStreamWaitEvent(evalStream, ready[k])` at
   acquire. This costs no host block if the upload is already done.
1. At release the evaluation stream records `done[k]`.
1. The loader waits on `done[j]` before overwriting a device region last used by
   segment j.

- This matters because the host enqueues kernels far ahead of the GPU, so
  "consumer position" must be GPU progress.
- That `cudaStreamWaitEvent` accepts the legacy default stream is
  **\[inferred\]** and needs a check.

### Compiler versus runtime (native path)

- **Compiler:**
  - The schedule is static, so device offsets inside a weights arena and a keys
    arena of `B_dev` bytes are assigned by the same liveness allocator the PR
    uses for scratch.
  - Plaintext and key operands become `memref.view`s at constant offsets instead
    of function arguments.
  - Acquire/release become calls into the runtime.
  - The schedule is emitted as a global or sidecar, as the oracle trace already
    is.
  - `B_dev` is a compile-time parameter here, like `cheddar_gpu.arena_size`.
- **Runtime library** (about 500-800 lines of C++/CUDA): loader thread, pinned
  ring, file reads, async copies, the two events per segment.
- **Not gpu-dialect async tokens.** The loader runs on another host thread and
  does file IO, which the IR cannot express.

### Source of device-ready plaintexts

- Evaluation on GPU is far faster than CPU encoding, so encoding concurrently on
  the CPU would stall it **\[inferred\]**.
- Use a disk cache in the dialect's `eval` form (Montgomery, bit-reversed,
  limb-major), written offline.
- Longer term, an on-device encode kernel fed by cleartext upload.
  `encode=runtime` exists as an option string **\[read\]**; its implementation
  status was not checked.

### Keys on GPU

- All-resident keys are impossible for ML models at full level (about 170 keys
  per 24 GB).
- Level-specific keys, the key cache of section 5 and Cheddar's `min_ks`
  strategy (few keys per transform **\[read: attribute exists\]**) are all
  needed.
- The planner must consume key requirements after the BSGS or min-ks choice.

### C++-emitting Cheddar path

- The library owns device memory.
- The design is the CPU one: the plan pass before `preprocessing-to-cheddar`,
  acquire/release lowered through EmitC to a header-only runtime (`std::thread`,
  condition variable), release by resetting the move-only slot, and a budgeted
  wrapper around `EvkMap` using the existing one-key-at-a-time decode.
- No stream-level control unless the library exposes it.
- Whether constructing a `LinearTransform` on one thread while evaluating on
  another is safe is unknown.

## 7. Options costed

### Disk cache versus re-encoding

- **Sizes.** ResNet-18 at 224 has 481,731 diagonals. Encoded, that is about
  0.8-1.6 TB depending on level **\[inferred\]**. The cleartext source is the
  roughly 45 MB of weights **\[inferred from the model's usual parameter count;
  not read here\]**.
- **Re-encoding.** No large disk, nothing to go stale, parallel across idle
  cores (Lattigo evaluation appears largely single-threaded **\[inferred\]**).
  But every inference re-pays all encoding once B is below the total.
- **Disk cache.** Turns that into IO (about 1 ms per diagonal on NVMe versus
  several ms to encode **\[estimates\]**). It needs TB-scale storage, a cache
  key (weights hash, primes, N, level, scale, diagonal indices, encoder version)
  and a file format.
- **mmap.** Makes the page cache the evictor, but the budget becomes soft and it
  requires building polys over foreign memory with `unsafe`. Plain reads into
  pooled buffers are simpler.
- **Recommendation.** Re-encode by default on CPU. Add the disk cache as an
  alternative producer behind the same schedule, for repeated inference and for
  GPU.

### Exact level and scale versus shared top-level encoding

- **Keep exact level.** The emitted scale is `Q[levelQ]`, which is
  level-specific, so a top-level encoding is not reusable at lower levels
  without changing the scale policy.
- A shared encoding would also be L/l times larger, and feed-forward weights are
  used at one level only.
- Shared top-level is today's behaviour for Lattigo keys, and that is the part
  to change.

## 8. Staged plan

| Stage | Content                                                                                                                                                | Rough size                             | Tests                                              |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------- | -------------------------------------------------- |
| 0     | Analysis-only report pass: per-site bytes, total, use order, `minB`, distinct rotation keys by level. Run on the ten ImageNet-size models.             | 1-2 days                               | Lit test on small IR                               |
| 1     | `preprocessing-plan-lifetimes` (segments, outlining, acquire/release); validation; Lattigo emission; Go runtime `prebuf`; runtime budget; `GOMEMLIMIT` | 600-900 lines C++, about 300 Go        | See below                                          |
| 1b    | Only if stage 0 shows keys do not fit: demand-paged LRU `EvaluationKeySet` and keygen-to-disk                                                          | About 200 lines Go, no compiler change | Go unit tests; e2e equality                        |
| 2     | Use-level keys; key prefetch with furthest-next-use; buffer pool; lifetime splitting; stall simulation and report; lazy resources on Lattigo           | 1-2 weeks                              | Simulation versus measured stalls; pool bound test |
| 3     | Disk-cache producer and offline cache writer                                                                                                           | About 1 week                           | Cache-key invalidation; round-trip equality        |
| 4     | Cheddar C++ path (EmitC lowering, C++ runtime header, budgeted `EvkMap`)                                                                               | 1-2 weeks                              | Existing Cheddar e2e at three budgets              |
| 5     | Native GPU path: slab ABI, arenas, loader runtime. Depends on PR 3580 landing and will churn with it.                                                  | 3+ weeks                               | Arena-offset lit tests; stream/event stress test   |

### Smallest first step

Stages 0 and 1, plus 1b if needed. It is the first step because memory becomes
proportional to the window, not the model.

### Stage 1 tests

- Lit tests for placement: straight-line code, a loop-invariant load, an indexed
  site.
- Validation errors for a load outside its acquire/release bracket.
- A Go unit test with fake producers asserting accounted bytes never exceed B,
  and that the oversize path does not deadlock.
- Existing Lattigo e2e tests at B = infinity (identical output), B = `minB` and
  B = 0.
- CIFAR ResNet-18 at about 32 GB against the 150-350 GB baseline, logging peak
  `MemStats.Sys` and stall time.
- Then the ImageNet-size models.

### Risk

The ImageNet-size models have only been through the plaintext backend per
`PLAN.md`. Compile time and generated Go size for 2,000-3,800 segment functions
are untested.

## 9. Open questions for the user

1. **Budget binding.** Run-time parameter with a compile-time default (my
   recommendation for CPU), or compile-time only? The native GPU path wants
   compile-time for static arena offsets.
1. **Budget scope.** Keys and weights only, as stated, or also ciphertext
   working memory and transient cleartext?
1. **Hard or soft.** Is logging and exceeding the budget acceptable when B is
   below `minB`, or should that be a compile or run error?
1. **Repeated inference.** Is re-encoding per inference acceptable on CPU, or is
   the disk cache (stage 3) needed early? This sets the priority of stages 2 and
   3\.
1. **Key delivery.** Is a per-key file on disk written by the client or harness
   an acceptable deployment model for Lattigo? May keygen move to use-level
   keys?
1. **Bootstrap keys.** Pinned for now, or in scope for paging from the start?
1. **GPU plaintext source.** Offline device-ready cache, or invest in an
   on-device encoder?
1. **Cheddar and Cyclops.** Someone with source access must answer: is
   concurrent construction during evaluation safe, what does
   `PlaintextCacheConfig` do, and can the library expose streams or a device
   pool?
1. **Upstream.** Do the new preprocessing ops and pass go to google/heir, or
   stay on the fork until PR 3580 settles?
1. **Runtime handle.** A process-global buffer for stage 1 (one model instance
   per process), or thread an explicit handle through the storage conversion
   now?

Sources: [KeyMemRT, arXiv 2601.18445](https://arxiv.org/abs/2601.18445),
[HTML version read](https://arxiv.org/html/2601.18445v1),
[google/heir PR 3580](https://github.com/google/heir/pull/3580).

### Critical Files for Implementation

- /Users/a.viand/Code/heir-worktrees/linalg-generic-coverage-d774e9/lib/Transforms/SplitPreprocessing/SplitPreprocessing.cpp
- /Users/a.viand/Code/heir-worktrees/linalg-generic-coverage-d774e9/lib/Dialect/Preprocessing/IR/PreprocessingOps.td
- /Users/a.viand/Code/heir-worktrees/linalg-generic-coverage-d774e9/lib/Dialect/Preprocessing/Conversions/Util.cpp
- /Users/a.viand/Code/heir-worktrees/linalg-generic-coverage-d774e9/lib/Target/Lattigo/LattigoEmitter.cpp
- /Users/a.viand/Code/heir-worktrees/linalg-generic-coverage-d774e9/lib/Pipelines/ArithmeticPipelineRegistration.cpp

## Decisions (2026-11-27)

These answer open questions 1, 3, 4 and 7 above and override the recommendations
in sections 4 and 7 where they differ.

- **Budget binding (question 1):** the memory budget is a compile-time parameter
  on both CPU and GPU. Segment placement, the preloaded prefix and any arena
  offsets are therefore static. A small amount of slack may be added to the
  stated budget.
- **Hard limit (question 3):** the budget is a hard limit. A program whose
  minimum requirement (`minB` in section 4) exceeds the budget is a compile
  error; the runtime does not admit over budget.
- **Plaintext source on CPU (question 4):** use a disk cache of encoded
  plaintexts, provided a measurement confirms that reading is faster than
  re-encoding. To measure on Lattigo at logN 15 and 16 for a few limb counts:
  time to encode one diagonal versus time to read one encoded diagonal from NVMe
  into a preallocated buffer, single-threaded and with several workers.
- **Plaintext source on GPU (question 7):** undecided. Encoding on the device
  from uploaded cleartext may beat reading a device-ready cache from disk and
  uploading it, since the cleartext is about 50 times smaller than the encoded
  form. To measure: device-side encode time per diagonal (Cheddar's encoder)
  versus NVMe read plus host-to-device copy of the encoded limbs.

<!-- mdformat global-off -->
