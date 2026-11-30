# Neoverse V2 cross-compilation and emulation checks

Date: 2026-11-17. No production code changes or performance measurements.

## Result and scope

GCC 15.2.0 and Clang 21.1.8 produce vectorized arithmetic for the tested
complete, direct blocked, and staged Iai reductions when targeting Neoverse V2.
Both choose NEON `fmla vN.2d` arithmetic, including when SVE is enabled. Staged
full fragments have sixteen vector FMA sites for two physical K elements per
iteration; the physical K loop increments by two. Complete/direct blocked full
fragments have eight vector FMA sites per K element. The default AArch64 policy
selects a 4x4 FP64 fragment: eight 128-bit accumulator vectors.

All 84 correctness checks pass under QEMU: twelve compiled variants, each at
seven reduction lengths. Signed nonuniform data are compared elementwise with a
scalar reference. These are isolated real Iai executor probes with dynamic global
dimensions, not hand-written SIMD arithmetic. They do not reproduce the larger
external benchmark translation unit, OpenMP parallel outlining, FP32, arbitrary
accessors/layouts, or hardware performance. Earlier x86 investigations show why
full-driver conclusions cannot be inferred from isolated success.

## Environment and commands

Used an isolated x86-hosted Ubuntu 26.04 container with:

- `aarch64-linux-gnu-g++` 15.2.0 (Ubuntu 15.2.0-16ubuntu1).
- Clang 21.1.8 (Ubuntu 6ubuntu1), cross-targeting AArch64.
- QEMU AArch64 10.2.1, `-cpu max,sve-max-vq=1`.

QEMU's generic maximum-feature CPU executes the instructions. It is not a
cycle-accurate Neoverse V2 model. Neoverse V2 is the compiler tuning target.

Shared flags:

```text
-std=c++23 -O3 -DNDEBUG -fopenmp-simd -ffp-contract=fast
```

Two target modes:

```text
NEON-only:  -mcpu=neoverse-v2+nosve
SVE enabled: -mcpu=neoverse-v2 -msve-vector-bits=128
```

Clang additionally uses `--target=aarch64-linux-gnu` and `--gcc-toolchain`
with the installed AArch64 GCC toolchain root.
`-fopenmp-simd` enables SIMD directives without requiring an AArch64 OpenMP
parallel runtime. It does not test thread dispatch or outlining. The common
flags deliberately contain neither `-march=native` nor x86 vector-width options.

The reproducible container script is
`benchmarks/diagnostics/aarch64_container_check.sh`.
Run it with Bash inside a disposable Ubuntu container with the checkout mounted.
It installs its tools and uses the frozen Kokkos mdspan headers under
`build/md-reduce-codegen/frozen/deps/mdspan/include` by default. It builds
`benchmarks/diagnostics/md_reduce_codegen.cpp` with PROBE=6/7/8 (complete, direct
blocked, staged) and I16/J32/K32 physical tiles. Every executable runs at
M32/N64 and K32/64/96/128/160/192/224. This exercises first-stage lengths 1/2/3/4
and later shortened stages. Stage count three uses the runtime residual path.

Artifacts are under `build/md-reduce-codegen/aarch64/`: executable, demangled
disassembly, build log, correctness log for each variant; package/compiler
versions; binary/source hashes; and `kernel-map.json` in the archived run.

## Assembly observations

| Compiler | Complete / direct blocked | Staged first/later 1/2/4/residual |
|---|---|---|
| GCC | Eight NEON vector FMA sites, no scalar FMA in arithmetic function | Sixteen NEON vector FMA sites, no scalar FMA or calls in fragment-stage functions |
| Clang | Eight NEON vector FMA sites, no scalar FMA or calls in full-fragment functions | Sixteen NEON vector FMA sites; the two-tile specialization has 32 sites from further expansion; no scalar FMA or calls |

The staged fragment functions have no vector stack loads/stores in the inspected
NEON-only builds. General-purpose coordinate/descriptor state can still use the
stack; absence of accumulator spills does not imply zero bookkeeping. The GCC
complete/blocked enclosing function has one surrounding call, outside the local
arithmetic loop; this must not be confused with a call on every K update.
SVE-enabled builds retain the same NEON arithmetic. A small amount of surrounding
SVE/vector bookkeeping is possible and is not evidence of an SVE GEMM leaf.

The scalar-reference code in `main` contains scalar FMAs. Binary-wide counts
would therefore misclassify the kernels. Conclusions above come from the actual
Iai function symbols and loops; `gcc-stage4-excerpt.asm` preserves a representative
two-K iteration and its register accumulation.

## Compiler Explorer validation

Compiler Explorer compiled the self-contained Iai/mdspan probe with both
compilers and returned the full assembly:

- ARM64 GCC 16.1.0, compiler ID `arm64g1610`.
- ARMv8 Clang 23.1.0, compiler ID `armv8-clang2310`. The emitted version string
  identifies LLVM revision `ea7d852a70e8bdfaf601d6626a760f9771b2c4b4`.

Submitted source is 453587 bytes and selects PROBE=3 (forced staged dispatcher).
It retains dynamic global dimensions and compiles the real Iai implementation.
Other dispatch alternatives also appear in the emitted assembly. This remains an
isolated translation unit, not the external full benchmark driver.

Arguments are `-std=c++23 -O3 -DNDEBUG -mcpu=neoverse-v2 -ffp-contract=fast
-fopenmp-simd`. Compiler Explorer adds its normal assembly/debug flags; its Clang
configuration supplies an AArch64 target/sysroot and GCC 15.2.0 C++ headers.
Compilation requests did not enable execution. These remote results are codegen
checks; the 84 emulated correctness runs above use the local container compilers.

| Remote compiler | First/later stage specializations 1, 2, 4, runtime residual | Calls / vector stack accesses in those functions |
|---|---|---|
| GCC 16.1 | Sixteen NEON `fmla` sites for two K updates | Zero / zero |
| Clang 23.1 | Sixteen NEON `fmla` sites; two-tile specialization has 32 from additional expansion | Zero / zero |

All sixteen examined remote fragment-stage functions have no scalar FMAs. The
arithmetic uses `vN.2d` registers; neither compiler selects SVE `z`-register FMA
for these kernels despite targeting an SVE-capable processor. GCC advances the
A row pointer by 16 bytes and the B pointer by 512 bytes per local iteration;
Clang advances its K induction by two. These match two FP64 K elements and two
32-column B rows. Accumulators stay live across physical K-tile transitions.

Clang's emitted complete and blocked full-fragment functions also each contain
eight NEON vector FMA sites, with no scalar FMA, calls, or vector stack accesses.
GCC's bound blocked fragment plane has eight vector FMA sites and the same clean
function-level checks; other complete arithmetic is fused into `probe`, whose
surrounding dispatch/setup has calls and vector scratch traffic. Do not generalize
staged leaf stack results to the entire dispatcher. Scalar fallback/reference
functions remain present, as expected.

Retained artifacts in the AArch64 directory:

- `*-request.json`: exact submitted source/options; `ce-probe.cpp`: source alone.
- `*-response.json`: complete Compiler Explorer responses, including actual
  compilation options and untruncated assembly.
- `*-ce.s`, `*-kernels.s`, `*-kernel-map.json`: assembly and per-function analysis.
- `*-unroll-excerpt.s`: representative first four-tile reduction loop.
- `analyze-ce.py`: assembly extraction/counting script.

Compiler IDs and versions are also recorded in `ce-compilers.json`. Initial
approval-rejection context is historical; remote compilation is now completed.

No SVE-specific execution backend, policy tuning, or speedup claim follows from
these checks. Hardware validation and full-driver AArch64 builds remain useful
follow-up work.
