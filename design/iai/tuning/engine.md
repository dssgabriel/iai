# RFC 54: Iai tuning engine and storage recommendations

- **Tracking issue:** [#54](https://github.com/dssgabriel/iai/issues/54) (related: [#24](https://github.com/dssgabriel/iai/issues/24))
- **Status:** The initial exact-shape reduction storage query is implemented.
  The remaining interfaces and calibration workflow are proposed.
  [Implemented storage query](../../../docs/src/api/tuning.md)
- **Scope:** Compile-time host tuning, offline calibration, and optional runtime selection.
- **Primary consumers:** Existing native-tiled reductions; subsequently other Iai executors.
- **Related design:** [Iai architecture](../architecture.md), [current policies](../md-reduce/cache-budgets.md).

## 1. Purpose and decisions

Provide an independently maintainable `iai::tuning` module that recommends
execution parameters and, before allocation, compatible physical storage tile
sizes. Existing Iai algorithms consume its decisions through typed adapters.
The semantic algorithms and optimized executors remain responsible for executing
the operation correctly; the tuning engine neither executes user updates nor
owns operand storage.

The preferred path is:

1. Describe a target and workload using types and constant data.
2. Generate and validate a bounded set of configurations at compile time.
3. Use a calibrated profile, or a deterministic analytical model, to select one.
4. Instantiate layouts and executors with the selected constants.

Offline calibration can compile and measure alternatives and emit a profile
header. Runtime selection is optional and restricted to a bounded collection of
compiled variants. Ordinary algorithm calls MUST NOT launch a tuning search,
compile code, query the operating system, parse profiles, or benchmark user data.

The key words MUST, SHOULD, and MAY are normative. API examples specify intended
capabilities; exact spellings are finalized in work package T1 before consumers
are implemented.

### Required properties

- Prefer constant evaluation and template specialization wherever inputs permit.
- Keep physical tiles, register fragments, reduction stages, cache blocks, and
  parallel work assignments distinct, but select them jointly when profitable.
- Derive choices from projections, mappings, types, extents, operation properties,
  executor capabilities, and target resources; never identify a kernel by name.
- Preserve existing `in`, `out`, `inout`, and ordinary updater lambdas.
- Support fixed existing storage as well as recommendations for new allocations.
- Keep correctness independent of calibration, target detection, and model quality.
- Add no dispatch, allocation, profile lookup, or abstraction calls inside hot
  loops. The fully static path MUST require no runtime recommendation work.
- Retain explicit overrides, deterministic fallback, and inspectable decisions.

### Initial non-goals

No JIT, online exploration, implicit packing or layout conversion, storage-owning
container, arbitrary mapping optimization, ML training infrastructure, GPU tuning,
or general scheduler framework. Existing optimized CPU reduction paths are the
first integration. Future maps, stencils, affine layouts, and device executors
may register their own capabilities; this RFC does not imply they already exist.
SVE and other variable-vector-length execution need a separate capability model;
the first implementation must not pretend that a fixed-width recommendation
provides a vector-length-agnostic executor.

## 2. Current implementation and migration boundary

The current implementation already supplies useful mechanisms:

- `detail/native_tiled_execution_policy.hpp`: static fragment dimensions, vector
  bytes, register budget, K unroll, stage and cache budgets, and minimum work.
- `detail/native_tiled_reduce_policy.hpp`: bounded candidates and scalar,
  complete, blocked, and staged dispatch.
- `detail/native_tiled_cache_block.hpp`: projected footprints and block metrics.
- Fragment/staged executors: static physical extents, specialized full and tail
  fragments, projected tile binding, and register-resident stage accumulation.
- Benchmark controls: independently force execution paths and physical GEMM tiles.

These are implementation inputs, not a requirement to preserve every heuristic.
The first migration MUST preserve default selection behavior and existing policy
overrides. Later model changes are separately measured and reviewed. In particular,
an extraction and a default-policy change must be distinguishable in results.

Current defaults are resource estimates, not hardware detection: AVX uses a
32-byte vector policy, fragment rows are four, unroll is two, and stage/cache
budgets are 256 KiB. The current descriptor cache permits at most 64 bound tiles
per operand. Executor capability descriptors MUST expose actual limits, including
supported unroll factors and stage specializations, rather than duplicating magic
numbers in the tuner. A budget is a selection constraint, not a semantic promise
that a hardware cache can hold or retain a working set.

This RFC elaborates Phase 7 of the main design while using the Phase 2 policy
boundary. It does not require completion of unrelated backend phases first.

## 3. Module structure and dependency rules

Suggested ownership:

```text
include/iai/tuning.hpp                  lightweight public umbrella
include/iai/tuning/
  descriptor.hpp                       workload, target, constraints, capabilities
  configuration.hpp                    typed results, validity, provenance
  recommend.hpp                        bounded constant-evaluable selection
  profile.hpp                          generated/static profile contracts
  detail/                              candidate generation and cost models
include/iai/detail/
  tuning_native_reduce.hpp             binding/mapping-to-tuning adapter
include/iai/tuning/runtime.hpp          optional discovery/variant interface
src/iai/tuning/                         optional platform discovery implementation
tools/iai-tune/                         offline runner, schemas, profile generator
tests/iai/tuning/                       standalone model and contract tests
benchmarks/iai_tuning/                  calibration and overhead probes
```

```mermaid
flowchart LR
    Bindings["Bindings and mapping traits"] --> Adapter["Algorithm adapter"]
    Adapter --> Descriptor["Workload descriptor"]
    Descriptor --> Select["Compile-time candidate selection"]
    Select --> Result["Recommended extents and policy values"]
```

The core MUST depend only on standard C++ facilities and small independent value
types. It MUST NOT include native executors, OpenMP runtime headers, platform
discovery libraries, benchmark frameworks, or profile parsers. Mapping traits
are translated into descriptors by the algorithm adapter; recommendations return
extents and policy values rather than owning or defining `layout_tiled` mappings.
This prevents a circular dependency between layout analysis, tuning, and execution.

Expose a header-only CMake target `iai::tuning`; `iai::iai` uses it transitively.
An optional `iai::tuning_runtime` target contains discovery support. Build the
calibration tools only through an explicit option. Consuming the core, including
its installed package, MUST NOT fetch calibration or discovery dependencies.

The module is a source/API boundary, not a virtual interface. Descriptors and
configuration types use fixed-size aggregates, template parameters, and constexpr
functions. Dynamic calibration records and file I/O stay in tooling.
Target/profile choices SHOULD be explicit types. Do not introduce per-translation-
unit macros that give the same inline specialization different definitions.
Applications using multiple profiles must instantiate distinct configuration types.

## 4. Inputs and contracts

### 4.1 Workload descriptor

Describe the operation structurally:

- Axis IDs and operand projections, including broadcasts and reduction axes.
- Input, output, and accumulator types/sizes; input count; `out` versus `inout`.
- Supported mapping family, axis order, known strides/alignment, and accessor
  capabilities. Unknown facts remain unknown; the tuner must not invent promises.
- Physical extents when storage exists; permitted mapping families and extent
  constraints when storage is being recommended.
- Exact logical dimensions, dynamic dimensions, or explicit shape classes.
- Execution context: backend, active worker count or range, placement class,
  cache-sharing groups, and optional NUMA locality information.
- Numerical and ordering restrictions inherited from the semantic executor.
- Optional arithmetic cost properties supplied explicitly by a consumer.

An opaque updater cannot be reliably classified as an FMA by inspecting its type.
The default model MUST use generic structural costs; stronger arithmetic models
require explicit truthful properties or empirical specialization for that exact
workload. Calibration wrappers can contain ordinary call-site lambdas. No named
GEMM updater or lambda recognition is required in the public algorithm API.

Shape classes state their bounds and relevant divisibility properties. A measured
point does not automatically represent all dimensions in its class. Missing
information lowers recommendation specificity rather than creating hidden runtime
assumptions. Fixed storage is always authoritative.

### 4.2 Target descriptor

Represent the compilation target separately from the detected execution host:

- ISA requirements and enabled features, supported vector widths, and usable
  vector/general-purpose registers where modeled.
- Optional instruction latency/throughput estimates, load/store and broadcast
  limits, and memory bandwidth estimates, each with an unknown state.
- Cache levels, capacities, line sizes, optional associativity and TLB data,
  sharing topology, and usable-budget policy.
- Compiler/toolchain identity and codegen options for calibrated profiles.

ISA availability is not the compiler's selected vector width. The current
`VECTOR_BYTES` controls shape modeling; it does not force vector instructions.
Profiles MUST distinguish intended and observed width. Width-enforcing build
options or specialized codegen mechanisms require separate compatible variants.
Instruction-resource estimates may come from explicit target tables or calibration;
portable discovery is not assumed to reveal execution-port counts or throughput.

Cross compilation MUST use an explicit target descriptor and must never silently
substitute the build host. Unknown targets use conservative portable information.
Runtime ISA guards must account for operating-system support for vector state
where required. Heterogeneous worker pools require a common compatible target or
explicit separately managed variants; a single fast core's profile is insufficient.

### 4.3 Constraints and executor capabilities

Separate hard correctness/capability constraints from soft performance estimates.
Hard checks include positive representable extents, checked footprint arithmetic,
mapping support, compatible shared-axis tile extents, current native divisibility,
required ISA, supported fragment/vector direction, descriptor capacity, and legal
unroll values. Custom accessor and aliasing contracts must remain unchanged.

Cache and register models prune candidates, but an inaccurate model cannot make
execution undefined. In particular, estimated register use is not a correctness
proof against spills. An oversized minimum physical footprint can select a valid
direct fallback even when no candidate fits the preferred cache budget.

Constraints can pin physical extents, execution choices, permitted candidates,
memory overhead, minimum work, maximum compiled variants, and search/build budgets.
An explicitly requested invalid configuration produces a useful diagnostic;
an automatic recommendation may fall back only to a semantically valid choice.

## 5. Recommendation interfaces

Two operations share the same descriptors, validation, candidate representation,
and profile format:

| Query | Fixed inputs | Result |
|---|---|---|
| `recommend_execution` | Existing storage mappings and physical tiles | Compatible executor configuration |
| `recommend_storage` | Workload projections, types, layout constraints | Joint physical tile extents and executor configuration |

Provide constexpr implementations and consteval convenience entry points. All
static descriptors MUST be evaluable without dynamic allocation or runtime state.
A query result contains configuration values, validity/applicability predicates,
provenance, and optional compact reason codes. Verbose explanation is a separate
diagnostic utility and need not enter an application binary.

An executable configuration identifies the executor path, vector/fragment shape,
local unroll, reduction-stage shape, output-block shape, and supported traversal
choices, together with its storage signature and applicability. Constant payloads
used as non-type template arguments must meet C++ structural-type requirements;
diagnostic strings or owning metadata must not prevent template use. Separate
exact selected values from budgets used to discover them. An adapter MUST NOT
silently rerun an unrelated heuristic and execute a different candidate from the
one calibrated. For a dynamic shape class, the configuration can instead identify
a bounded deterministic selection rule whose identity is recorded in measurements.

The initial query takes an exact arithmetic reduction workload and an explicit
list of native storage candidates. It returns per-operand layout types as well
as the selected schedule. `use<config>()` is an empty compile-time selection
tag for `md_reduce`. The native adapter validates the supplied bindings and
passes the selected block directly to the executor. It checks any dynamic
extents once at the operation boundary. [Compile-time example](../../../docs/src/api/tuning.md)

The ordinary `md_reduce` path builds a descriptor from bindings, queries the same
engine, and passes selected values to existing executors. Known physical extents,
fragment dimensions, and unroll factors remain template constants. If only global
dimensions are dynamic, either evaluate a small fixed-policy schedule selector or
choose among an explicitly bounded compiled variant set. Runtime values MUST NOT
turn statically known leaf-loop bounds into dynamic array loads.

Selection precedence is: validated explicit configuration; compatible explicitly
supplied calibrated profile; deterministic target model; portable fallback.
A profile may supply candidates outside its measured applicability range, but
those candidates must be revalidated and described as modeled, not measured wins.

## 6. Physical storage recommendations

### Joint operation-level selection

Select axis tile extents for the complete operand set, then project them into
each operand's mapping. Do not optimize A, B, and C independently. Shared-axis
physical extents must agree wherever the native executor requires them. Evaluate
each storage candidate with compatible fragments, stages, cache blocks, and
traversal choices; the best storage-only footprint need not yield the best kernel.

The initial storage search supports existing native mapping families and explicit
bounded physical-extent candidate sets. Axis choices are structural, including
batch and multiple reduction axes. Physical tile size never determines a cache
block or fragment by implicit equality.

For exact dimensions, enforce the current positive/divisible native mapping
contract. For a shape class, guarantee divisibility for the declared domain or
return a conditional recommendation with an explicit runtime predicate and valid
fallback. Do not silently pad, change logical dimensions, or manufacture an invalid
native mdspan. If no candidate is legal, return `no_legal_configuration` with
reasons; a scalar executor cannot repair an invalid storage mapping.

### Allocation and runtime selection

The query returns metadata. Allocation, construction, conversion, and lifetime
remain application responsibilities. Existing allocations retain their physical
tiles and use `recommend_execution`.

Optional runtime storage selection MUST occur before allocation. A typed visitor
can expose a chosen precompiled configuration to a generic callback that constructs
the corresponding concrete layout types. C++ cannot make a new static layout type
from an arbitrary runtime integer without compilation. Variant counts and binary
size must therefore remain bounded. The resulting application-owned object retains
its configuration; later execution adapts to that storage rather than changing it.

### Shared-storage workloads

Support an extension descriptor for multiple operations that share allocations,
with use counts/weights, allocation identity, axis correspondence, and permitted
conversions. Minimize expected total cost across operations plus explicitly
included construction/conversion costs. With conversions forbidden, recommend one
compatible storage choice and operation-specific execution configurations.

For the first milestone, one operation is required. Multi-operation recommendation
is a later work package, but descriptor/profile versioning must leave room for it.
No current Iai algorithm gains storage ownership through this extension.

## 7. Candidate generation and cost model

Use a hierarchy that controls compilation cost:

1. Validate descriptors and enumerate permitted physical layouts when requested.
2. Generate fragment shapes and bounded unroll values compatible with each layout.
3. Generate reduction stages, independent output-axis blocks, and traversal choices.
4. Prune hard-invalid candidates and model-dominated alternatives.
5. Rank a bounded shortlist; optionally calibrate it offline.

Avoid the full Cartesian product at high rank. Use deterministic bounded expansion
or a beam, preserve the existing conservative configuration in the candidate set,
deduplicate after clamping, and break ties reproducibly. Publish limits on candidate
count, constexpr work, retained variants, and compile time. Searches that reach a
limit return the best valid retained candidate plus a truncation reason.

The model SHOULD account for:

- Independent vector accumulator chains, operand/temporary register needs, and
  load/broadcast throughput. When instruction data is known, latency times issue
  rate provides a rough lower bound on chains needed to hide latency, not a proof
  of attainable performance. Unrolling one accumulator does not create a new chain.
- Distinct projected input regions rather than nominal block volume, per-type
  bytes, native strides, and physical tile-boundary costs.
- `out` first-stage identity initialization, `inout` loads, subsequent partial
  output loads/stores, and output ownership.
- Cache residency at the relevant sharing level, concurrent worker footprints,
  conservative usable capacity, and optional associativity/TLB penalties.
- Mapping-derived input invariance and output traversal, reduction-axis order,
  available parallel work, thread count, and boundary/tail frequency.
- Binding overhead, variant/code size, and short-operation selection overhead.

Restrict schedule transformations to those already semantically authorized by the
executor. A tuner must not invent reassociation, split reductions across workers,
or introduce multiple partial accumulators solely to improve instruction overlap.

The baseline objective is estimated operation latency; workload suites use an
explicit weighted objective with regression constraints. A calibration result is
"best measured among these valid candidates," never a global optimality claim.
Declare suite weights, warm/cold-cache methodology, reference configuration,
minimum convincing improvement, and permitted per-case regression before the run.
The runner records these settings; it must not choose thresholds after seeing
which configuration wins. No universal numerical threshold is imposed across
machines with different measurement noise.

## 8. Offline calibration and profile artifacts

Provide a standalone tool with resumable stages: describe target/workloads,
generate candidates, compile, validate, measure, rank, and emit. Work items and
their outputs need stable IDs so independent workers can compile/measure disjoint
candidate sets and merge records deterministically. Do not run competing timing
jobs on shared cores while treating those measurements as isolated.

The runner MUST:

1. Capture source revision/content identity, descriptor and capability versions,
   compiler/version/flags, target ISA, CPU identity, topology, thread placement,
   dimensions, layouts, value types, and numerical mode.
2. Compile actual Iai calls using the candidate configuration. Separate physical
   layout experiments from fixed-storage execution experiments in the report.
3. Validate each candidate with signed nonuniform data, independent expected
   results, tails, and relevant `out`/`inout` cases. Restore inputs/output state
   between repeated runs when the operation requires it.
4. Measure optimized unchecked binaries separately from correctness builds.
   Exclude allocation, compilation, and conversion unless the declared objective
   includes them; include invocation/selection overhead for operation latency.
5. Use repeated trials, controlled worker placement where supported, randomized
   or interleaved candidate order, and bracketing reference runs. Record dispersion
   and drift; inconclusive differences do not justify replacing a default.
6. Validate on held-out dimensions and multiple workload families. Include small,
   rectangular, long/short-reduction, cache-crossing, and multithreaded cases.
7. Optionally collect assembly and performance counters. Missing counter access
   does not block tuning; codegen and timing evidence remain separately identified.
8. Bound wall time, compilation concurrency, candidate count, disk usage, and
   variant count. Failed or interrupted candidates remain failed/incomplete,
   never performance winners.

Hardware discovery is read-only. Tools must not silently change governors,
frequency limits, SMT state, or host configuration. Record unavailable controls.
Cross-compiled binaries may run on a separate target through an explicit user
workflow; compilation-host measurements are not substituted for target results.

Emit both machine-readable records and a compact generated C++ profile header.
Records include all candidates, validity failures, timings, environment, selected
configurations, applicability, model version, and measured/modeled provenance.
Headers contain only application-relevant constant tables/types and identity data;
raw timings and verbose reasons can remain in the report.

Compatibility has two levels: hard legality (ISA, types, layouts, executor support,
semantics) and performance applicability (compiler, flags, workload range, placement,
calibration identity). Hard mismatches reject the candidate. Performance mismatches
select a modeled/default result and expose why the measured recommendation was not
used. Anonymous callable type names alone are not persistent workload IDs; tooling
uses an explicit workload identifier plus source/build identity. Profiles are
versioned, reproducible artifacts, not mutable process-global state.

## 9. Optional runtime facilities

Discovery and selection are opt-in facilities outside the core. Applications can
supply an execution context or request discovery once during initialization.
Discovery results and compiled profile tables are passed explicitly; no mandatory
global cache, environment-variable lookup, or file read is introduced by `md_reduce`.

Runtime selection returns a configuration/variant ID and applicability status, or
visits a typed variant. Dispatch happens once per operation, or is amortized in
an application-owned prepared selection. A prepared selection's key includes
storage signature, shape domain, worker context, and profile identity. Changed
assumptions trigger revalidation. There is no promise of zero dispatch cost for
runtime selection; measure it against direct invocation.

Compatible variants may share the same ISA with different fragment/unroll values.
Variants requiring different compiler target options must be isolated so the
portable selector cannot execute unsupported instructions before a guard.

## 10. Overhead and verification requirements

The module boundary is accepted only with evidence:

- Compile a direct-policy call and an equivalent tuning-selected call with the
  same compiler/options. Confirm equivalent hot-loop structure, vector width,
  accumulator behavior, and no additional calls, branches, loads, or spills
  attributable to the tuning boundary. Byte-identical binaries are not required.
- Test constant evaluation with `static_assert`; the static query must leave no
  runtime selection code or dynamic initialization in the instantiated path.
- Test separate translation units and installed headers without LTO. Module
  decoupling must not depend on whole-program optimization to erase dispatch.
- Measure compilation time, peak compiler memory, object/text size, and template
  variant count against the direct implementation. Set and report configurable
  build budgets rather than silently expanding every parameter combination.
- For dynamic dimensions, compare selection overhead and total latency with the
  current bounded selector, including very small problems. For runtime variants,
  report direct versus dispatched latency separately.
- Use synthetic target models for portable tests. Cover unknown resources,
  overflow, incompatible profiles, shared caches, varying worker counts, storage
  divisibility, candidate truncation, and deterministic ties.
- Preserve reduction correctness across all supported layouts, broadcasts, mixed
  types, multiple reduction axes, custom accessors, aliased read-only inputs,
  fragment/stage tails, and forced execution paths. Output non-aliasing remains
  governed by the existing contract, not by tuning assumptions.

No fixed speedup is an acceptance requirement. A generated profile is promoted
only when controlled measurements support its advertised applicability and
regression limits. If no candidate clearly improves on the default, keep it.

## 11. Agent implementation work packages

Each package has bounded ownership and reviewable artifacts. Agents must read the
current tree and preserve unrelated work; historical reports may describe older
selectors. Do not combine a tuning extraction, executor rewrite, and target-default
change in one opaque patch. Shared interfaces are agreed in T1 before parallel work.

| ID | Work and ownership | Depends on | Completion evidence |
|---|---|---|---|
| T1 | Define descriptors, configuration/result contracts, capability adapter boundary, public query/tag signatures, schema versions, and CMake ownership. Own public core headers and a compilable example. | None | Static construction/validation tests; agreed unknown/failure states; no executor/platform dependency in the core. |
| T2 | Extract existing bounded selection and metrics behind the core/adapters without changing defaults. Own native reduction adapter and integration points. | T1 | Existing forced/default paths and policy overrides pass; selection parity on a synthetic shape suite; no extra hot-loop work. |
| T3 | Implement hardware model, checked arithmetic, bounded candidate generation, ranking, and diagnostics. Own model internals. | T1; parity baseline from T2 before default changes | Deterministic injected-target tests, search bounds, resource/parallelism tests, compile-time evaluation, documented cost assumptions. |
| T4 | Implement joint storage/execution recommendations, layout compatibility and dynamic applicability. Own storage query and examples. | T1, T3 | A/B/C example compiles using recommended extents; multiple-axis/broadcast/left-layout tests; invalid/non-divisible domains rejected; fixed storage unchanged. |
| T5 | Build standalone candidate compiler/runner and result schema; initially use explicit target descriptors. Own `tools/iai-tune` and calibration harness. | T1; T2 for real calls | Resumable bounded sweep, correctness-before-timing, drift reporting, deterministic record merging, no competing measurements by default. |
| T6 | Implement profile generation, matching, invalidation, and generated-header consumption. Own profile tooling and headers. | T1, T5; T3 for modeled fallback | Round-trip records/header tests, reproducible output, mismatch tests, static profile selection and installed consumer example. |
| T7 | Add optional host discovery and bounded runtime variant/prepared-selection support. Own optional runtime target. | T1, T2, T6; T4 for storage visitor | Mocked topology tests; ISA/OS guards; cross-target safety; measured dispatch overhead; no runtime dependency added to static consumers. |
| T8 | Establish correctness, codegen, compile-cost, and controlled performance gates. Own dedicated verification scripts/probes and results. | Begins after T1; integrates T2–T7 incrementally | Direct-versus-selected evidence for GCC/Clang where available; fixed-storage and joint-storage reports; GEMV and contraction regression coverage. |
| T9 | Add weighted shared-storage workload recommendations and lifetime/conversion accounting. Own workload-set extension. | T4, T6, T8 | Two operations sharing storage, conflicting preferences, explicit conversion accounting, and per-operation execution policies validated. |

After T1, T2, T3, T5, and the T8 harness can proceed independently with agreed
fixtures. T4 follows candidate/model support; T6 follows the record schema; T7
is deliberately later than the usable static/offline path. T9 is a follow-on,
not a prerequisite for the first useful release. Integration ownership for
`include/iai/CMakeLists.txt`, root options, and native dispatch belongs to T2;
other packages provide changes through that owner to avoid conflicting edits.

### Milestones

1. **M1 — Independent core:** T1/T2 and initial T8. Existing behavior uses the
   module, with equivalent generated hot loops and no new runtime dependency.
2. **M2 — Compile-time recommendations:** T3/T4. Explicit targets can select
   storage and execution together; the ordinary fixed-storage path remains valid.
3. **M3 — Calibrated profiles:** T5/T6 and full T8. A repeatable tool emits a
   profile used by an installed consumer with zero runtime recommendation work.
4. **M4 — Optional deployment selection:** T7 with its T8 gates. Unknown runtime
   hardware/dimensions can choose among bounded compatible compiled variants.
5. **M5 — Shared-storage optimization:** T9. Multiple consumers influence the
   allocation recommendation without changing Iai's storage ownership rules.

## 12. Definition of done for the initial release

M1–M3 are complete when a user can describe a target and workload, optionally run
offline calibration, query physical tile sizes at compile time, construct native
mdspans, and execute with the matching static policy through the public interface.
An existing user can also keep their storage and unchanged `md_reduce` expression.

The release includes installed headers/targets, a static storage example, a
fixed-storage example, synthetic-target tests, profile schema/versioning and
reproduction instructions, current API documentation, and the direct-versus-tuned
codegen/build-cost report. Optional tooling remains optional. Any measured speedup
states its machine, compiler, workload, and comparison baseline. Runtime discovery,
ML, GPU work, or changes to allocation ownership cannot be used to delay this
compile-time-first deliverable.
