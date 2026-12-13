# Stencil execution internals

These notes describe the current single-application executor. Public contracts
and usage are in the [stencil guide](../../../docs/src/api/stencil.md); pattern definitions
are in the [neighborhood reference](../../../docs/src/api/stencil.md#defining-point-sets). See the
[design index](../../README.md) for overall architecture and related docs.

## Operation, preparation and execution

`stencil_operation` is a lightweight synchronous description holding references
to the output, input, neighborhood and opaque updater. Dispatch validates the
admitted interior and overlap contract, then selects an eligible implementation
before any output is modified. Eligibility is separate from execution; there is
no execution-performing `try_stencil_microtiles` fallback.

For ordinary/large-tile execution, `prepare_stencil_host` returns immutable
`stencil_prepared_host` metadata: work geometry, operand strides, tile grid and
source recipes. Static neighborhoods refer to constexpr source/cut tables;
runtime neighborhoods own their tables in the prepared object. The latter
remain fixed-size stack storage. `execute_stencil_host` consumes this description
and `stencil_distribute` assigns the independent blocks to the host resource.

For small storage tiles, the work-plan inspector prepares geometry and outer
strides, `execute_stencil_microtiles` supplies the computational block callback,
and `stencil_distribute_microtiles` handles static/weighted/dynamic ownership.
The native point-displacement recipe also supplies the microtile source/lane
recipe, avoiding a second implementation of signed tile-boundary arithmetic.
Static recipes remain visible inside outlined computational functions.

`stencil_apply` assigns the result of `updater(neighbors)` through the output
accessor in affine, packet, reference and microtile execution. The reference
walker preserves its neighbor-access sequencing. The unit-stride affine,
native packet, and microtile raw-pointer entry points restrict both operands. Microtile fringe
views derive their handles from the same raw pointers as the full spans.
See [value-returning-optimizations.md](value-returning-optimizations.md) for
follow-up store experiments.

A one-point neighborhood at the center covers the full domain. With ordinary
arithmetic operands and identical, exhaustive mappings, dispatch can walk the
two physical spans directly. Evaluation still supplies a one-element neighbor
array to the updater.

These internal descriptions introduce no dynamic allocation, public plan,
expression DSL or asynchronous execution.

Worker partitions are distinct from physical storage tiles. Ordinary affine
views with a common unit-stride axis first divide the admitted interior into
balanced slabs, splitting slower axes first. Each slab then walks its own
cache blocks. The bounded shape search considers a full contiguous row and
prefers longer inner runs when the stencil has an axial halo or one output
plane and its input halo fit within the cache budget. Otherwise it ranks
blocks by useful volume, then contiguous length and estimated footprint.
Pure affine work grids start at the admitted interior origin,
with ceiling-divided admitted lengths for both parallelism checks and actual
work decoding. Native and mixed work grids retain physical zero alignment.
First-axis-contiguous `layout_stride` views use left-major work order. For
ordinary affine operands with `layout_stride` output, dispatch can select a
shared unit-stride axis for the inner loop. Affine block sizing favors that
axis, and each block binds taps in logical coordinate order before permuting
its local loop axes.

Offline experiments can specialize the internal `stencil_experiment_policy`
before instantiation to fix the logical work shape, work/inner traversal order,
ordinary-access eligibility and packet width. A fixed work shape makes affine
and native grids identically zero aligned; physical tile splitting still applies.
`inspect_stencil_work_plan` exposes the selected grid and optional modeled
footprint. `inspect_stencil_address_plan` summarizes static full-tile sources,
spans and fringe volume; these are structural bounds, not measured traffic.
The executor skips the optional inspection-only footprint calculation.

Automatic host stencil plans share a nominal 1-MiB footprint budget.
`IAI_PLC_BUDGET` sets a per-thread limit and `IAI_SLC_BUDGET` sets a limit
divided among the planned threads. When both are valid, the tighter limit
sets the block budget. Large physical tiles can
be split into independent slabs, and neighboring small tiles can share a worker
partition. Selection retains enough independent partitions for the available
OpenMP workers when possible. Grouped execution still visits each physical tile
separately; it never reinterprets a multi-tile rectangle as one affine block.
The footprint bound counts the union of axial halo strips for axis-aligned
footprints and a conservative enclosing halo box for general footprints. These
are bounded, deterministic defaults, independent of hardware cache discovery;
they do not guarantee residency or a universally optimal schedule.

Native source-tile displacements are deduplicated in a bounded adjacency plan.
For example, a 49-point radius-eight three-dimensional axial cross needs seven
source tiles when the physical extent is at least eight. Each owned physical
piece binds valid source bases once using the native outer-grid strides, retaining
original accessor-relative indices. Unused displacements outside the allocation
are not bound on global-boundary pieces. The cache holds up to 128 source bases;
broader footprints use direct arithmetic to establish initial row origins.
Neither path copies elements or allocates heap storage.

Rows follow the output's inner storage order. Point origins are established once
at the beginning of a physical piece. Shared affine offsets advance outer
coordinates; only points crossing a storage-tile boundary adjust their bases.
Sorted per-axis event lists group the affected point IDs, including duplicates.
Crossings and restoration visit these sparse ranges rather than scanning every
point. A piece restores only events strictly between its entry and exit; entry
origins already include entry crossings. Static event metadata is recovered
inside outlined leaves; runtime descriptions are constructed once per call.
The inner loop streams consecutive fringe/middle segments, each with fixed
source tiles. At most 32 static inner spans (affine runs or packets), with at most 1024
point-times-span expansions, are specialized; larger and runtime footprints
use bounded row descriptors. No Cartesian product of cuts across
all axes is instantiated or traversed. Global-interior tiles skip source validity
checks, and global clipping is performed once per physical piece rather than
per generated region. Both execution paths keep global tiled mapping and
source-tile selection outside element loops.

For ordinary arithmetic operands with a shared unit-stride direction, clustered
inner cuts in full compile-time row schedules may use a bounded packet of
consecutive outputs. Each point selects
its accessor index using its known cut and one tile correction; no tiled mapping,
division, or modulo is performed per element. Long affine runs retain their
streaming loop. Packet width follows the compiled SIMD backend (up to 32 bytes),
and the path is limited by point count and point-times-lane code budget. Short
tails, dynamic or clipped rows, incompatible strides, custom accessors and
broad descriptors retain the segment path. Runtime packet cuts prevented SIMD
in large-neighborhood compiler probes, so that experiment was removed. No
neighborhood-sized packet buffer is constructed. Full static rows retain
constant packet coordinates inside the leaf, exposing unaffected contiguous
loads and point-specific cut predicates to the compiler.

For supported nonvolatile arithmetic/default-accessor operands, each tap's
compile-time packet recipe describes one interval or the prefix/suffix around
one physical cut. Constant-lane expansion exposes these intervals to compiler
SLP without a point-by-lane buffer or a different callback type. An outlined
row leaf takes restricted source and destination pointers once per physical piece.
Packet-free descriptions retain the existing executor. Native strides are
recovered from mapping types inside the leaf. Partitions, crossing events,
packet membership and general accessor/runtime/clipped fallbacks are unchanged.

Outlined native pieces recover typed neighborhood metadata and local strides
from their types. The guarded SIMD segment explicitly retains unit steps, so
contiguous input loads do not become generic stride calculations at that boundary.

Each worker owns disjoint output partitions in storage-preferred order. OpenMP
builds use a single `parallel for schedule(static)`; other builds execute the
same work serially. SIMD is authorized only for arithmetic values, ordinary
default accessors, and a shared unit-stride inner direction. Custom accessors
and opaque handles use their original `access` semantics. The fixed origin is
kept as an accessor index, so an accessor with a different `offset_policy` handle
is preserved without converting handles or forming a pointer before storage.

This combines reuse of neighboring rows/tiles within one application with
storage-local traversal. It does not fuse multiple time steps or allocate halo
buffers. More general operand projections, boundary policies, time-step fusion,
and scheduler/device integration can be added under separate contracts.

## Experimental microtile lowering and cache blocks

The opt-in microtile lowering computes eligible small physical tiles as complete
output batches using static source/lane recipes. Its physical tile shape comes
from the layout. Cache macroblocks are scheduled groups of those tiles, not a
second storage mapping. Projected operands retain their initialization, access
and identity semantics; the scheduler owns execution regions.

`inspect_stencil_microtile_work_plan` constructs an active microtile box covering
the admitted interior. One macroblock grid partitions this box, clipping final
blocks. Work enumeration and bounded inner row spans follow the outer mapping;
lanes independently follow the inner mapping. Source taps cross macroblock
boundaries normally. Only global partial microtiles require coordinate fallback.
The CPU executor supplies worker count and OpenMP distribution separately from
the rank-generic integer geometry.

Worker ownership uses useful-output prefix weights over cache-block IDs, including
clipped global tiles. Weighted-static scheduling assigns each actual CPU worker
a contiguous range of cache blocks. Plain static assigns ranges by group count;
dynamic scheduling claims groups on demand. `chunk_by` controls the number of
cache blocks grouped for assignment, independently of cache shape; `grain` is a
legacy alias. Count-based assignment also remains an overflow fallback. A
cache-block function either calls an outlined line helper or inlines that same
computation. This is an inlining experiment, not another architectural layer.
The row kernels restrict both source and destination pointers and check
full-block admission once.

The bounded planner considers streaming, balanced and axis-biased shapes with
a nominal 1-MiB full-footprint budget. Its score accounts for clipped source
coverage, output bytes, span setup and ownership load bounds. The former
slow-slab live-window alternative was retired after the recorded losing screens.
The footprint estimate does not guarantee cache residency. Internal
`stencil_microtile_policy` controls allow
automatic, streaming or fixed shapes; fixed shapes count physical microtiles.
Optional assignment, kernel and grain controls preserve older three-member policy
specializations. The [canonical vocabulary](../architecture.md#canonical-vocabulary-and-normative-language)
defines current component names and maps historical controls. See the
[balanced ownership report](../../../benchmarks/reports/stencil/macroblock-balance-results.md)
for model definitions, limitations and qualification. This geometry can support
future device scheduling, but no GPU executor is implemented here.

The rolling-source extension separates execution
fragment width from physical storage tile volume and prepares bounded source
transitions between successive fragments. Its half-register carry estimate does
not bound total compiler temporary liveness. The
[assembly/counter investigation](../../../benchmarks/reports/stencil/yask-assembly-profile.md)
records the resulting width, stack-traffic and outer-stride limitations and
controlled diagnostic probes; those probes have not changed the production policy.

The subsequent vector-width pass separates stencil vector width into
`host_stencil_vector_policy::VECTOR_BYTES` (derived from target architecture
detection by default, independently of reduction resource policies).
Compiler preference must match the intended width to obtain the measured code
generation. Reduction resources remain independent. Its compact-carry rewrite
was rejected; the existing source-cache execution remains in production.

The subsequent compact-source integration replaces
the fragment's full persistent source cache with selected carried chunks and a
fresh packet for each batch. Advancement consumes that packet without another
field read. The half-register carry bound and existing geometry are unchanged.
It reduces operand traffic at both qualified widths; the remaining reconstruction
shuffle overhead is documented rather than hidden behind another backend option.
