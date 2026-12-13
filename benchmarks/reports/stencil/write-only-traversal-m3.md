# Write-only stencil traversal and staged-store experiment

The middle-axis affine path reduced runtime by about 4.1×, and the
center-only flat path by about 1.9–2.1×, in the two cases below. Batched result
arrays gave mixed results across footprints and compilers. The executor uses
direct stores.

## Setup

- Apple M3, serial execution, FP64 values, standard-library `mdspan`, GCC
  16.2.0 and Clang 23.1.7 with `-std=c++26 -O3 -DNDEBUG -mcpu=native`.
- Baseline `08fd25f` with `iai::out`. The updated build adds the overwrite
  contract, restricted destination pointers, and the two portable traversal
  paths. The staged prototype adds only the result array to the updated build.
- Use a 2048² view for the 2D cross and a 128³ view for each 3D case. Initialize
  the source at physical offset `p` to `(p % 713) / 713.0`, and the destination
  to `-3`. Use a neighbor sum for the unweighted cases, a sum of squares for the
  nonlinear case, and weights of `(tap + 1) / 17.0` from a captured pointer for
  the weighted cases.
- Each sample ran three warmups and then timed ten single-step calls for 2D or
  eight for 3D, excluding allocation. The table gives medians of five samples
  with rotated execution order. Compare final output sums across builds.

## Traversal

The radius-one axial stencil uses affine input strides `{128, 1, 16384}`.
The shared-axis case uses the same strides for output. The conflicting-axis
control uses output strides `{16384, 128, 1}`. The center-only case uses
matching `layout_rtr<8, 8, 8>` mappings and returns the center value through
a one-element neighbor array.

| Case | GCC baseline (ms) | GCC updated (ms) | Clang baseline (ms) | Clang updated (ms) |
| --- | ---: | ---: | ---: | ---: |
| Middle-axis unit stride, 3D axial r=1 | 11.737 | 2.885 | 11.567 | 2.852 |
| Conflicting unit-stride axes, 3D axial r=1 | 5.999 | 6.013 | 5.742 | 5.767 |
| Dense tiled center only | 0.681 | 0.318 | 0.612 | 0.316 |

## Staging

The prototype evaluated up to eight nonthrowing lanes into an array of output
scalars before committing the stores. Standard native layouts use
`layout_rtr<8, 8>` or `layout_rtr<8, 8, 8>`. The folded runs opt in to microtiles
with `layout_rtl<2, 4>` or `layout_rtl<2, 4, 1>`. The comparison isolates
staging from pointer restriction. Entries are elapsed-time deltas relative to
the updated direct stores. Negative values favor staging.

| Case | GCC native | GCC folded | Clang native | Clang folded |
| --- | ---: | ---: | ---: | ---: |
| 2D cross | +1.2% | −0.3% | +0.1% | +0.2% |
| 3D axial r=1 | +1.5% | −4.8% | +0.9% | −3.6% |
| 3D axial r=8, weighted | −5.2% | −5.4% | −5.9% | +1.8% |
| 3D box r=1, weighted | 0.0% | +1.7% | 0.0% | +1.5% |
| 3D nonlinear | +0.5% | +1.2% | −1.0% | +2.3% |
| 3D axial r=1, weighted | −0.5% | −4.6% | −0.1% | +0.1% |

The radius-eight native case showed gains on both compilers. On folded
layouts the same stencil changed direction across compilers, and the box
regressed on both. In the native radius-eight packet leaf, each compiler
retained the same static count of vector-store and SIMD-to-stack store
instructions, so the timings do not establish a spill reduction. The
potentially throwing callback form stays on the direct path under the
prototype's conservative eligibility rule.

## Restricted-pointer code generation

A separate probe captures a runtime pointer to three immutable weights. It
uses a seven-tap row neighborhood with clustered cuts on `layout_rtr<2, 8>`
and a radius-one axial stencil on `layout_rtl<2, 4, 1>`. Clang IR changes the
destination parameter to `noalias` in both outlined leaves. In the packet
probe both compilers emitted additional 128-bit store sites in the updated
build. The result depends on the kernel and compiler. In particular, Clang
still emitted scalar stores in the outlined folded block, and some packet
coefficient loads stayed inside their loop.
