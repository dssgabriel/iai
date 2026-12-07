# Physical tiled storage (`layout_tiled`)

`layout_tiled` formalizes rank-generic physical tiled storage as custom `std::mdspan` layout policies.
Beyond mapping coordinates to offsets, its mappings expose **structural properties**—packedness, constant-stride axes, and tile-local view collapse—that allow an execution layer such as `iai` to eliminate division and modulo arithmetic from inner loops while operating on caller-owned views.

For exact C++ signatures and constraints, see the [Tiled layouts API reference](../api/layout-tiled.md) and [Slicing tiled views](../api/submdspan.md).

---

## Coordinate decomposition and packed tiles

Let $\mathbf{e} = (e_0, \dots, e_{d-1})$ be the logical shape and $\mathbf{t} = (t_0, \dots, t_{d-1})$ be the positive compile-time tile shape of a rank-$d$ ($d \ge 1$) array.
In `layout_tiled`'s packed model, every logical extent is a multiple of its tile extent ($t_a \mid e_a$), yielding:

- a rectangular **tile-level grid** of shape $\mathbf{n} = (n_0, \dots, n_{d-1})$ with $n_a = e_a / t_a$, and
- a uniform **tile volume** $V = \prod_{a=0}^{d-1} t_a$.

Euclidean division splits every valid logical coordinate $\mathbf{i} \in \mathcal{I}$ into a **tile-level coordinate** $\mathbf{q}$ and a **tile-local coordinate** $\mathbf{r}$:

$$
q_a = \lfloor i_a / t_a \rfloor, \qquad r_a = i_a \bmod t_a, \qquad i_a = t_a q_a + r_a.
$$

Because $0 \le q_a < n_a$ and $0 \le r_a < t_a$, this establishes a one-to-one correspondence between $\mathcal{I}$ and pairs $(\mathbf{q}, \mathbf{r})$.

**Worked 3D example:** For an array of shape $(8, 6, 12)$ with tile shape $(2, 3, 4)$, the tile grid has shape $(4, 2, 3)$ and volume $V = 24$.
Logical index $(5, 4, 10)$ decomposes into tile coordinate $\mathbf{q} = (2, 1, 2)$ and tile-local coordinate $\mathbf{r} = (1, 1, 2)$.

### Why tile extents are compile-time parameters

Passing `TileExtents...` as template arguments—while keeping logical `Extents` static, dynamic, or mixed—is critical for code generation:

- Power-of-two tile extents compile `divmod` directly to bit shifts and masks (`>>`, `&`).
- Non-power-of-two tile extents (e.g., `<6, 8>` or `<24, 24>`) compile to unsigned magic multiplications with **zero hardware `udiv`/`sdiv` instructions**.
- Static inner tile bounds let compilers and `iai` unroll, strength-reduce, and vectorize tile-local loops.

### The boundary-tile trade-off

Scientific grids (such as $N + 2$ ghost-padded domains) frequently have extents not divisible by a preferred tile size.
Relaxing $t_a \mid e_a$ introduces a three-way trade-off:

| Strategy | Contiguity & indexing | Trade-off |
| :--- | :--- | :--- |
| **Packed full tiles ($t_a \mid e_a$)** | Exact exhaustiveness, uniform tile volume $V$, branchless tile origins $V \cdot G(\mathbf{q}; \mathbf{n})$. | Requires divisible logical extents, explicit boundary peeling, or slicing. |
| **Padded tiles ($n_a = \lceil e_a / t_a \rceil$)** | Uniform volume $V$ and simple offset arithmetic. | Allocates unused padding slots, breaking exhaustiveness and requiring masking/neutral initialization in reductions and halos. |
| **Ragged boundary tiles** | Zero padding waste. | Boundary tiles have smaller volumes than $V$, breaking closed-form tile origins and introducing boundary branches. |

`layout_tiled` adopts **packed full tiles** for its four base policies so that every tile has a uniform closed-form origin and exact bijection.
Subregions whose extents do not divide $\mathbf{t}$—such as interior domains of a ghost-padded grid—are represented without copying via `std::submdspan` and [`layout_tiled_strided`](#slicing-and-piecewise-affine-geometry), or converted explicitly via [`iai::md_copy`](../api/md-map.md#iaimd_copy).

---

## The four storage-order families

The storage order **across tiles** ($G$) is chosen independently of the storage order **within each tile** ($U$).
For a coordinate tuple $\mathbf{x}$ in a domain of shape $\mathbf{s}$ and rank $d$, the standard right (row-major in 2D) and left (column-major in 2D) linearizations are:

$$
R(\mathbf{x}; \mathbf{s}) = \sum_{a=0}^{d-1} x_a \prod_{b=a+1}^{d-1} s_b,
\qquad
L(\mathbf{x}; \mathbf{s}) = \sum_{a=0}^{d-1} x_a \prod_{b=0}^{a-1} s_b,
$$

where an empty product equals $1$.
Right order varies axis $d - 1$ fastest (unit stride); left order varies axis $0$ fastest.

Choosing $G, U \in \{R, L\}$ defines the **single-level packed tiled mapping**:

$$
m(\mathbf{i}) = \underbrace{V \cdot G(\mathbf{q}; \mathbf{n})}_{\text{outer contribution (tile origin)}} + \underbrace{U(\mathbf{r}; \mathbf{t})}_{\text{inner contribution (tile-local offset)}}.
$$

Naming $G$ first and $U$ second yields the four policies in `layout_tiled`:

| Policy | Outer order $G$ | Inner order $U$ | Offset of `(1, 4)` in `(4, 6)` with `(2, 3)` tiles | Hardware role |
| :--- | :--- | :--- | :---: | :--- |
| `layout_rtr<T...>` | Right ($R$) | Right ($R$) | `6 + 4 = 10` | Row-major tiles and row-major elements; natural match for row-wise SIMD and C-order panels. |
| `layout_rtl<T...>` | Right ($R$) | Left ($L$) | `6 + 3 = 9` | Row-major tile strips with column-major inner vectors (e.g., YASK-style vector folding `rtl<2, 4, 1>`, constant stride on axis $d - 1$). |
| `layout_ltr<T...>` | Left ($L$) | Right ($R$) | `12 + 4 = 16` | Column-major tile strips with row-major inner vectors (constant stride on axis $0$). |
| `layout_ltl<T...>` | Left ($L$) | Left ($L$) | `12 + 3 = 15` | Column-major tiles and column-major elements; natural match for Fortran-order algorithms. |

In the $(4, 6)$ example with $(2, 3)$ tiles ($V = 6$, tile grid $(2, 2)$), logical index $(1, 4)$ decomposes into $\mathbf{q} = (0, 1)$ and $\mathbf{r} = (1, 1)$: changing $G$ shifts the tile origin between `6` (right) and `12` (left), while changing $U$ shifts the intra-tile offset between `4` (right) and `3` (left).

<figure class="iai-figure" markdown="1">
![Four tiled storage orders for a 4x6 array with 2x3 tiles](../diagrams/tiled-orders-light.svg){ .iai-img-light }
![Four tiled storage orders for a 4x6 array with 2x3 tiles](../diagrams/tiled-orders-dark.svg){ .iai-img-dark }
<figcaption>Linear element offsets for all four <code>layout_tiled</code> policies on a 4 × 6 array with 2 × 3 tiles. Heavy colored borders delimit physical tiles; the highlighted cell marks logical index <code>(1, 4)</code> at offsets <code>10</code>, <code>9</code>, <code>16</code>, and <code>15</code>.</figcaption>
</figure>

The two order choices control distinct hardware mechanisms:

- **Tile-local order ($U$)** selects which logical axis carries unit stride inside every tile, directly governing contiguous CPU SIMD loads and coalesced GPU warp transactions.
- **Tile-level order ($G$)** selects which neighboring tiles sit adjacent in memory, governing cross-tile hardware prefetching, TLB locality along tile strips, and physical proximity of halo faces.
- **Mixed orders (`layout_rtl` and `layout_ltr`)** pair opposite fastest axes at the two levels so that the slowest tile-local axis coincides with the fastest tile-level axis—producing a globally constant stride across tile boundaries along that axis.

---

## Three execution-relevant structural properties

A tiled mapping is useful to an execution planner not merely because it computes offsets, but because it guarantees three algebraic properties:

### 1. Packed bijection

Under $t_a \mid e_a$, every base tiled mapping $m$ is a **bijection** between $\mathcal{I}$ and $[0, \prod_a e_a) \cap \mathbb{Z}$ (`is_unique() == true`, `is_exhaustive() == true`).
Each tile index $k = G(\mathbf{q}; \mathbf{n})$ owns a disjoint contiguous interval $[V k, V(k + 1))$.
This guarantees zero padding waste and allows parallel workers assigned distinct tiles to write concurrently without false aliasing or synchronization.

### 2. Constant-stride axis (fast-dimension collapse)

Let $p$ be the fastest axis of the outer order $G$ ($p = d - 1$ for `layout_r*`, $p = 0$ for `layout_l*`), and let $s_p = \text{tstride}(p)$ be its stride inside a tile.
Whenever

$$
t_p \cdot s_p = V,
$$

the terms of $m(\mathbf{i})$ that depend on $i_p$ telescope:

$$
q_p V + r_p s_p = (t_p q_p + r_p) s_p = i_p s_p.
$$

Axis $p$ therefore has **constant global stride $s_p$ across tile boundaries**, eliminating division and modulo on $i_p$ completely!
This holds unconditionally for every mixed-order policy (`layout_rtl` on axis $d - 1$, `layout_ltr` on axis $0$) and for degenerate single-strip tiles (`layout_rtr<1, ..., 1, T>`, `layout_ltl<T, 1, ..., 1>`).
For instance, stepping across row `0` of a `(4, 6)` `layout_rtl<2, 3>` array visits offsets `0, 2, 4, 6, 8, 10`—a pure linear stride of `2` across the tile boundary.

`layout_tiled` exposes this property at compile time via `has_linear_fast_dim()`, `is_axis_boundary_continuous<Dim>()`, `is_axis_linear<Dim>()`, and `linear_axes()`.

### 3. Tile-local view collapse (the bridge to `iai`)

Fixing the tile-level coordinate $\mathbf{q}$ fixes the tile origin $o(\mathbf{q}) = V \cdot G(\mathbf{q}; \mathbf{n})$ and collapses the tiled mapping to:

$$
m(\mathbf{t} \circ \mathbf{q} + \mathbf{r}) = o(\mathbf{q}) + U(\mathbf{r}; \mathbf{t}),
$$

where $(\mathbf{t} \circ \mathbf{q})_a = t_a q_a$.
**Every complete physical tile is therefore an ordinary contiguous right- or left-order view of shape $\mathbf{t}$ rooted at offset $o(\mathbf{q})$.**

This property is the exact mathematical bridge between `layout_tiled` and `iai`:

- Evaluating $m(\mathbf{i})$ inside a naive element-wise loop executes `div`/`mod` on every element access and exposes piecewise-affine addresses that prevent auto-vectorization.
- By hoisting tile selection $\mathbf{q}$ into outer loops (using division-free `tile_grid_strides()` / `tile_grid_offset(...)`) and binding each tile as an ordinary contiguous view of shape $\mathbf{t}$, inner loops execute with pure constant strides $U(\mathbf{r}; \mathbf{t})$—recovering vectorizable addressing with zero data copying.

<figure class="iai-figure" markdown="1">
![Tile-local view collapse from a tiled array to an ordinary contiguous subview](../diagrams/tile-local-collapse-light.svg){ .iai-img-light }
![Tile-local view collapse from a tiled array to an ordinary contiguous subview](../diagrams/tile-local-collapse-dark.svg){ .iai-img-dark }
<figcaption>Tile-local view collapse: hoisting the outer tile origin <code>o(q) = 12</code> turns tile <code>q = (1, 0)</code> into a contiguous 2 × 3 <code>layout_right</code> subview with unit inner stride and zero per-element division or modulo.</figcaption>
</figure>

---

## Slicing and piecewise-affine geometry

A general `std::submdspan` slice of a tiled view need not align with physical tile boundaries, may step with stride $> 1$, and may have extents that do not divide $\mathbf{t}$.

For example, in a $(4, 6)$ `layout_rtr<2, 3>` array, slicing row `0` across columns `[1, 5)` visits offsets `1, 2, 6, 7`—increments of `+1`, `+4`, `+1`.
No single constant stride can represent that sequence, so `std::layout_stride` cannot capture general tiled slices.

<figure class="iai-figure" markdown="1">
![Cross-boundary std::submdspan slice producing piecewise-affine layout_tiled_strided](../diagrams/submdspan-slice-light.svg){ .iai-img-light }
![Cross-boundary std::submdspan slice producing piecewise-affine layout_tiled_strided](../diagrams/submdspan-slice-dark.svg){ .iai-img-dark }
<figcaption>A cross-boundary slice <code>std::submdspan(m, 0, pair{1, 5})</code> over <code>layout_rtr&lt;2, 3&gt;</code> visits offsets <code>1, 2, 6, 7</code> with non-uniform steps <code>+1, +4, +1</code>, represented exactly by <code>layout_tiled_strided&lt;3&gt;</code> without copying.</figcaption>
</figure>

`layout_tiled::layout_tiled_strided<TileExtents...>` solves this by recording four canonicalized parameters per retained axis $a$ (with tile extent $t_a$): the initial intra-tile phase $\phi_a$ (`tile_offset`), the intra-tile slice step $\sigma_a$ (`slice_stride`), the extra tile-boundary jump $\Delta_a$ (`tile_jump`), and the intra-tile element step $\delta_a$ (`elem_step`):

$$
m_a(u) = \left\lfloor \frac{\phi_a + u\,\sigma_a}{t_a} \right\rfloor \Delta_a + u\,\delta_a.
$$

This representation gives three practical guarantees:

1. **Exact non-copying subviews and closed reslicing:** Taking a `std::submdspan` of a `layout_tiled_strided` view composes into a single `layout_tiled_strided` mapping without nesting types or copying memory.
2. **Automatic affine collapse:** When `submdspan_mapping` can prove at compile time that every retained dimension has constant stride (unit static extent, stride multiple of $T_d$, or a constant-stride fast axis of a mixed-order layout), it returns `std::layout_stride` directly—and returns the source layout unchanged when all slices are `std::full_extent`.
3. **Structured execution in `iai`:** `layout_tiled_strided` exposes `is_tile_aligned()` (zero phase, unit step, divisible extent → full-tile native path) and `is_contiguous_tiled()` (unit step with nonzero phase or partial tail → peel / aligned-body / remainder decomposition), allowing `md_map`, `md_copy`, `md_reduce`, and `stencil` to execute efficiently over arbitrary interior and halo subdomains.

---

## Generalization to recursive physical tiling

Conceptually, the two-level coordinate split generalizes directly to any fixed nesting depth $h \ge 1$ by recursively dividing each tile into child tiles $t^{(\ell)} \mid t^{(\ell-1)}$:

$$
m(\mathbf{i}) = \sum_{\ell=1}^{h} V^{(\ell)} G_\ell\bigl(\mathbf{q}^{(\ell)}; \mathbf{b}^{(\ell)}\bigr) + U\bigl(\mathbf{r}^{(h)}; \mathbf{t}^{(h)}\bigr).
$$

By induction, any depth-$h$ hierarchy preserves packed bijection and nested tile-local view collapse while keeping the public `std::mdspan` index rank equal to $d$ (similar in stride structure to hierarchical layout algebras such as CuTe).
The shipped C++ library implements single-level physical tiling ($h = 1$) together with `std::submdspan` slicing; multi-level cache and register hierarchy coordination is provided by `iai`'s execution layer.
