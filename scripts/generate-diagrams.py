#!/usr/bin/env python3
"""Generate light- and dark-theme SVG diagrams for the Iai documentation site."""

from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "src" / "diagrams"

SANS = "'Geist', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
MONO = "'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

THEMES = {
    "light": {
        "ink": "#1e293b",
        "muted": "#475569",
        "border": "#64748b",
        "grid": "#cbd5e1",
        "cell_bg": "#ffffff",
        "neutral": "#f1f5f9",
        "accent": "#ff4f00",
        "accent_fill": "#ffe6da",
        "accent_text": "#b03700",
        "dot_dim": "#cbd5e1",
        "fills": [
            "#d6e6f4",  # 0 blue
            "#f2d9e8",  # 1 reddish-purple
            "#d1ece5",  # 2 bluish-green
            "#fbf0cc",  # 3 yellow/amber
            "#e0dcf0",  # 4 indigo
            "#f8ddd0",  # 5 vermilion
            "#d9effa",  # 6 sky-blue
            "#fce8cb",  # 7 orange
        ],
        "strokes": [
            "#005a8c",
            "#9a4f78",
            "#007958",
            "#8a6d00",
            "#4b3d8a",
            "#a64400",
            "#267ba8",
            "#9c6100",
        ],
        "axis_i": "#005a8c",
        "axis_j": "#007958",
        "axis_k": "#ff4f00",
    },
    "dark": {
        "ink": "#f1f5f9",
        "muted": "#a8a29e",
        "border": "#94a3b8",
        "grid": "#475569",
        "cell_bg": "#1c1917",
        "neutral": "#2e2a27",
        "accent": "#ff6e30",
        "accent_fill": "#4d2514",
        "accent_text": "#ff9266",
        "dot_dim": "#475569",
        "fills": [
            "#193247",
            "#3e2233",
            "#15362e",
            "#3b3319",
            "#2b2445",
            "#432518",
            "#1b3544",
            "#423018",
        ],
        "strokes": [
            "#56b4e9",
            "#e08ec0",
            "#4fd1a5",
            "#f0d861",
            "#a796e8",
            "#f2885b",
            "#7cc8f0",
            "#f5b856",
        ],
        "axis_i": "#56b4e9",
        "axis_j": "#4fd1a5",
        "axis_k": "#ff6e30",
    },
}


def svg_doc(width, height, body, title, theme_name, defs=""):
    t = THEMES[theme_name]
    extra = f"\n{defs}" if defs else ""
    default_defs = (
        f'    <marker id="arrow-{theme_name}" viewBox="0 0 10 10" refX="8" refY="5"\n'
        f'            markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
        f'      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{t["ink"]}"/>\n'
        f'    </marker>\n'
        f'    <marker id="arrow-accent-{theme_name}" viewBox="0 0 10 10" refX="8" refY="5"\n'
        f'            markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
        f'      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{t["accent"]}"/>\n'
        f'    </marker>{extra}'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">\n'
        f"  <defs>\n{default_defs}\n  </defs>\n"
        f"{body}\n"
        f"</svg>\n"
    )


def txt(x, y, s, fill, size=12, weight="400", anchor="middle", mono=False, baseline="central"):
    font = MONO if mono else SANS
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-family="{font}" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
        f'dominant-baseline="{baseline}">{escape(str(s))}</text>'
    )


def grid_lines(x, y, cols, rows, cw, ch, stroke, sw=0.8):
    parts = []
    for c in range(cols + 1):
        cx = x + c * cw
        parts.append(f'  <line x1="{cx:.1f}" y1="{y:.1f}" x2="{cx:.1f}" y2="{y + rows * ch:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
    for r in range(rows + 1):
        ry = y + r * ch
        parts.append(f'  <line x1="{x:.1f}" y1="{ry:.1f}" x2="{x + cols * cw:.1f}" y2="{ry:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 1. Row traversal under row-major vs column-major storage
# ---------------------------------------------------------------------------
def gen_row_traversal(theme_name):
    t = THEMES[theme_name]
    w, h = 840, 390
    parts = []

    extent = 8
    target_row = 1
    shown_lines = 3
    mc = 20  # matrix cell size
    mw = extent * mc  # 160
    strip_cw = 15  # 24 * 15 = 360
    strip_ch = 24
    strip_w = shown_lines * extent * strip_cw  # 360
    panel_gap = 60
    left_margin = (w - (2 * strip_w + panel_gap)) / 2  # 30

    for panel, row_major in enumerate((True, False)):
        px = left_margin + panel * (strip_w + panel_gap)
        pcx = px + strip_w / 2
        mx = px + (strip_w - mw) / 2
        my = 48

        title = "Row-major storage (layout_right)" if row_major else "Column-major storage (layout_left)"
        parts.append(txt(pcx, 20, title, t["ink"], size=13.5, weight="600"))

        # Storage group fills
        for band in range(extent):
            fill = t["fills"][band]
            if row_major:
                by = my + band * mc
                parts.append(f'  <rect x="{mx:.1f}" y="{by:.1f}" width="{mw:.1f}" height="{mc:.1f}" fill="{fill}"/>')
                if band < shown_lines:
                    parts.append(txt(mx - 10, by + mc / 2, str(band), t["muted"], size=11, mono=True, anchor="end"))
            else:
                bx = mx + band * mc
                parts.append(f'  <rect x="{bx:.1f}" y="{my:.1f}" width="{mc:.1f}" height="{mw:.1f}" fill="{fill}"/>')
                if band < shown_lines:
                    parts.append(txt(bx + mc / 2, my - 10, str(band), t["muted"], size=11, mono=True))

        parts.append(grid_lines(mx, my, extent, extent, mc, mc, t["grid"], 0.7))
        # Heavier band separators
        for band in range(1, extent):
            if row_major:
                by = my + band * mc
                parts.append(f'  <line x1="{mx:.1f}" y1="{by:.1f}" x2="{mx + mw:.1f}" y2="{by:.1f}" stroke="{t["border"]}" stroke-width="1"/>')
            else:
                bx = mx + band * mc
                parts.append(f'  <line x1="{bx:.1f}" y1="{my:.1f}" x2="{bx:.1f}" y2="{my + mw:.1f}" stroke="{t["border"]}" stroke-width="1"/>')

        # Outer frame
        parts.append(f'  <rect x="{mx:.1f}" y="{my:.1f}" width="{mw:.1f}" height="{mw:.1f}" fill="none" stroke="{t["border"]}" stroke-width="1.4"/>')

        # Target row highlight + traversal arrow
        ry = my + target_row * mc
        parts.append(f'  <rect x="{mx:.1f}" y="{ry:.1f}" width="{mw:.1f}" height="{mc:.1f}" fill="none" stroke="{t["accent"]}" stroke-width="2.2"/>')
        parts.append(
            f'  <line x1="{mx + 8:.1f}" y1="{ry + mc / 2:.1f}" x2="{mx + mw - 10:.1f}" y2="{ry + mc / 2:.1f}" '
            f'stroke="{t["ink"]}" stroke-width="1.8" marker-end="url(#arrow-{theme_name})"/>'
        )

        # Memory strip label
        sy = 258
        strip_label = "First three rows in memory (3 × 64 B cache lines)" if row_major else "First three columns in memory (3 × 64 B cache lines)"
        parts.append(txt(pcx, sy - 24, strip_label, t["muted"], size=11.5))

        for band in range(shown_lines):
            bx = px + band * extent * strip_cw
            bw = extent * strip_cw
            parts.append(f'  <rect x="{bx:.1f}" y="{sy:.1f}" width="{bw:.1f}" height="{strip_ch:.1f}" fill="{t["fills"][band]}"/>')
            parts.append(txt(bx + bw / 2, sy - 9, str(band), t["muted"], size=10.5, mono=True))

        parts.append(grid_lines(px, sy, shown_lines * extent, 1, strip_cw, strip_ch, t["grid"], 0.7))

        for band in range(shown_lines):
            bx = px + band * extent * strip_cw
            bw = extent * strip_cw
            parts.append(f'  <rect x="{bx + 0.5:.1f}" y="{sy + 0.5:.1f}" width="{bw - 1:.1f}" height="{strip_ch - 1:.1f}" fill="none" stroke="{t["strokes"][band]}" stroke-width="1.3"/>')

        # Highlight accessed offsets
        offsets = [target_row * extent + c if row_major else c * extent + target_row for c in range(extent)]
        offsets = [o for o in offsets if o < shown_lines * extent]
        if row_major:
            ax = px + offsets[0] * strip_cw
            aw = extent * strip_cw
            parts.append(f'  <rect x="{ax:.1f}" y="{sy:.1f}" width="{aw:.1f}" height="{strip_ch:.1f}" fill="none" stroke="{t["accent"]}" stroke-width="2.2"/>')
            c0 = px + (offsets[0] + 0.5) * strip_cw
            c1 = px + (offsets[-1] + 0.5) * strip_cw
            parts.append(
                f'  <line x1="{c0:.1f}" y1="{sy + strip_ch + 16:.1f}" x2="{c1:.1f}" y2="{sy + strip_ch + 16:.1f}" '
                f'stroke="{t["ink"]}" stroke-width="1.7" marker-end="url(#arrow-{theme_name})"/>'
            )
        else:
            for o in offsets:
                ax = px + o * strip_cw
                parts.append(f'  <rect x="{ax:.1f}" y="{sy:.1f}" width="{strip_cw:.1f}" height="{strip_ch:.1f}" fill="none" stroke="{t["accent"]}" stroke-width="2.2"/>')
            centers = [px + (o + 0.5) * strip_cw for o in offsets]
            for a, b in zip(centers, centers[1:]):
                mid = (a + b) / 2
                parts.append(
                    f'  <path d="M {a:.1f} {sy + strip_ch + 6:.1f} Q {mid:.1f} {sy + strip_ch + 32:.1f} {b:.1f} {sy + strip_ch + 6:.1f}" '
                    f'fill="none" stroke="{t["ink"]}" stroke-width="1.6" marker-end="url(#arrow-{theme_name})"/>'
                )

        # Cache line ticks
        for b in range(shown_lines + 1):
            tx = px + b * extent * strip_cw
            parts.append(f'  <line x1="{tx:.1f}" y1="{sy - 4:.1f}" x2="{tx:.1f}" y2="{sy + strip_ch + 4:.1f}" stroke="{t["ink"]}" stroke-width="1.5"/>')

        summary = "Stride 1 · 64 B loaded, 64 B used" if row_major else "Stride 8 · 64 B loaded, 8 B used per line"
        parts.append(txt(pcx, sy + strip_ch + 42, summary, t["ink"], size=11.5, weight="500"))

    # Legend
    ly = 364
    lx = 200
    for i in range(3):
        parts.append(f'  <rect x="{lx + i * 14:.1f}" y="{ly - 7:.1f}" width="11" height="14" fill="{t["fills"][i]}" stroke="{t["strokes"][i]}" stroke-width="1.1"/>')
    parts.append(txt(lx + 48, ly, "Storage groups", t["muted"], size=11.5, anchor="start"))

    lx2 = 385
    parts.append(f'  <rect x="{lx2:.1f}" y="{ly - 7:.1f}" width="18" height="14" fill="none" stroke="{t["accent"]}" stroke-width="2"/>')
    parts.append(txt(lx2 + 26, ly, "Elements read", t["muted"], size=11.5, anchor="start"))

    lx3 = 545
    parts.append(f'  <line x1="{lx3:.1f}" y1="{ly:.1f}" x2="{lx3 + 26:.1f}" y2="{ly:.1f}" stroke="{t["ink"]}" stroke-width="1.7" marker-end="url(#arrow-{theme_name})"/>')
    parts.append(txt(lx3 + 34, ly, "Traversal order", t["muted"], size=11.5, anchor="start"))

    return svg_doc(w, h, "\n".join(parts), "Row traversal under row-major vs column-major storage", theme_name)


# ---------------------------------------------------------------------------
# 2. Five-point stencil temporal reuse
# ---------------------------------------------------------------------------
def gen_stencil_reuse(theme_name):
    t = THEMES[theme_name]
    w, h = 680, 290
    parts = []
    extent = 7
    cs = 28
    gw = extent * cs  # 196
    gap = 96
    x0 = (w - (2 * gw + gap)) / 2  # 96
    y0 = 42
    cx_idx, cy_idx = 2, 3
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    titles = ["Step t: update (3, 2)", "Step t + 1: update (3, 3) — 2 of 5 inputs reused"]
    for panel in range(2):
        gx = x0 + panel * (gw + gap)
        parts.append(txt(gx + gw / 2, 18, titles[panel], t["ink"], size=12.5, weight="600"))

        # Grid background
        parts.append(f'  <rect x="{gx:.1f}" y="{y0:.1f}" width="{gw:.1f}" height="{gw:.1f}" fill="{t["cell_bg"]}"/>')

        # Resident cells from step t
        for dx, dy in [(0, 0)] + neighbors:
            rx = gx + (cx_idx + dx) * cs
            ry = y0 + (cy_idx + dy) * cs
            parts.append(f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{cs:.1f}" height="{cs:.1f}" fill="{t["accent_fill"]}"/>')

        parts.append(grid_lines(gx, y0, extent, extent, cs, cs, t["grid"], 0.8))
        parts.append(f'  <rect x="{gx:.1f}" y="{y0:.1f}" width="{gw:.1f}" height="{gw:.1f}" fill="none" stroke="{t["border"]}" stroke-width="1.4"/>')

        # Dashed outline around step-t cached footprint
        fx = gx + cx_idx * cs
        fy = y0 + cy_idx * cs
        pts = [
            (fx, fy - cs), (fx + cs, fy - cs),
            (fx + cs, fy), (fx + 2 * cs, fy),
            (fx + 2 * cs, fy + cs), (fx + cs, fy + cs),
            (fx + cs, fy + 2 * cs), (fx, fy + 2 * cs),
            (fx, fy + cs), (fx - cs, fy + cs),
            (fx - cs, fy), (fx, fy),
        ]
        poly = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        parts.append(f'  <polygon points="{poly}" fill="none" stroke="{t["accent"]}" stroke-width="1.7" stroke-dasharray="5,3"/>')

        # Active stencil markers
        sx = gx + (cx_idx + panel + 0.5) * cs
        sy = y0 + (cy_idx + 0.5) * cs
        parts.append(f'  <line x1="{sx - cs:.1f}" y1="{sy:.1f}" x2="{sx + cs:.1f}" y2="{sy:.1f}" stroke="{t["ink"]}" stroke-width="1.8"/>')
        parts.append(f'  <line x1="{sx:.1f}" y1="{sy - cs:.1f}" x2="{sx:.1f}" y2="{sy + cs:.1f}" stroke="{t["ink"]}" stroke-width="1.8"/>')
        for dx, dy in neighbors:
            nx, ny = sx + dx * cs, sy + dy * cs
            is_reused = panel == 1 and (cx_idx + panel + dx - cx_idx, cy_idx + dy - cy_idx) in ([(0, 0)] + neighbors)
            dot_fill = t["accent"] if is_reused else t["ink"]
            parts.append(f'  <circle cx="{nx:.1f}" cy="{ny:.1f}" r="4.5" fill="{dot_fill}"/>')
        parts.append(f'  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="6.5" fill="{t["cell_bg"]}" stroke="{t["accent"]}" stroke-width="2.4"/>')

    # Step arrow between panels
    ax0 = x0 + gw + 18
    ax1 = x0 + gw + gap - 18
    ay = y0 + (cy_idx + 0.5) * cs
    parts.append(f'  <line x1="{ax0:.1f}" y1="{ay:.1f}" x2="{ax1:.1f}" y2="{ay:.1f}" stroke="{t["ink"]}" stroke-width="2" marker-end="url(#arrow-{theme_name})"/>')
    parts.append(txt((ax0 + ax1) / 2, ay - 14, "+1 col", t["muted"], size=11, mono=True))

    # Legend
    ly = 266
    parts.append(f'  <rect x="108" y="{ly - 7}" width="16" height="14" fill="{t["accent_fill"]}" stroke="{t["accent"]}" stroke-width="1.4" stroke-dasharray="3,2"/>')
    parts.append(txt(132, ly, "Cached from step t", t["muted"], size=11.5, anchor="start"))

    parts.append(f'  <circle cx="290" cy="{ly}" r="5.5" fill="{t["cell_bg"]}" stroke="{t["accent"]}" stroke-width="2.2"/>')
    parts.append(txt(304, ly, "Output / center", t["muted"], size=11.5, anchor="start"))

    parts.append(f'  <circle cx="430" cy="{ly}" r="4.5" fill="{t["accent"]}"/>')
    parts.append(txt(442, ly, "Reused neighbor", t["muted"], size=11.5, anchor="start"))

    parts.append(f'  <circle cx="568" cy="{ly}" r="4.5" fill="{t["ink"]}"/>')
    parts.append(txt(580, ly, "New fetch", t["muted"], size=11.5, anchor="start"))

    return svg_doc(w, h, "\n".join(parts), "Five-point stencil input reuse across adjacent row updates", theme_name)


# ---------------------------------------------------------------------------
# 3. Four tiled storage orders (4x6 with 2x3 tiles)
# ---------------------------------------------------------------------------
def gen_tiled_orders(theme_name):
    t = THEMES[theme_name]
    w, h = 840, 210
    parts = []

    rows, cols = 4, 6
    tr, tc = 2, 3
    gr, gc = rows // tr, cols // tc
    vol = tr * tc
    cs = 30
    pw = cols * cs  # 180
    ph = rows * cs  # 120
    gap = 26
    x0 = (w - (4 * pw + 3 * gap)) / 2  # 21
    y0 = 42

    orders = [
        (True, True, "layout_rtr<2, 3>", "Right / right · (1,4) → 10"),
        (True, False, "layout_rtl<2, 3>", "Right / left · col stride 2"),
        (False, True, "layout_ltr<2, 3>", "Left / right · row stride 3"),
        (False, False, "layout_ltl<2, 3>", "Left / left · (1,4) → 15"),
    ]

    for panel, (g_right, u_right, heading, sub) in enumerate(orders):
        px = x0 + panel * (pw + gap)
        parts.append(txt(px + pw / 2, 18, heading, t["ink"], size=12.5, weight="600", mono=True))

        for q_r in range(gr):
            for q_c in range(gc):
                tile = q_r * gc + q_c if g_right else q_c * gr + q_r
                tx = px + q_c * tc * cs
                ty = y0 + q_r * tr * cs
                fill = t["fills"][tile]
                stroke = t["strokes"][tile]
                parts.append(f'  <rect x="{tx:.1f}" y="{ty:.1f}" width="{tc * cs:.1f}" height="{tr * cs:.1f}" fill="{fill}"/>')
                parts.append(grid_lines(tx, ty, tc, tr, cs, cs, t["grid"], 0.7))
                parts.append(f'  <rect x="{tx + 1:.1f}" y="{ty + 1:.1f}" width="{tc * cs - 2:.1f}" height="{tr * cs - 2:.1f}" fill="none" stroke="{stroke}" stroke-width="1.8"/>')

                for r_r in range(tr):
                    for r_c in range(tc):
                        inner = r_r * tc + r_c if u_right else r_c * tr + r_r
                        off = tile * vol + inner
                        sel = (q_r * tr + r_r == 1) and (q_c * tc + r_c == 4)
                        cx = tx + (r_c + 0.5) * cs
                        cy = ty + (r_r + 0.5) * cs
                        parts.append(
                            txt(
                                cx, cy, str(off),
                                t["accent_text"] if sel else t["ink"],
                                size=11.5,
                                weight="700" if sel else "400",
                                mono=True,
                            )
                        )

        # Highlight cell (1, 4)
        hx = px + 4 * cs
        hy = y0 + 1 * cs
        parts.append(f'  <rect x="{hx + 1:.1f}" y="{hy + 1:.1f}" width="{cs - 2:.1f}" height="{cs - 2:.1f}" fill="none" stroke="{t["accent"]}" stroke-width="2.4"/>')
        parts.append(txt(px + pw / 2, y0 + ph + 24, sub, t["muted"], size=11))

    return svg_doc(w, h, "\n".join(parts), "Four tiled storage orders for a 4x6 array with 2x3 tiles", theme_name)


# ---------------------------------------------------------------------------
# 4. Tile-local view collapse
# ---------------------------------------------------------------------------
def gen_tile_local_collapse(theme_name):
    t = THEMES[theme_name]
    w, h = 840, 265
    parts = []

    cs = 32
    rows, cols = 4, 6
    tr, tc = 2, 3
    lx, ly = 56, 52

    parts.append(txt(lx + cols * cs / 2, 22, "Tiled view: layout_rtr<2, 3> (4 × 6)", t["ink"], size=12.5, weight="600"))

    # Left: full 4x6 tiled matrix
    for q_r in range(2):
        for q_c in range(2):
            tile = q_r * 2 + q_c
            tx = lx + q_c * tc * cs
            ty = ly + q_r * tr * cs
            is_sel = (q_r == 1 and q_c == 0)
            fill = t["fills"][tile] if is_sel else t["neutral"]
            stroke = t["accent"] if is_sel else t["border"]
            sw = 2.4 if is_sel else 1.2
            parts.append(f'  <rect x="{tx:.1f}" y="{ty:.1f}" width="{tc * cs:.1f}" height="{tr * cs:.1f}" fill="{fill}"/>')
            parts.append(grid_lines(tx, ty, tc, tr, cs, cs, t["grid"], 0.7))
            parts.append(f'  <rect x="{tx + 1:.1f}" y="{ty + 1:.1f}" width="{tc * cs - 2:.1f}" height="{tr * cs - 2:.1f}" fill="none" stroke="{stroke}" stroke-width="{sw}"/>')
            for r_r in range(tr):
                for r_c in range(tc):
                    off = tile * 6 + r_r * tc + r_c
                    parts.append(txt(tx + (r_c + 0.5) * cs, ty + (r_r + 0.5) * cs, str(off), t["ink"] if is_sel else t["muted"], size=11, weight="600" if is_sel else "400", mono=True))

    # Label q=(1,0)
    parts.append(txt(lx + cols * cs / 2, ly + rows * cs + 22, "Tile q = (1, 0) · origin o(q) = 12", t["accent_text"], size=11.5, weight="600"))

    # Middle transformation arrow
    ax0 = lx + cols * cs + 24
    ax1 = ax0 + 184
    ay = ly + rows * cs / 2
    parts.append(f'  <line x1="{ax0:.1f}" y1="{ay:.1f}" x2="{ax1:.1f}" y2="{ay:.1f}" stroke="{t["accent"]}" stroke-width="2.2" marker-end="url(#arrow-accent-{theme_name})"/>')
    parts.append(txt((ax0 + ax1) / 2, ay - 26, "Hoist tile origin", t["ink"], size=12, weight="600"))
    parts.append(txt((ax0 + ax1) / 2, ay - 10, "tile_grid_offset(1, 0) = 12", t["accent_text"], size=11, mono=True))
    parts.append(txt((ax0 + ax1) / 2, ay + 18, "Zero div / mod in inner loops", t["muted"], size=11))

    # Right: ordinary contiguous 2x3 view + linear bar
    rx = ax1 + 36
    ry = ly + 8
    rcs = 44
    parts.append(txt(rx + 3 * rcs / 2 + 45, 22, "Contiguous subview: layout_right (2 × 3)", t["ink"], size=12.5, weight="600"))

    vx = rx + 42
    parts.append(f'  <rect x="{vx:.1f}" y="{ry:.1f}" width="{3 * rcs:.1f}" height="{2 * rcs:.1f}" fill="{t["fills"][2]}"/>')
    parts.append(grid_lines(vx, ry, 3, 2, rcs, rcs, t["grid"], 0.9))
    parts.append(f'  <rect x="{vx:.1f}" y="{ry:.1f}" width="{3 * rcs:.1f}" height="{2 * rcs:.1f}" fill="none" stroke="{t["accent"]}" stroke-width="2.2"/>')
    for r_r in range(2):
        for r_c in range(3):
            off = 12 + r_r * 3 + r_c
            parts.append(txt(vx + (r_c + 0.5) * rcs, ry + (r_r + 0.5) * rcs - 7, f"ptr+{off}", t["ink"], size=10.5, weight="600", mono=True))
            parts.append(txt(vx + (r_c + 0.5) * rcs, ry + (r_r + 0.5) * rcs + 9, f"r=({r_r},{r_c})", t["muted"], size=9.5, mono=True))

    # Contiguous linear strip underneath
    sy = ry + 2 * rcs + 36
    scw = 38
    sx = rx - 4
    parts.append(txt(sx + 3 * scw, sy - 14, "Contiguous memory interval [12, 18) · unit stride", t["muted"], size=11))
    parts.append(f'  <rect x="{sx:.1f}" y="{sy:.1f}" width="{6 * scw:.1f}" height="28" fill="{t["fills"][2]}"/>')
    parts.append(grid_lines(sx, sy, 6, 1, scw, 28, t["grid"], 0.8))
    parts.append(f'  <rect x="{sx:.1f}" y="{sy:.1f}" width="{6 * scw:.1f}" height="28" fill="none" stroke="{t["strokes"][2]}" stroke-width="1.6"/>')
    for i in range(6):
        parts.append(txt(sx + (i + 0.5) * scw, sy + 14, str(12 + i), t["ink"], size=11.5, weight="600", mono=True))
    parts.append(f'  <line x1="{sx + 10:.1f}" y1="{sy + 42:.1f}" x2="{sx + 6 * scw - 10:.1f}" y2="{sy + 42:.1f}" stroke="{t["ink"]}" stroke-width="1.7" marker-end="url(#arrow-{theme_name})"/>')
    parts.append(txt(sx + 3 * scw, sy + 56, "SIMD vectorizable (+1 per element)", t["ink"], size=11, weight="500"))

    return svg_doc(w, h, "\n".join(parts), "Tile-local view collapse turning a physical tile into a contiguous standard subview", theme_name)


# ---------------------------------------------------------------------------
# 5. Cross-boundary std::submdspan slice (piecewise-affine layout_tiled_strided)
# ---------------------------------------------------------------------------
def gen_submdspan_slice(theme_name):
    t = THEMES[theme_name]
    w, h = 820, 270
    parts = []

    cs = 32
    lx, ly = 42, 48
    parts.append(txt(lx + 3 * cs, 20, "Source: layout_rtr<2, 3> (4 × 6)", t["ink"], size=13, weight="600"))

    # Full 4x6 grid
    for q_r in range(2):
        for q_c in range(2):
            tile = q_r * 2 + q_c
            tx = lx + q_c * 3 * cs
            ty = ly + q_r * 2 * cs
            parts.append(f'  <rect x="{tx:.1f}" y="{ty:.1f}" width="{3 * cs:.1f}" height="{2 * cs:.1f}" fill="{t["fills"][tile]}"/>')
            parts.append(grid_lines(tx, ty, 3, 2, cs, cs, t["grid"], 0.7))
            parts.append(f'  <rect x="{tx + 1:.1f}" y="{ty + 1:.1f}" width="{3 * cs - 2:.1f}" height="{2 * cs - 2:.1f}" fill="none" stroke="{t["strokes"][tile]}" stroke-width="1.6"/>')
            for r_r in range(2):
                for r_c in range(3):
                    off = tile * 6 + r_r * 3 + r_c
                    in_slice = (q_r * 2 + r_r == 0) and (1 <= q_c * 3 + r_c < 5)
                    parts.append(txt(tx + (r_c + 0.5) * cs, ty + (r_r + 0.5) * cs, str(off), t["accent_text"] if in_slice else t["ink"], size=11.5, weight="700" if in_slice else "400", mono=True))

    # Slice highlight box on row 0, cols 1..4
    parts.append(f'  <rect x="{lx + cs + 1:.1f}" y="{ly + 1:.1f}" width="{4 * cs - 2:.1f}" height="{cs - 2:.1f}" fill="none" stroke="{t["accent"]}" stroke-width="2.6"/>')
    parts.append(txt(lx + 3 * cs, ly + 4 * cs + 22, "std::submdspan(m, 0, pair{1, 5})", t["accent_text"], size=11.5, weight="600", mono=True))

    # Right side: linear memory strip offsets 0..11 showing non-uniform jumps +1, +4, +1
    rx = 290
    ry = 88
    scw = 40
    parts.append(txt(rx + 6 * scw, 20, "Offsets in linear memory (first 2 tiles: 0..11)", t["ink"], size=13, weight="600"))
    parts.append(txt(rx + 6 * scw, 40, "Adjusted handle points to offset 1 · slice visits offsets 1, 2, 6, 7", t["muted"], size=11.5))

    for tile in range(2):
        tx = rx + tile * 6 * scw
        parts.append(f'  <rect x="{tx:.1f}" y="{ry:.1f}" width="{6 * scw:.1f}" height="34" fill="{t["fills"][tile]}"/>')
        parts.append(txt(tx + 3 * scw, ry - 14, f"Tile (0, {tile})", t["strokes"][tile], size=11, weight="600"))
    parts.append(grid_lines(rx, ry, 12, 1, scw, 34, t["grid"], 0.8))
    for tile in range(2):
        tx = rx + tile * 6 * scw
        parts.append(f'  <rect x="{tx + 0.5:.1f}" y="{ry + 0.5:.1f}" width="{6 * scw - 1:.1f}" height="33" fill="none" stroke="{t["strokes"][tile]}" stroke-width="1.6"/>')

    sliced_offsets = [1, 2, 6, 7]
    for i in range(12):
        cx = rx + (i + 0.5) * scw
        sel = i in sliced_offsets
        if sel:
            parts.append(f'  <rect x="{rx + i * scw + 1:.1f}" y="{ry + 1:.1f}" width="{scw - 2:.1f}" height="32" fill="{t["accent_fill"]}" stroke="{t["accent"]}" stroke-width="2.2"/>')
        parts.append(txt(cx, ry + 17, str(i), t["accent_text"] if sel else t["muted"], size=12, weight="700" if sel else "400", mono=True))

    # Subview index labels above cells
    for u, off in enumerate(sliced_offsets):
        parts.append(txt(rx + (off + 0.5) * scw, ry - 30, f"u={u}", t["accent_text"], size=10.5, weight="600", mono=True))

    # Jump arcs underneath
    jumps = [(1, 2, "+1", False), (2, 6, "+4 (tile jump)", True), (6, 7, "+1", False)]
    for a, b, label, is_big in jumps:
        x1 = rx + (a + 0.5) * scw
        x2 = rx + (b + 0.5) * scw
        mid = (x1 + x2) / 2
        depth = 44 if is_big else 26
        stroke = t["accent"] if is_big else t["ink"]
        marker = f"arrow-accent-{theme_name}" if is_big else f"arrow-{theme_name}"
        parts.append(
            f'  <path d="M {x1:.1f} {ry + 38:.1f} Q {mid:.1f} {ry + 38 + depth:.1f} {x2:.1f} {ry + 38:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="1.8" marker-end="url(#{marker})"/>'
        )
        parts.append(txt(mid, ry + 38 + depth / 2 + 16, label, t["accent_text"] if is_big else t["ink"], size=11, weight="600" if is_big else "500", mono=not is_big))

    # Parameter callout box
    by = 212
    parts.append(f'  <rect x="{rx:.1f}" y="{by:.1f}" width="{12 * scw:.1f}" height="42" rx="4" fill="{t["neutral"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(rx + 6 * scw, by + 14, "layout_tiled_strided<3> parameters for this slice:", t["ink"], size=11.5, weight="600"))
    parts.append(txt(rx + 6 * scw, by + 31, "tile_offset = 1 · slice_stride = 1 · elem_step = 1 · tile_jump = 3  (jump + step = 4)", t["muted"], size=10.5, mono=True))

    return svg_doc(w, h, "\n".join(parts), "Cross-boundary std::submdspan slice producing piecewise-affine layout_tiled_strided", theme_name)


# ---------------------------------------------------------------------------
# 6. GEMM axis projections (I, J, K) -> A(I, K), B(K, J), C(I, J)
# ---------------------------------------------------------------------------
def gen_axis_projections(theme_name):
    t = THEMES[theme_name]
    w, h = 820, 290
    parts = []

    # Left: 3D logical index space (I, J, K) drawn as clean isometric cube
    # Origin of cube front-top-left corner
    ox, oy = 128, 86
    dx_j, dy_j = 112, 0        # J axis -> right
    dx_i, dy_i = 0, 108        # I axis -> down
    dx_k, dy_k = 58, -40       # K axis -> up-right (depth)

    def pt(i, j, k):
        return (ox + j * dx_j + k * dx_k, oy + i * dy_i + k * dy_k)

    parts.append(txt(ox + 85, 22, "Logical index space (I, J, K)", t["ink"], size=13, weight="600"))

    # Top face (I=0): K x J -> projects to B
    top_pts = [pt(0, 0, 0), pt(0, 1, 0), pt(0, 1, 1), pt(0, 0, 1)]
    parts.append(f'  <polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in top_pts)}" fill="{t["fills"][2]}" stroke="{t["strokes"][2]}" stroke-width="1.5"/>')

    # Right face (J=1): I x K -> projects to A
    right_pts = [pt(0, 1, 0), pt(1, 1, 0), pt(1, 1, 1), pt(0, 1, 1)]
    parts.append(f'  <polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in right_pts)}" fill="{t["fills"][0]}" stroke="{t["strokes"][0]}" stroke-width="1.5"/>')

    # Front face (K=0): I x J -> projects to C
    front_pts = [pt(0, 0, 0), pt(0, 1, 0), pt(1, 1, 0), pt(1, 0, 0)]
    parts.append(f'  <polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in front_pts)}" fill="{t["accent_fill"]}" stroke="{t["accent"]}" stroke-width="1.8"/>')

    # Internal dashed subdivision lines on cube to suggest 3D iteration lattice
    for frac in (0.333, 0.667):
        a, b = pt(frac, 0, 0), pt(frac, 1, 0)
        parts.append(f'  <line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{t["accent"]}" stroke-width="0.8" stroke-dasharray="3,2"/>')
        a, b = pt(0, frac, 0), pt(1, frac, 0)
        parts.append(f'  <line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{t["accent"]}" stroke-width="0.8" stroke-dasharray="3,2"/>')
        a, b = pt(0, 0, frac), pt(0, 1, frac)
        parts.append(f'  <line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{t["strokes"][2]}" stroke-width="0.8" stroke-dasharray="3,2"/>')
        a, b = pt(0, 1, frac), pt(1, 1, frac)
        parts.append(f'  <line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{t["strokes"][0]}" stroke-width="0.8" stroke-dasharray="3,2"/>')

    # Axis arrows with distinct axis colors
    # I axis (down on left)
    p0, p1 = pt(0, 0, 0), pt(1.12, 0, 0)
    parts.append(f'  <line x1="{p0[0] - 14:.1f}" y1="{p0[1]:.1f}" x2="{p1[0] - 14:.1f}" y2="{p1[1]:.1f}" stroke="{t["axis_i"]}" stroke-width="2.2" marker-end="url(#arrow-{theme_name})"/>')
    parts.append(txt(p0[0] - 28, (p0[1] + p1[1]) / 2, "I", t["axis_i"], size=13, weight="700", mono=True))

    # J axis (right on bottom)
    p0, p1 = pt(1, 0, 0), pt(1, 1.12, 0)
    parts.append(f'  <line x1="{p0[0]:.1f}" y1="{p0[1] + 14:.1f}" x2="{p1[0]:.1f}" y2="{p1[1] + 14:.1f}" stroke="{t["axis_j"]}" stroke-width="2.2" marker-end="url(#arrow-{theme_name})"/>')
    parts.append(txt((p0[0] + p1[0]) / 2, p0[1] + 28, "J", t["axis_j"], size=13, weight="700", mono=True))

    # K axis (depth along top-left)
    p0, p1 = pt(0, 0, 0), pt(0, 0, 1.15)
    parts.append(f'  <line x1="{p0[0] - 8:.1f}" y1="{p0[1] - 8:.1f}" x2="{p1[0] - 8:.1f}" y2="{p1[1] - 8:.1f}" stroke="{t["axis_k"]}" stroke-width="2.2" marker-end="url(#arrow-accent-{theme_name})"/>')
    parts.append(txt((p0[0] + p1[0]) / 2 - 22, (p0[1] + p1[1]) / 2 - 14, "K (reduce)", t["axis_k"], size=11.5, weight="700", mono=True, anchor="end"))

    # Face labels
    fc = pt(0.5, 0.5, 0)
    parts.append(txt(fc[0], fc[1], "C[i, j]", t["accent_text"], size=12, weight="700", mono=True))
    tc = pt(0, 0.5, 0.5)
    parts.append(txt(tc[0], tc[1], "B[k, j]", t["strokes"][2], size=11.5, weight="700", mono=True))
    rc = pt(0.5, 1, 0.5)
    parts.append(txt(rc[0], rc[1], "A[i, k]", t["strokes"][0], size=11.5, weight="700", mono=True))

    parts.append(txt(ox + 85, 255, "md_reduce<K>(out<I,J>(C, 0), in<I,K>(A), in<K,J>(B), fn)", t["muted"], size=10.5, mono=True))

    # Arrow to right: Operand projections
    parts.append(f'  <line x1="334" y1="142" x2="394" y2="142" stroke="{t["ink"]}" stroke-width="2" marker-end="url(#arrow-{theme_name})"/>')
    parts.append(txt(364, 126, "project", t["muted"], size=11))

    # Right side: Three tiled operand cards stacked or side-by-side
    parts.append(txt(605, 22, "Projected tiled operands (caller-owned mdspan)", t["ink"], size=13, weight="600"))

    cards = [
        ("iai::out<I, J>(C, 0)", "Free: I, J · Reduced: K", t["accent_fill"], t["accent"], "I", t["axis_i"], "J", t["axis_j"]),
        ("iai::in<I, K>(A)", "Broadcast across J", t["fills"][0], t["strokes"][0], "I", t["axis_i"], "K", t["axis_k"]),
        ("iai::in<K, J>(B)", "Broadcast across I", t["fills"][2], t["strokes"][2], "K", t["axis_k"], "J", t["axis_j"]),
    ]
    cw = 118
    cgap = 20
    rx0 = 412
    for idx, (label, sub, fill, stroke, ax_v, col_v, ax_h, col_h) in enumerate(cards):
        cx = rx0 + idx * (cw + cgap)
        cy = 68
        ms = 84
        mx = cx + (cw - ms) / 2
        # Tiled 4x4 grid with 2x2 tiles
        parts.append(f'  <rect x="{mx:.1f}" y="{cy:.1f}" width="{ms:.1f}" height="{ms:.1f}" fill="{fill}"/>')
        parts.append(grid_lines(mx, cy, 4, 4, ms / 4, ms / 4, t["grid"], 0.7))
        parts.append(grid_lines(mx, cy, 2, 2, ms / 2, ms / 2, stroke, 1.5))
        parts.append(f'  <rect x="{mx:.1f}" y="{cy:.1f}" width="{ms:.1f}" height="{ms:.1f}" fill="none" stroke="{stroke}" stroke-width="1.8"/>')
        # Axis labels on mini matrix
        parts.append(txt(mx - 10, cy + ms / 2, ax_v, col_v, size=11.5, weight="700", mono=True))
        parts.append(txt(mx + ms / 2, cy - 11, ax_h, col_h, size=11.5, weight="700", mono=True))
        # Caption below
        parts.append(txt(cx + cw / 2, cy + ms + 22, label, t["ink"], size=10.5, weight="600", mono=True))
        parts.append(txt(cx + cw / 2, cy + ms + 40, sub, t["muted"], size=10.5))

    # Bottom synthesis note on right
    parts.append(f'  <rect x="412" y="216" width="394" height="50" rx="4" fill="{t["neutral"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(609, 234, "Omitted axes reveal reuse automatically:", t["ink"], size=11.5, weight="600"))
    parts.append(txt(609, 252, "A reused across J · B reused across I · C accumulated across K", t["muted"], size=11))

    return svg_doc(w, h, "\n".join(parts), "GEMM axis projections mapping (I, J, K) onto tiled operands A, B, and C", theme_name)


# ---------------------------------------------------------------------------
# 7. Separation of memory-hierarchy scales
# ---------------------------------------------------------------------------
def gen_hierarchy_scales(theme_name):
    t = THEMES[theme_name]
    w, h = 820, 260
    parts = []

    # Three zoomed panels left -> right
    # 1. Logical cache blocks (OpenMP work units)
    # 2. Physical storage tiles (layout_tiled)
    # 3. Register / SIMD output fragments
    pw = 180
    ph = 144
    gap = 92
    x0 = (w - (3 * pw + 2 * gap)) / 2  # 48
    y0 = 56

    # Panel 1: Full array partitioned into cache blocks (3 x 3)
    p1x = x0
    parts.append(txt(p1x + pw / 2, 20, "1. Logical cache blocks", t["ink"], size=13, weight="600"))
    parts.append(txt(p1x + pw / 2, 38, "L2/L3 residency & OpenMP ownership", t["muted"], size=11))

    bcw, bch = pw / 3, ph / 3
    for r in range(3):
        for c in range(3):
            tid = (r * 3 + c) % 4
            bx, by = p1x + c * bcw, y0 + r * bch
            sel = (r == 1 and c == 1)
            fill = t["accent_fill"] if sel else t["fills"][tid]
            stroke = t["accent"] if sel else t["strokes"][tid]
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bcw:.1f}" height="{bch:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{2.2 if sel else 1.2}"/>')
            parts.append(txt(bx + bcw / 2, by + bch / 2, f"T{tid}" if not sel else "Block", t["accent_text"] if sel else t["ink"], size=10.5, weight="600", mono=True))
    parts.append(txt(p1x + pw / 2, y0 + ph + 24, "Owned by iai planner", t["muted"], size=11))

    # Zoom lines 1 -> 2
    p2x = p1x + pw + gap
    parts.append(f'  <line x1="{p1x + 2 * bcw:.1f}" y1="{y0 + bch:.1f}" x2="{p2x:.1f}" y2="{y0:.1f}" stroke="{t["accent"]}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{p1x + 2 * bcw:.1f}" y1="{y0 + 2 * bch:.1f}" x2="{p2x:.1f}" y2="{y0 + ph:.1f}" stroke="{t["accent"]}" stroke-width="1.3" stroke-dasharray="4,3"/>')

    # Panel 2: One cache block spanning 2 x 3 physical tiles
    parts.append(txt(p2x + pw / 2, 20, "2. Physical storage tiles", t["ink"], size=13, weight="600"))
    parts.append(txt(p2x + pw / 2, 38, "Contiguous intervals in layout_tiled", t["muted"], size=11))

    tcw, tch = pw / 3, ph / 2
    for r in range(2):
        for c in range(3):
            idx = r * 3 + c
            bx, by = p2x + c * tcw, y0 + r * tch
            sel = (r == 0 and c == 2)
            fill = t["accent_fill"] if sel else t["fills"][idx % 4]
            stroke = t["accent"] if sel else t["strokes"][idx % 4]
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{tcw:.1f}" height="{tch:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{2.2 if sel else 1.4}"/>')
            parts.append(txt(bx + tcw / 2, by + tch / 2, f"tile {idx}", t["accent_text"] if sel else t["ink"], size=10.5, weight="600", mono=True))
    parts.append(f'  <rect x="{p2x:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="{t["border"]}" stroke-width="1.5"/>')
    parts.append(txt(p2x + pw / 2, y0 + ph + 24, "Owned by caller (mdspan layout)", t["muted"], size=11))

    # Zoom lines 2 -> 3
    p3x = p2x + pw + gap
    parts.append(f'  <line x1="{p2x + pw:.1f}" y1="{y0:.1f}" x2="{p3x:.1f}" y2="{y0:.1f}" stroke="{t["accent"]}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{p2x + pw:.1f}" y1="{y0 + tch:.1f}" x2="{p3x:.1f}" y2="{y0 + ph:.1f}" stroke="{t["accent"]}" stroke-width="1.3" stroke-dasharray="4,3"/>')

    # Panel 3: One physical tile traversed in register / SIMD output fragments (4 x 4 elements, 2 x 4 SIMD fragment highlighted)
    parts.append(txt(p3x + pw / 2, 20, "3. Register / SIMD fragments", t["ink"], size=13, weight="600"))
    parts.append(txt(p3x + pw / 2, 38, "Live accumulators & vector lanes", t["muted"], size=11))

    ecw, ech = pw / 4, ph / 4
    parts.append(f'  <rect x="{p3x:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="{t["cell_bg"]}"/>')
    # Highlight 2x4 fragment (top two rows = 2 SIMD vectors of 4 lanes)
    parts.append(f'  <rect x="{p3x:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{2 * ech:.1f}" fill="{t["accent_fill"]}"/>')
    parts.append(grid_lines(p3x, y0, 4, 4, ecw, ech, t["grid"], 0.8))
    parts.append(f'  <rect x="{p3x:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="{t["border"]}" stroke-width="1.4"/>')
    # Draw two SIMD vector frames inside the fragment
    for vr in range(2):
        parts.append(f'  <rect x="{p3x + 2:.1f}" y="{y0 + vr * ech + 2:.1f}" width="{pw - 4:.1f}" height="{ech - 4:.1f}" rx="3" fill="none" stroke="{t["accent"]}" stroke-width="2"/>')
        parts.append(txt(p3x + pw / 2, y0 + (vr + 0.5) * ech, f"SIMD reg {vr} (4 lanes)", t["accent_text"], size=10.5, weight="600", mono=True))
    parts.append(txt(p3x + pw / 2, y0 + 3 * ech, "next fragment(s)", t["muted"], size=10.5))
    parts.append(txt(p3x + pw / 2, y0 + ph + 24, "Specialized by iai executor", t["muted"], size=11))

    return svg_doc(w, h, "\n".join(parts), "Separation of memory-hierarchy scales: cache blocks, physical tiles, and register fragments", theme_name)


# ---------------------------------------------------------------------------
# 8. Built-in 2D stencil patterns (cross, star, box for order 1 and order 2)
# ---------------------------------------------------------------------------
def gen_stencil_patterns(theme_name):
    t = THEMES[theme_name]
    w, h = 820, 455
    parts = []

    parts.append(txt(w / 2, 20, "Built-in 2D neighborhood patterns (order 1 and order 2)", t["ink"], size=14, weight="600"))

    col_w = 240
    col_gap = 25
    x0 = (w - (3 * col_w + 2 * col_gap)) / 2  # 25
    row_ys = [52, 240]

    panels = [
        # (row, col, title, sub, grid_n, order, kind)
        (0, 0, "cross<2, 1>", "5 points · axial rays", 3, 1, "cross"),
        (0, 1, "star<2, 1>", "9 points · axial + diagonal rays", 3, 1, "star"),
        (0, 2, "box<2, 1>", "9 points · full [-1, 1]²", 3, 1, "box"),
        (1, 0, "cross<2, 2>", "9 points · axial rays", 5, 2, "cross"),
        (1, 1, "star<2, 2>", "17 points · axial + diagonal rays", 5, 2, "star"),
        (1, 2, "box<2, 2>", "25 points · full [-2, 2]²", 5, 2, "box"),
    ]

    for row_i, col_i, title, sub, gn, order, kind in panels:
        px = x0 + col_i * (col_w + col_gap)
        py = row_ys[row_i]
        cs = 32 if gn == 3 else 24
        gw = gn * cs
        gx = px + (col_w - gw) / 2
        gy = py + 22 + (120 - gw) / 2

        parts.append(txt(px + col_w / 2, py + 6, title, t["ink"], size=12.5, weight="600", mono=True))
        parts.append(f'  <rect x="{gx:.1f}" y="{gy:.1f}" width="{gw:.1f}" height="{gw:.1f}" fill="{t["cell_bg"]}"/>')
        parts.append(grid_lines(gx, gy, gn, gn, cs, cs, t["grid"], 0.8))
        parts.append(f'  <rect x="{gx:.1f}" y="{gy:.1f}" width="{gw:.1f}" height="{gw:.1f}" fill="none" stroke="{t["border"]}" stroke-width="1.3"/>')

        mid = gn // 2
        for r in range(gn):
            for c in range(gn):
                di, dj = r - mid, c - mid
                cx = gx + (c + 0.5) * cs
                cy = gy + (r + 0.5) * cs
                is_center = (di == 0 and dj == 0)
                is_axial = (di == 0 or dj == 0) and not is_center
                is_diag = (abs(di) == abs(dj)) and not is_center
                is_off = not is_center and not is_axial and not is_diag

                included = (
                    is_center
                    or (kind == "cross" and is_axial)
                    or (kind == "star" and (is_axial or is_diag))
                    or (kind == "box")
                )

                if not included:
                    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="{t["dot_dim"]}"/>')
                elif is_center:
                    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{t["accent"]}"/>')
                elif is_axial:
                    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{t["strokes"][0]}"/>')
                elif is_diag:
                    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{t["strokes"][2]}"/>')
                elif is_off:
                    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{t["strokes"][1]}"/>')

        parts.append(txt(px + col_w / 2, py + 158, sub, t["muted"], size=11))

    # Legend
    ly = 432
    items = [
        (t["accent"], "Center (0, 0)", 110),
        (t["strokes"][0], "Axial ray", 265),
        (t["strokes"][2], "Diagonal ray", 395),
        (t["strokes"][1], "Off-diagonal (box only)", 540),
    ]
    for color, label, ix in items:
        parts.append(f'  <circle cx="{ix}" cy="{ly}" r="5.5" fill="{color}"/>')
        parts.append(txt(ix + 12, ly, label, t["muted"], size=11.5, anchor="start"))

    return svg_doc(w, h, "\n".join(parts), "2D built-in stencil patterns: cross, star, and box for order 1 and order 2", theme_name)


GENERATORS = {
    "row-traversal": gen_row_traversal,
    "stencil-reuse": gen_stencil_reuse,
    "tiled-orders": gen_tiled_orders,
    "tile-local-collapse": gen_tile_local_collapse,
    "submdspan-slice": gen_submdspan_slice,
    "axis-projections": gen_axis_projections,
    "hierarchy-scales": gen_hierarchy_scales,
    "stencil-patterns": gen_stencil_patterns,
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in GENERATORS.items():
        for theme in ("light", "dark"):
            path = OUT_DIR / f"{name}-{theme}.svg"
            path.write_text(fn(theme), encoding="utf-8")
            print(f"wrote {path.relative_to(OUT_DIR.parents[2])}")


if __name__ == "__main__":
    main()
