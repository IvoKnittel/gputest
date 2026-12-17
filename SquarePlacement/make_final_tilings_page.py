"""Four final tilings of the random placement loop (Ivo, 2026-12-17: "show 4
final tilings, both the map of squares and real space in one html").

Per tiling: the map of squares (as on random_tiling_<key>_r<seed>.html:
chosen cells numbered by the step that chose them, the board's own chosen
cells dark, blocked cells grey) and real space (representation.real_space_map:
the chosen cell (i,j) is the 2x2 square on real cells (i..i+1, j..j+1); the
board's own squares grey, the placed ones in their step's colour; any real
cell no square covers outlined red).
Zipper version (Ivo, same day: "create 4 more maps, but with zipper
margins"): final_tilings_zipper.html, keys "z<seed>"; real space outside the
actual map's pixels (the margin ring) tinted, it needs no cover.
Run: python make_final_tilings_page.py"""
import os
import re

import numpy as np

from algo.map_of_squares import StateEnum as S
from make_skeleton_pages import CSS
from make_nary_step1_page import OUT_DIR
from make_random_tiling_page import run, draw, cell_box, STEP_COLORS
from originalMaps import load

RUNS = (("23e", 3), (4, 3), (23, 5), (1, 2))
ZIPPER_RUNS = (("z0", 2), ("z1", 1), ("z3", 2), ("z6", 1))
RC, RP = 24, 26     # real-space cell size, padding


def real_space(st, shape, step_of, interior=None):
    """SVG of real space: one 2x2 square per chosen cell. Returns (svg,
    uncovered real cells, diagonal conflicts)."""
    rows, cols = shape
    cover = np.zeros((rows + 1, cols + 1), dtype=int)
    chosen = sorted(x for x, s in st.items() if s == S.chosen)
    conflicts = [(x, (x[0] + 1, x[1] + d)) for x in chosen for d in (-1, 1) if st.get((x[0] + 1, x[1] + d)) == S.chosen]
    for i, j in chosen:
        cover[i:i + 2, j:j + 2] += 1
    w, h = RP + (cols + 1) * RC + 6, RP + (rows + 1) * RC + 6
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for k in range(cols + 1):
        out.append(f'<text x="{RP + k * RC + RC / 2}" y="{RP - 8}" text-anchor="middle" class="ax">{k}</text>')
    for k in range(rows + 1):
        out.append(f'<text x="{RP - 5}" y="{RP + k * RC + RC / 2 + 3}" text-anchor="end" class="ax">{k}</text>')
    if interior is None:
        inside = lambda i, j: True
    else:
        (r0, r1), (c0, c1) = interior      # the interior cells' squares cover pixels r0..r1 x c0..c1
        inside = lambda i, j: r0 <= i <= r1 and c0 <= j <= c1
    for i in range(rows + 1):
        for j in range(cols + 1):
            out.append(f'<rect x="{RP + j * RC}" y="{RP + i * RC}" width="{RC}" height="{RC}" '
                       f'class="{"rcell" if inside(i, j) else "rmargin"}"/>')
    inset = 2.5
    for x in chosen:          # the board's own squares first, placed ones on top
        k = step_of.get(x)
        colr = "#8a93a3" if k is None else STEP_COLORS[(k - 1) % len(STEP_COLORS)]
        title = f"square ({x[0]},{x[1]})" + (f", step {k}" if k else ", on the board before")
        out.append((x, f'<rect x="{RP + x[1] * RC + inset}" y="{RP + x[0] * RC + inset}" width="{2 * RC - 2 * inset}" '
                        f'height="{2 * RC - 2 * inset}" rx="3" fill="{colr}" fill-opacity="{".28" if k is None else ".45"}" '
                        f'stroke="{colr}" stroke-width="1.6"><title>{title}</title></rect>', k is not None))
    squares = [o for o in out if isinstance(o, tuple)]
    out = [o for o in out if not isinstance(o, tuple)]
    out += [s for _x, s, placed in squares if not placed] + [s for _x, s, placed in squares if placed]
    uncovered = [(i, j) for i in range(rows + 1) for j in range(cols + 1) if cover[i, j] == 0 and inside(i, j)]
    for i, j in uncovered:
        out.append(f'<rect x="{RP + j * RC + 1}" y="{RP + i * RC + 1}" width="{RC - 2}" height="{RC - 2}" fill="none" '
                   f'stroke="#d00" stroke-width="2.5"><title>real cell ({i},{j}) uncovered</title></rect>')
    out.append("</svg>")
    return "".join(out), uncovered, conflicts


def section(key, seed):
    st, shape, steps, complete = run(key, seed)
    step_of, n = {}, 0
    for s in steps:
        if s["picked"]:
            n += 1
            for x in s["chosen"]:
                step_of[x] = n
    extra = [cell_box(x, STEP_COLORS[(k - 1) % len(STEP_COLORS)], str(k), f"({x[0]},{x[1]}) step {k}", False)
             for x, k in step_of.items()]
    mos = re.sub(r'width="\d+"', 'width="100%"', draw(st, shape, extra), count=1)
    st0, _shape, interior = load(key)
    real, uncovered, conflicts = real_space(st, shape, step_of, interior)
    own = sum(s == S.chosen for s in st0.values())
    rejected = sum(len(s.get("rejected", {})) for s in steps)
    ok = all(s["chosen"] == s["predicted"] for s in steps if s["picked"])
    fmt = lambda xs: ", ".join(f"({a},{b})" for a, b in xs) or "none"
    text = (f"{'Complete' if complete else '<b>Not complete</b>'} after {n} placement steps; "
            f"{len(step_of)} squares placed, {own} on the board before; {rejected} candidates turned down by the "
            f"dead-block check; every step {'equal to' if ok else '<b>NOT</b> equal to'} its prediction. Real space "
            f"{shape[0] + 1} x {shape[1] + 1}{', actual map pixels %d..%d' % (interior[0][0], interior[0][1]) if interior else ''}: uncovered cells {fmt(uncovered)}; diagonal conflicts {fmt(conflicts)}.")
    print(key, seed, "complete" if complete else "NOT complete", n, "steps, uncovered", len(uncovered),
          "conflicts", len(conflicts))
    return (f'<h2>Map {key}, <code>random.Random({seed})</code></h2><p>{text}</p>'
            f'<div class="pair"><div class="card"><h3>Map of squares</h3>{mos}</div>'
            f'<div class="card"><h3>Real space</h3>{real}</div></div>')


ZIPPER_LEDE = """Zipper-margin swept maps (originalMaps.zipper_swept_map: the frame chooses only every second
  cell; the frame row is the half-cell row around the actual map), random placements to completion with n-ary
  steps 1+2 and the dead-block check (make_random_tiling_page.run). Only real blocks need covering; only interior
  cells are selected, half-cells only forced. Left, the map of squares: dark = chosen on the board before, numbered
  colour = chosen in that placement step, grey = blocked, white = free (all its blocks covered - optional). Right,
  real space: each chosen cell (i,j) as its 2x2 square on pixels (i..i+1, j..j+1); the tinted outer ring lies
  outside the actual map and needs no cover. Inside it every pixel is covered and no two chosen cells are diagonal
  neighbours."""


def main(runs=RUNS, name="final_tilings", title="Four final tilings", lede=None):
    body = "".join(section(k, s) for k, s in runs)
    doc = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{CSS}
.wrap {{ max-width:1500px }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:1rem; align-items:start }}
@media (max-width:900px) {{ .pair {{ grid-template-columns:1fr }} }}
.pair h3 {{ margin:0 0 .4rem; font-size:1rem }}
h2 {{ margin:1.8rem 0 .2rem; font-size:1.2rem }}
svg .free {{ fill:var(--panel); stroke:var(--muted); stroke-width:1 }} svg .cho {{ fill:var(--fg); opacity:.85 }}
svg .blk {{ fill:var(--blk); opacity:.6 }} svg .tile {{ stroke:var(--muted); stroke-width:1 }} svg .ax {{ font-size:10px; fill:var(--muted) }}
svg .rcell {{ fill:var(--panel); stroke:var(--rule); stroke-width:.6 }}
svg .rmargin {{ fill:var(--zone); stroke:var(--rule); stroke-width:.6 }}
</style>
<div class="wrap">
  <nav><a href="random_tiling_23e_r3.html">random tiling, map 23e</a></nav>
  <h1>{title}</h1>
  <p class="lede">{lede or DEFAULT_LEDE}</p>
  {body}
</div>
"""
    path = os.path.join(OUT_DIR, name + ".html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print("wrote", os.path.normpath(path))


DEFAULT_LEDE = """Random placements to completion with n-ary steps 1+2 and the dead-block check
  (make_random_tiling_page.run). Left, the map of squares: each cell is a possible 2x2 square; dark = chosen on the
  board before, numbered colour = chosen in that placement step (selected or forced), grey = blocked. Right, real
  space: each chosen cell (i,j) drawn as its 2x2 square on real cells (i..i+1, j..j+1) - the board's own squares
  grey, the placed ones in their step's colour; squares overlap where chosen cells are horizontal or vertical
  neighbours. Every real cell is covered and no two chosen cells are diagonal neighbours."""


if __name__ == "__main__":
    main()
    main(ZIPPER_RUNS, "final_tilings_zipper", "Four final tilings, zipper margins", ZIPPER_LEDE)
