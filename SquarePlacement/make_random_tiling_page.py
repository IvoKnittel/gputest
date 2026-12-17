"""Random placements until the tiling is complete (Ivo, 2026-12-17: "now go
on with random placements until a tiling is complete").

The loop itself is algo/placement.py (since 2026-12-17); this page runs it on
an original map and draws every step.
One placement step = one superlattice phase as placement tiles:
  1. mem_for on the current states (Base.init_map), Pyramid.nary_step1 with
     compounds (steps 1 + 2) to convergence;
  2. a random selection: the phase's placement tiles in random order, per
     tile its eligible candidates in random order, the first one taken for
     which steps 1+2 predict no contradiction together with the ones taken
     before (as on nary_step2_<key>.html);
  3. the selection written into the map: chosen, their diagonal neighbours
     blocked, then every open seat filled to a fixed point
     (algo.seats.fill_open_seats).
Checked per step: the cells chosen in 3 = the prediction (the selection plus
every cell its units force), and no 2x2 block left that nothing can cover
(find_holes). Phases in the order (1,1), (0,0), (0,1), (1,0), repeated; a phase
with no free cell in its tiles is skipped. Ends when no cell is free (complete)
or when a full cycle of phases places nothing (stuck).
Zipper maps (2026-12-17, Ivo: "create 4 more maps, but with zipper
margins"): key "z<seed>" = originalMaps.zipper_swept_map(seed), with
its actual map (interior; DeviceMemory(interior=...), Base.init_map
restricts the conditions to it). Only real blocks need covering (seats,
holes, dead blocks); only interior cells are selected - half-cells are
not candidates yet (TODO 2026-11-15), they are only forced. Complete when
no real block is left without a chosen corner (free cells whose blocks are
all covered may stay).
Run: python make_random_tiling_page.py [key [rng seed]]"""
import os
import sys

from algo import placement
from algo.placement import superlattice_tiles
from algo.map_of_squares import StateEnum as S
from make_skeleton_pages import CSS
from make_nary_step1_page import OUT_DIR, CELL, PAD
from originalMaps import load

STEP_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#e377c2", "#8c564b",
               "#bcbd22", "#7f7f7f", "#393b79", "#637939"]


def run(key, seed, check_dead=True):
    """algo.placement.run on the original map key (originalMaps.load)."""
    st, shape, interior = load(key)
    return placement.run(st, shape, interior, seed, check_dead)


def draw(st, shape, extra, tiles=()):
    rows, cols = shape
    w, h = PAD + cols * CELL + 6, PAD + rows * CELL + 6
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img">']
    for i in range(cols):
        out.append(f'<text x="{PAD + i * CELL + CELL / 2}" y="{PAD - 8}" text-anchor="middle" class="ax">{i}</text>')
    for i in range(rows):
        out.append(f'<text x="{PAD - 5}" y="{PAD + i * CELL + CELL / 2 + 3}" text-anchor="end" class="ax">{i}</text>')
    for t in tiles:
        out.append(f'<rect x="{PAD + t[1] * 3 * CELL}" y="{PAD + t[0] * 3 * CELL}" width="{3 * CELL}" '
                   f'height="{3 * CELL}" fill="#4a7bd0" opacity=".10"/>')
    for (r, c), s in st.items():
        cls = {S.free: "free", S.chosen: "cho", S.blocked: "blk"}[s]
        out.append(f'<rect x="{PAD + c * CELL + 2}" y="{PAD + r * CELL + 2}" width="{CELL - 4}" '
                   f'height="{CELL - 4}" rx="3" class="{cls}"/>')
    out.extend(extra)
    for k in range(0, cols + 1, 3):
        out.append(f'<line x1="{PAD + k * CELL}" y1="{PAD}" x2="{PAD + k * CELL}" y2="{PAD + rows * CELL}" class="tile"/>')
    for k in range(0, rows + 1, 3):
        out.append(f'<line x1="{PAD}" y1="{PAD + k * CELL}" x2="{PAD + cols * CELL}" y2="{PAD + k * CELL}" class="tile"/>')
    out.append("</svg>")
    return "".join(out)


def cell_box(x, colr, label, title, strong):
    return (f'<rect x="{PAD + x[1] * CELL + 2}" y="{PAD + x[0] * CELL + 2}" width="{CELL - 4}" height="{CELL - 4}" rx="3" '
            f'fill="{colr}" fill-opacity="{".95" if strong else ".55"}" stroke="{colr}" stroke-width="{3 if strong else 1}">'
            f'<title>{title}</title></rect>'
            f'<text x="{PAD + x[1] * CELL + CELL / 2}" y="{PAD + x[0] * CELL + CELL / 2 + 4}" text-anchor="middle" '
            f'style="font-size:11px;fill:#fff;font-weight:{700 if strong else 400}">{label}</text>')


def main(key="23e", seed=1):
    st0, shape, steps, complete = run(key, seed)
    fmt = lambda xs: ", ".join(f"({a},{b})" for a, b in sorted(xs)) or "none"
    tiles_n = (shape[0] // 3, shape[1] // 3)
    parts, step_of = [], {}
    n = 0
    for s in steps:
        if not s["picked"]:
            parts.append(f'<p><b>Phase {s["phase"]}</b>: {s["eligible"]} eligible of {s["candidates"]} candidates, '
                         f'nothing placed.</p>')
            continue
        n += 1
        colr = STEP_COLORS[(n - 1) % len(STEP_COLORS)]
        extra = []
        for x in sorted(s["chosen"]):
            step_of[x] = n
            extra.append(cell_box(x, colr, "", f"({x[0]},{x[1]}) {'selected' if x in s['picked'] else 'forced'}",
                                  x in s["picked"]))
        ok = s["chosen"] == s["predicted"]
        tiles = superlattice_tiles(*tiles_n, s["phase"])
        parts.append(
            f'<h3>Step {n}: phase {s["phase"]}</h3><p>{s["candidates"]} candidates, {s["eligible"]} eligible after '
            f'{s["rounds"]} rounds ({s["compounds"]} compounds with links, {s["blocked_compounds"]} contradictory; '
            f'{s["seconds"]:.1f} s). Selected ({len(s["picked"])}, strong frame): {fmt(s["picked"])}. '
            f'Written into the map: {len(s["chosen"])} cells chosen - '
            f'{"equal to" if ok else "<b>NOT equal to</b>"} the prediction'
            + ("" if ok else f" (only placed: {fmt(s['chosen'] - s['predicted'])}; only predicted: "
                             f"{fmt(s['predicted'] - s['chosen'])})")
            + f'. Turned down by the dead-block check: '
            + (", ".join(f"({c[0]},{c[1]}) ({len(d)} dead blocks, e.g. at {d[0]})" for c, d in sorted(s["rejected"].items())) or "none")
            + f'. Holes: {fmt(s["holes"])}. Free cells left: {s["free_left"]}.</p>'
            f'<div class="card">{draw(s["before"], shape, extra, tiles)}</div>')
    final_extra = [cell_box(x, STEP_COLORS[(k - 1) % len(STEP_COLORS)], str(k), f"({x[0]},{x[1]}) step {k}", False)
                   for x, k in step_of.items()]
    all_ok = all(s["chosen"] == s["predicted"] for s in steps if s["picked"])
    verdict = ("complete: no free cell left" if complete
               else "<b>stuck</b>: " + (f"holes {fmt(steps[-1]['holes'])}" if steps and steps[-1]["holes"]
                                         else f"{steps[-1]['free_left']} free cells, no phase places anything"))
    doc = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Random tiling, map {key}</title>
<style>{CSS}
svg .free {{ fill:var(--panel); stroke:var(--muted); stroke-width:1 }} svg .cho {{ fill:var(--fg); opacity:.85 }}
svg .blk {{ fill:var(--blk); opacity:.6 }} svg .tile {{ stroke:var(--muted); stroke-width:1 }} svg .ax {{ font-size:10px; fill:var(--muted) }}
h3 {{ margin:1.4rem 0 .2rem }}
</style>
<div class="wrap">
  <nav><a href="nary_step2_{key}.html">n-ary step 2, map {key}</a></nav>
  <h1>Map {key}: random placements until the tiling is complete</h1>
  <p class="lede">Per step one superlattice phase as placement tiles (blue tint), phases (1,1), (0,0), (0,1), (1,0) in turn:
  n-ary steps 1+2 to convergence on the current map, then a random selection (<code>random.Random({seed})</code>) -
  placement tiles in random order, per tile the first eligible candidate for which steps 1+2 predict no contradiction
  with the ones taken before and no dead block (an open 2x2 block - no chosen corner, none forced - none of whose free
  corners can be added to the selection without a contradiction; every free cell, not only candidates) - written into the map (chosen, diagonals blocked, open seats filled to a fixed point).
  Result: {verdict}. {n} placement steps; every step's chosen cells {"equal" if all_ok else "do <b>NOT</b> all equal"} the prediction.</p>
  <h2 style="margin:0;font-size:1.2rem">Final map</h2>
  <p>Chosen cells numbered by the step that chose them (selected or forced).</p>
  <div class="card">{draw(st0, shape, final_extra)}</div>
  <h2 style="margin:0;font-size:1.2rem">Steps</h2>
  <p>Each map is the state before the step; coloured: the cells the step chose, strong frame = selected.</p>
  {"".join(parts)}
</div>
"""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"random_tiling_{key}_r{seed}.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print("wrote", os.path.normpath(path), "-", re_plain(verdict), f"- {n} steps, prediction ok: {all_ok}")
    for s in steps:
        print(s["phase"], len(s["picked"]), s["eligible"], s["candidates"], s["rounds"], f'{s["seconds"]:.1f}s',
              "ok" if s["chosen"] == s["predicted"] else "MISMATCH", s["holes"], s["free_left"])
    return complete, all_ok


def re_plain(t):
    import re
    return re.sub("<[^>]+>", "", t)


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "23e"
    key = int(key) if key.isdigit() else key
    main(key, int(sys.argv[2]) if len(sys.argv) > 2 else 1)
