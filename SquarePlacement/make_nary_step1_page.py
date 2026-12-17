"""Generate html_out/blocking/nary_step1_<key>.html (Ivo, 2026-12-14: "show
the map after convergence and a random selection of candidates"):

1. the map after n-ary step 1 has converged (Pyramid.nary_step1): eligible
   candidates in their placement tile's colour and shape, the ineligible
   ones crossed (grey: single links, Phase1; red: found by the n-ary
   step), and the cells that got a collapse link (in some tile's
   .collapses) ringed;
2. a random selection of candidates - one per placement tile, in random
   order, a candidate taken only if its aliases block no cell of the ones
   taken so far - with every cell they force (their aliases after
   convergence). Checked against the oracle with all of them chosen
   together (all conditions, layer by layer): cells only the combination
   forces are the compounds of step 2, marked separately.
Run: python make_nary_step1_page.py [seed]"""
import os
import random
import sys

import numpy as np

from algo.map_of_squares import StateEnum as S
from make_skeleton_pages import CSS
from algo.cores import Pyramid, Base
from test_entries_pass import mem_for
from test_nary_superlattice import superlattice_tiles
from make_original_map_page import COLORS, SHAPES, marker
from originalMaps import board
from oracle import forced_closure as oracle

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "html_out", "blocking")
PLACEMENT = superlattice_tiles(7, 7, (1, 1))
CELL, PAD = 34, 26
KEY = "23e"


def blocks(a_cells, b_cells):
    return any((a[0] + dr, a[1] + dc) in b_cells for a in a_cells for dr in (-1, 1) for dc in (-1, 1))


def draw(st, shape, cells_extra):
    rows, cols = shape
    w, h = PAD + cols * CELL + 6, PAD + rows * CELL + 6
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img">']
    for i in range(cols):
        out.append(f'<text x="{PAD + i * CELL + CELL / 2}" y="{PAD - 8}" text-anchor="middle" class="ax">{i}</text>')
    for i in range(rows):
        out.append(f'<text x="{PAD - 5}" y="{PAD + i * CELL + CELL / 2 + 3}" text-anchor="end" class="ax">{i}</text>')
    for t in sorted(PLACEMENT):
        out.append(f'<rect x="{PAD + t[1] * 3 * CELL}" y="{PAD + t[0] * 3 * CELL}" width="{3 * CELL}" '
                   f'height="{3 * CELL}" fill="{COLORS[sorted(PLACEMENT).index(t)]}" opacity=".18"/>')
    for (r, c), s in st.items():
        cls = {S.free: "free", S.chosen: "cho", S.blocked: "blk"}[s]
        out.append(f'<rect x="{PAD + c * CELL + 2}" y="{PAD + r * CELL + 2}" width="{CELL - 4}" '
                   f'height="{CELL - 4}" rx="3" class="{cls}"/>')
    out.extend(cells_extra)
    for k in range(0, cols + 1, 3):
        out.append(f'<line x1="{PAD + k * CELL}" y1="{PAD}" x2="{PAD + k * CELL}" y2="{PAD + rows * CELL}" class="tile"/>')
    for k in range(0, rows + 1, 3):
        out.append(f'<line x1="{PAD}" y1="{PAD + k * CELL}" x2="{PAD + cols * CELL}" y2="{PAD + k * CELL}" class="tile"/>')
    out.append("</svg>")
    return "".join(out)


def cross(x, colr, title):
    cx, cy = PAD + x[1] * CELL, PAD + x[0] * CELL
    return (f'<g style="stroke:{colr};stroke-width:3;stroke-linecap:round"><title>{title}</title>'
            f'<line x1="{cx + 7}" y1="{cy + 7}" x2="{cx + CELL - 7}" y2="{cy + CELL - 7}"/>'
            f'<line x1="{cx + CELL - 7}" y1="{cy + 7}" x2="{cx + 7}" y2="{cy + CELL - 7}"/></g>')


SELECTIONS = (1, 2, 3)   # random seeds of the selections drawn (23e: 2 forces extra cells together, 3 is contradictory)


def selection_figure(st, shape, m0, aliases, eligible, color, seed, predict=None):
    """Figure 2 for one random selection: (svg, text)."""
    rng = random.Random(seed)
    groups = {}
    for c in eligible:
        groups.setdefault(Pyramid.placement_tile_of(c), []).append(c)
    picked = []
    for g in rng.sample(sorted(groups), len(groups)):
        for c in rng.sample(groups[g], len(groups[g])):
            ok = (predict(picked + [c]) is not None if predict
                  else not any(blocks(aliases[c], aliases[p]) for p in picked))
            if ok:
                picked.append(c)
                break
    picked.sort()
    union = set().union(*(aliases[c] for c in picked))
    forced, bad = oracle(m0, picked)
    only_together = sorted(forced - union)
    predicted = predict(picked) if predict else None
    by_compounds = sorted(predicted - union) if predicted is not None else []
    extra = []
    by_cell = {}
    for c in picked:
        for y in sorted(aliases[c] - {c}):
            by_cell.setdefault(y, []).append(c)
    for y, cs in by_cell.items():
        for k, c in enumerate(cs):
            g = Pyramid.placement_tile_of(c)
            extra.append(marker(g, PAD + y[1] * CELL + 9 + (k % 3) * 9, PAD + y[0] * CELL + 10 + (k // 3) * 9, 3.6,
                                f"fill:{color[g]}", f"({y[0]},{y[1]}) forced by ({c[0]},{c[1]})"))
    for c in picked:
        g = Pyramid.placement_tile_of(c)
        extra.append(f'<rect x="{PAD + c[1] * CELL + 2}" y="{PAD + c[0] * CELL + 2}" width="{CELL - 4}" height="{CELL - 4}" '
                     f'rx="3" fill="{color[g]}" fill-opacity=".35" stroke="{color[g]}" stroke-width="2.5"/>')
        extra.append(marker(g, PAD + c[1] * CELL + CELL / 2, PAD + c[0] * CELL + CELL / 2, 9,
                            f"fill:{color[g]};stroke:#fff;stroke-width:1.2", f"selected ({c[0]},{c[1]})"))
    for y in only_together:
        extra.append(f'<rect x="{PAD + y[1] * CELL + 4}" y="{PAD + y[0] * CELL + 4}" width="{CELL - 8}" height="{CELL - 8}" '
                     f'fill="none" stroke="#000" stroke-width="2.5"><title>({y[0]},{y[1]}) forced only by the selection together</title></rect>')
    for y in (bad or ()):
        extra.append(f'<rect x="{PAD + y[1] * CELL + 1}" y="{PAD + y[0] * CELL + 1}" width="{CELL - 2}" height="{CELL - 2}" '
                     f'fill="none" stroke="#d00" stroke-width="4"><title>({y[0]},{y[1]}): first contradiction of the selection</title></rect>')
    for y in by_compounds:
        extra.append(f'<circle cx="{PAD + y[1] * CELL + CELL / 2}" cy="{PAD + y[0] * CELL + CELL / 2 + 4}" r="5" fill="#000">'
                     f'<title>({y[0]},{y[1]}) forced by a compound of the selection (step 2)</title></circle>')
    fmt = lambda xs: ", ".join(f"({a},{b})" for a, b in xs) or "none"
    step2 = (f" Steps 1+2 predicted: {'contradictory' if predicted is None else str(len(predicted)) + ' cells'}"
             f" - {'equal to' if (predicted is None) == bool(bad) and (bad or predicted == forced) else 'NOT equal to'} the oracle;"
             f" black dots: cells forced by compounds of the selection ({fmt(by_compounds)})." if predict else "")
    text = (f"<b>random.Random({seed})</b>: {fmt(picked)}. Oracle with all {len(picked)} chosen together: {len(forced)} cells, "
            + (f"<b>contradiction</b> - red frames: ({bad[0][0]},{bad[0][1]}) and ({bad[1][0]},{bad[1][1]}) block each other (the oracle stops at that layer)" if bad else "no contradiction")
            + f"; forced only by the selection together (black squares): {fmt(only_together)}." + step2)
    return draw(st, shape, extra), text


def main(key=KEY, seeds=SELECTIONS, compounds=False):
    st, shape = board(key)
    m0 = mem_for(st, shape, PLACEMENT, 3, 0).map
    phase1 = Pyramid.single_link_phase1(mem_for(st, shape, PLACEMENT, 3, 0))[0]
    mem = mem_for(st, shape, PLACEMENT, 3, 0)
    from algo import cores
    ineligible, rounds = Pyramid.nary_step1(mem, compounds=compounds)
    aliases = Base.candidate_aliases(mem)
    full = Base.full_aliases(aliases)
    comps = dict(cores.COMPOUNDS)
    Pyramid.set_suspended(())
    Pyramid.set_compounds({})
    aliases = {u: a for u, a in aliases.items() if u not in comps}
    members_of = {u: comps.get(u, frozenset({u})) for u in full}

    def predict(selection):
        """Steps 1+2: None (contradictory) or the cells forced by every
        unit - candidate or compound - whose members lie in the selection."""
        sel = frozenset(selection)
        if any(bs <= sel for bs in mem.blocked_compounds):
            return None
        cells = set().union(*(full[u] for u in full if members_of[u] <= sel))
        if any((a[0] + 1, a[1] + d) in cells for a in cells for d in (-1, 1)):
            return None
        return cells
    order = sorted(PLACEMENT)
    color = {t: COLORS[k] for k, t in enumerate(order)}
    cands = [x for x in sorted(st) if st[x] == S.free and Pyramid.in_placement_tile(x)]
    eligible = [c for c in cands if c not in ineligible]
    by_phase1 = [c for c in cands if c in phase1]
    by_nary = [c for c in cands if c in ineligible and c not in phase1]
    targets = {}
    for (c, y), (_cells, rnd) in mem.collapse_links.items():
        targets.setdefault(y, []).append((c, rnd))

    # figure 1: after convergence
    extra = []
    for y, cs in sorted(targets.items()):
        def name(c):
            return ("{" + " ".join(f"({a},{b})" for a, b in sorted(comps[c])) + "}") if c in comps else f"({c[0]},{c[1]})"
        title = f"({y[0]},{y[1]}): collapse link from " + ", ".join(f"{name(c)} round {r}" for c, r in sorted(cs, key=repr))
        extra.append(f'<circle cx="{PAD + y[1] * CELL + CELL / 2}" cy="{PAD + y[0] * CELL + CELL / 2}" r="{CELL / 2 - 4}" '
                     f'fill="none" stroke="#e07000" stroke-width="2.5" stroke-dasharray="4 2"><title>{title}</title></circle>')
    for c in eligible:
        g = Pyramid.placement_tile_of(c)
        extra.append(marker(g, PAD + c[1] * CELL + CELL / 2, PAD + c[0] * CELL + CELL / 2, 7,
                            f"fill:{color[g]}", f"candidate ({c[0]},{c[1]}), eligible: {len(aliases[c])} cells"))
    for c in by_phase1:
        extra.append(cross(c, "#888", f"({c[0]},{c[1]}) ineligible by single links (Phase1)"))
    for c in by_nary:
        extra.append(cross(c, "#d00", f"({c[0]},{c[1]}) ineligible by the n-ary step"))
    fig1 = draw(st, shape, extra)

    sel = [selection_figure(st, shape, m0, aliases, eligible, color, sd, predict if compounds else None) for sd in seeds]
    sel_html = "".join(f'<p>{t}</p><div class="card">{f}</div>' for f, t in sel)
    fmt = lambda xs: ", ".join(f"({a},{b})" for a, b in xs) or "none"
    shapes_txt = ", ".join(f"({a},{b}) {k}" for (a, b), k in sorted(SHAPES.items()))
    rounds_txt = "; ".join(f"round {k + 1}: {len(new)} links, {len(bad_)} suspended" + (f" ({fmt(bad_)})" if bad_ else "")
                           for k, (new, bad_) in enumerate(rounds))
    legend = "".join(f'<span><svg width="16" height="16">{marker(t, 8, 8, 6, "fill:" + color[t])}</svg>({t[0]},{t[1]})</span>' for t in order)
    doc = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>N-ary step 1, map {key}</title>
<style>{CSS}
svg .free {{ fill:var(--panel); stroke:var(--muted); stroke-width:1 }} svg .cho {{ fill:var(--fg); opacity:.85 }}
svg .blk {{ fill:var(--blk); opacity:.6 }} svg .tile {{ stroke:var(--muted); stroke-width:1 }} svg .ax {{ font-size:10px; fill:var(--muted) }}
.legend {{ display:flex; flex-wrap:wrap; gap:.4rem 1.2rem; margin:.6rem 0 }} .legend span {{ display:inline-flex; gap:.35rem; align-items:center }}
</style>
<div class="wrap">
  <nav><a href="original_map_seed{key}.html">map {key}</a> <a href="entries_pass.html">entries pass</a></nav>
  <h1>Map {key} after n-ary step {'1 and 2' if compounds else '1'} has converged</h1>
  <p class="lede"><code>Pyramid.nary_step1</code>: Phase1 on single links once, then rounds on one pyramid - up and down, the candidates' aliases, the contradictory ones suspended, every full collapse of a single candidate kept as a link in the <code>.collapses</code> of the tile holding its cell - until a round adds nothing. {rounds_txt}. {len(mem.collapse_links)} links in the tiles, nothing written into the map.{f" Step 2 (compounds of the units of a tile and its 8 neighbours, at most 3 candidates): {len(comps)} compounds with links, {len(mem.blocked_compounds)} contradictory compounds." if compounds else ""}</p>
  <div class="legend">{legend}</div>
  <h2 style="margin:0;font-size:1.2rem">1. After convergence</h2>
  <p>Symbol: an eligible candidate, in its placement tile's colour and shape ({len(eligible)}). Grey cross: ineligible by single links (Phase1, {len(by_phase1)}): {fmt(by_phase1)}. Red cross: ineligible found by the n-ary step ({len(by_nary)}): {fmt(by_nary)}. Orange dashed ring: a cell with a collapse link ({len(targets)} cells; hover for the candidates and rounds). Shapes: {shapes_txt}.</p>
  <div class="card">{fig1}</div>
  <h2 style="margin:0;font-size:1.2rem">2. Random selections of candidates</h2>
  <p>One eligible candidate per placement tile, placement tiles in random order, a candidate taken only if {'steps 1+2 predict no contradiction for it together with the ones taken before' if compounds else 'none of the cells it forces blocks a cell forced by one taken before'}. Large symbol on a filled cell: a selected candidate; small symbols: the cells it forces (its aliases after convergence), one per selected candidate forcing the cell. Each selection is checked against the oracle with all of them chosen together (all conditions, layer by layer): what it forces beyond the single candidates' aliases is compound work (step 2).</p>
  {sel_html}
</div>
"""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"nary_step{'2' if compounds else '1'}_{key}.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    main(KEY, tuple(int(a) for a in sys.argv[1:]) or SELECTIONS)
    main(KEY, tuple(int(a) for a in sys.argv[1:]) or SELECTIONS, compounds=True)
