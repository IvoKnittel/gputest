"""Generate html_out/blocking/original_map_seed<k>.html: the original swept
map of seed k (seed 2 as in trial_blocks.html; seed 11 found 2026-12-09 as
a map with a tile reached by three or more placement tiles, one of them in
another supertile; seed 12 found the same day with dots from two other
supertiles) (21x21, as in trial_blocks.html, before any fairy round) - state
only (free / chosen / blocked), with the candidate tiles (superlattice
phase (1,1), the placement tiles of test_block_explicit_pass.MAPS)
highlighted, each in its own colour. Then the entries pass
(Pyramid.entries_pass) runs on the map, and a second map shows only the
base tiles: one dot per placement tile whose candidates' chains reach the
tile, in that placement tile's colour, at its position in the 3x3 layout
of placement tiles. Run: python make_original_map_page.py"""
import colorsys
import math
import os

import numpy as np

from algo.map_of_squares import StateEnum as S
from make_skeleton_pages import CSS
from algo.cores import Pyramid, Base
from test_entries_pass import mem_for
from test_block_explicit_pass import first_contradiction
from test_nary_superlattice import superlattice_tiles
from originalMaps import completable_swept_map, apply_edits, VARIANTS

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "html_out", "blocking")
CELL, PAD = 26, 24
TCELL = 72
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#0fa3b1", "#f032e6", "#9a6324", "#6b7a00"]


PLACEMENT = superlattice_tiles(7, 7, (1, 1))
DETAIL = {12: (2, 0), 23: (2, 2), "23e": (5, 2)}      # seed -> base tile drawn cell by cell, with its neighbourhood
MARGIN = 2                 # cells of the neighbouring tiles drawn around it
DCELL = 92
SHOW_NARY1 = False         # n-ary round-1 marks on map 1 (shown 2026-12-10, removed the same day)
NARY_COLORS = ["#d00000", "#1f5fe0", "#0a9a2a", "#e08a00", "#9b30d0", "#00a0a0", "#c02080", "#606000"]
SPAN = 36                  # degrees of hue per placement tile in the tile detail
# key -> alternatives (formerly "families", renamed by Ivo 2026-12-10) drawn as separate detail figures: (name, cell) - the
# candidates whose chain forces that cell (Ivo, 2026-12-10, tile (4,2) of 23e:
# alternative A forces (12,7), alternative B (13,8); the two block each other)
# key -> MARGIN override for the detail figure: cells, or (up, down, left, right);
# 23e reaches right to column 15 so (17,15), the cross, is in the picture
# both keyed by (page key, tile): kept for tile (4,2) of 23e
DETAIL_MARGIN = {("23e", (4, 2)): (4, 4, 4, 7)}
DETAIL_ALTERNATIVES = {("23e", (4, 2)): [("A", (12, 7)), ("B", (13, 8))]}
# marker shape per placement tile in the detail (Ivo, 2026-12-10); others: dot
SHAPES = {(3, 1): "dot", (5, 1): "square", (3, 3): "diamond", (5, 3): "triangle", (5, 5): "cross",
          (1, 1): "vtriangle", (1, 3): "star", (1, 5): "hexagon", (3, 5): "ring"}


def marker(g, cx, cy, r, style, title=""):
    """The placement tile g's marker (SHAPES) centred at (cx, cy)."""
    kind = SHAPES.get(g, "dot")
    tt = f"<title>{title}</title>" if title else ""
    if kind == "square":
        return f'<rect x="{cx - r * .9:.1f}" y="{cy - r * .9:.1f}" width="{r * 1.8:.1f}" height="{r * 1.8:.1f}" style="{style}">{tt}</rect>'
    if kind == "diamond":
        d = r * 1.25
        return f'<polygon points="{cx},{cy - d:.1f} {cx + d:.1f},{cy} {cx},{cy + d:.1f} {cx - d:.1f},{cy}" style="{style}">{tt}</polygon>'
    if kind == "triangle":
        d = r * 1.3
        return f'<polygon points="{cx},{cy - d:.1f} {cx + d:.1f},{cy + d * .75:.1f} {cx - d:.1f},{cy + d * .75:.1f}" style="{style}">{tt}</polygon>'
    if kind == "vtriangle":
        d = r * 1.3
        return f'<polygon points="{cx},{cy + d:.1f} {cx + d:.1f},{cy - d * .75:.1f} {cx - d:.1f},{cy - d * .75:.1f}" style="{style}">{tt}</polygon>'
    if kind in ("star", "hexagon"):
        n, rr = (5, r * 1.35) if kind == "star" else (6, r * 1.15)
        pts = []
        for k in range(2 * n if kind == "star" else n):
            a = math.pi * (k / n if kind == "star" else 2 * k / n) - math.pi / 2
            rad = rr if kind == "hexagon" or k % 2 == 0 else rr * .45
            pts.append(f"{cx + rad * math.cos(a):.1f},{cy + rad * math.sin(a):.1f}")
        return f'<polygon points="{" ".join(pts)}" style="{style}">{tt}</polygon>'
    if kind == "ring":
        return f'<circle cx="{cx}" cy="{cy}" r="{r * .8:.1f}" style="{style};fill-opacity:0;stroke-width:{max(2, r * .45):.1f};stroke:{style.split("fill:")[1].split(";")[0]}">{tt}</circle>'
    if kind == "cross":
        a, b = r * 1.2, r * .4
        pts = [(-b, -a), (b, -a), (b, -b), (a, -b), (a, b), (b, b), (b, a), (-b, a), (-b, b), (-a, b), (-a, -b), (-b, -b)]
        return '<polygon points="' + " ".join(f"{cx + u:.1f},{cy + v:.1f}" for u, v in pts) + f'" style="{style}">{tt}</polygon>'
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" style="{style}">{tt}</circle>'


def tile_detail(mem, t, st, color, family=None, margin=MARGIN):
    """Base tile t and MARGIN cells of the neighbouring tiles around it. A
    candidate's chain is followed through all tiles (the whole map's single
    links - what the tiles' terms combine to); every drawn cell it forces
    gets a small dot in the candidate's hue. Candidates: every free
    candidate whose chain reaches a drawn cell; one hue band (SPAN degrees)
    around each placement tile's colour from the maps above; a candidate
    lying in the drawn area is a filled cell in its hue. family = (name,
    cell): only the candidates whose chain forces that cell. Marker shape
    per placement tile: SHAPES."""
    m = mem.map
    tile = mem.pyramid[0][t]
    (r0, r1), (c0, c1) = tile.realm
    mu, md, ml, mr = margin if isinstance(margin, tuple) else (margin,) * 4
    R0, R1 = max(0, r0 - mu), min(m.shape[0], r1 + md)
    C0, C1 = max(0, c0 - ml), min(m.shape[1], c1 + mr)
    window = {(r, c) for r in range(R0, R1) for c in range(C0, C1)}
    # Phase1 first (Ivo, 2026-12-10: "(3,7) and (4,8) cannot be forced by the
    # same candidate"): a candidate whose chain holds two cells that block
    # each other is ineligible - it gets no dots, only a line in the legend
    ineligible = Pyramid.single_link_phase1(mem_for(st, m.shape, PLACEMENT, 3, 0))[0]
    succ = Base._single_forcers(m)
    reach = {}
    for x in np.ndindex(m.shape):
        if m[x].state != S.free or not Pyramid.is_candidate(x):
            continue
        seen, stack = {x}, [x]
        while stack:
            for y in succ.get(stack.pop(), ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        if seen & window:
            reach[x] = seen
    removed = sorted(c for c in reach if c in ineligible)
    reach = {c: r_ for c, r_ in reach.items() if c not in ineligible}
    if family:
        reach = {c: r_ for c, r_ in reach.items() if family[1] in r_}
    groups = {}
    for c in reach:
        groups.setdefault(Pyramid.placement_tile_of(c), []).append(c)
    hsl = {}
    for g, members in groups.items():
        h0, l0, s0 = colorsys.rgb_to_hls(*(int(color[g][i:i + 2], 16) / 255 for i in (1, 3, 5)))
        members.sort()
        for k, c in enumerate(members):
            off = (k / (len(members) - 1) - 0.5) * SPAN if len(members) > 1 else 0
            hsl[c] = (round(h0 * 360 + off) % 360, round(s0 * 100), round(l0 * 100))

    def col(c, dl=0):
        h_, s_, l_ = hsl[c]
        return f"hsl({h_},{s_}%,{max(0, min(100, l_ + dl))}%)"
    forced_by = {}
    for c in sorted(reach, key=lambda c: (Pyramid.placement_tile_of(c), c)):
        for y in reach[c] & window:
            if y != c:
                forced_by.setdefault(y, []).append(c)
    w, h = PAD + (C1 - C0) * DCELL + 6, PAD + (R1 - R0) * DCELL + 6
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="tile {t} and its neighbourhood">']
    for i in range(C1 - C0):
        out.append(f'<text x="{PAD + i * DCELL + DCELL / 2}" y="{PAD - 7}" text-anchor="middle" class="ax">{C0 + i}</text>')
    for i in range(R1 - R0):
        out.append(f'<text x="{PAD - 5}" y="{PAD + i * DCELL + DCELL / 2 + 3}" text-anchor="end" class="ax">{R0 + i}</text>')
    for r in range(R0, R1):
        for c in range(C0, C1):
            x, y = PAD + (c - C0) * DCELL, PAD + (r - R0) * DCELL
            if (r, c) in hsl:
                style = f'fill:{col((r, c))};fill-opacity:.3;stroke:{col((r, c), -12)};stroke-width:3'
                out.append(f'<rect x="{x + 3}" y="{y + 3}" width="{DCELL - 6}" height="{DCELL - 6}" rx="5" style="{style}"/>')
                # the candidate itself: its placement tile's marker, large
                out.append(marker(Pyramid.placement_tile_of((r, c)), x + DCELL / 2, y + DCELL * .68, 15,
                                  f"fill:{col((r, c))};stroke:#fff;stroke-width:1.5", f"candidate ({r},{c})"))
            else:
                cls = {S.free: "free", S.chosen: "cho", S.blocked: "blk"}[st[(r, c)]]
                out.append(f'<rect x="{x + 3}" y="{y + 3}" width="{DCELL - 6}" height="{DCELL - 6}" rx="5" class="{cls}"/>')
            out.append(f'<text x="{x + 7}" y="{y + 15}" class="ax">({r},{c})</text>')
            for k, cand in enumerate(forced_by.get((r, c), ())):
                cx = x + 13 + (k % 6) * 13.2
                cy = y + 27 + (k // 6) * 13.2
                out.append(marker(Pyramid.placement_tile_of(cand), cx, cy, 5.5, f"fill:{col(cand)}",
                                  f"forced by candidate ({cand[0]},{cand[1]})"))
    for k in range(C0, C1 + 1):
        if k % 3 == 0:
            out.append(f'<line x1="{PAD + (k - C0) * DCELL}" y1="{PAD}" x2="{PAD + (k - C0) * DCELL}" y2="{PAD + (R1 - R0) * DCELL}" class="tile"/>')
    for k in range(R0, R1 + 1):
        if k % 3 == 0:
            out.append(f'<line x1="{PAD}" y1="{PAD + (k - R0) * DCELL}" x2="{PAD + (C1 - C0) * DCELL}" y2="{PAD + (k - R0) * DCELL}" class="tile"/>')
    out.append(f'<rect x="{PAD + (c0 - C0) * DCELL}" y="{PAD + (r0 - R0) * DCELL}" width="{(c1 - c0) * DCELL}" '
               f'height="{(r1 - r0) * DCELL}" class="super"/>')
    out.append("</svg>")
    legend = []
    for g in sorted(groups):
        items = "".join(f'<span><svg width="16" height="16">{marker(g, 8, 8, 6, f"fill:{col(c)}")}</svg>'
                        f'({c[0]},{c[1]}): {len(reach[c] & window - {c})}</span>' for c in groups[g])
        legend.append(f'<div class="lg"><b>placement tile ({g[0]},{g[1]})</b>{items}</div>')
    mtxt = (f"{mu} cells" if len({mu, md, ml, mr}) == 1 else f"{mu}/{md}/{ml}/{mr} cells (up/down/left/right)")
    fam_h = f" - alternative {family[0]}" if family else ""
    fam_p = (f" Only alternative {family[0]}: the candidates whose chain forces ({family[1][0]},{family[1][1]})." if family else "")
    shape_p = " Marker per placement tile: " + ", ".join(f"({a},{b}) {k}" for (a, b), k in sorted(SHAPES.items())) + ", others dot."
    removed_txt = ", ".join(f"({a},{b})" for a, b in removed) or "none"
    legend.append(f'<div class="lg"><b>removed by Phase1</b><span>{removed_txt}</span></div>')
    return f"""
  <h2 style="margin:0;font-size:1.2rem">Tile ({t[0]},{t[1]}) and {mtxt} around it{fam_h}</h2>
  <p>Base tile ({t[0]},{t[1]}) (fat frame) and {mtxt} of the neighbouring tiles, rows {R0}-{R1 - 1}, cols {C0}-{C1 - 1}. Every candidate's chain is followed through all tiles; a drawn cell it forces gets a small dot in its hue ({len(forced_by)} cells forced). Phase1 runs first: a candidate whose chain holds two cells that block each other (diagonal neighbours) is ineligible and gets no dots - {len(removed)} of the candidates reaching the area are removed this way, {len(reach)} remain. Each placement tile keeps its colour from the maps above; its candidates get hues in a narrow band ({SPAN} degrees) around it; a candidate inside the drawn area is a filled cell in its hue with its marker drawn large. The number after a candidate in the legend: how many drawn cells it forces. Chosen cells dark, blocked grey; thin lines: base tiles.{shape_p}{fam_p}</p>
  <div class="legend lgs">{"".join(legend)}</div>
  <div class="card">{"".join(out)}</div>"""


def main(key):
    seed, edits = VARIANTS.get(key, (key, None))
    raw = completable_swept_map(7, 3, seed)[0]
    if edits:
        apply_edits(raw, edits)
    edit_txt = (" Edited by hand: " + ", ".join(f"({a},{b}) {v}" for (a, b), v in edits.items())
                + "; blocked cells recomputed from the chosen ones." if edits else "")
    tiles, size, origin = PLACEMENT, 3, 0
    m = raw
    st = {i: m[i].state for i in np.ndindex(m.shape)}
    rows, cols = m.shape
    w, h = PAD + cols * CELL + 6, PAD + rows * CELL + 6
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="swept seed {seed}, 21x21">']
    order = sorted(tiles)
    color = {t: COLORS[k] for k, t in enumerate(order)}
    for t in order:
        ci, cj = t
        out.append(f'<rect x="{PAD + (origin + cj * size) * CELL}" y="{PAD + (origin + ci * size) * CELL}" '
                   f'width="{size * CELL}" height="{size * CELL}" fill="{color[t]}" opacity=".28"/>')
    for i in range(cols):
        out.append(f'<text x="{PAD + i * CELL + CELL / 2}" y="{PAD - 7}" text-anchor="middle" class="ax">{i}</text>')
    for i in range(rows):
        out.append(f'<text x="{PAD - 5}" y="{PAD + i * CELL + CELL / 2 + 3}" text-anchor="end" class="ax">{i}</text>')
    counts = {S.free: 0, S.chosen: 0, S.blocked: 0}
    n_cand = 0
    for (r, c), s in st.items():
        counts[s] += 1
        x, y = PAD + c * CELL, PAD + r * CELL
        cls = {S.free: "free", S.chosen: "cho", S.blocked: "blk"}[s]
        out.append(f'<rect x="{x + 2}" y="{y + 2}" width="{CELL - 4}" height="{CELL - 4}" rx="3" class="{cls}"/>')
        pt = ((r - origin) // size, (c - origin) // size)
        if s == S.free and pt in tiles:
            n_cand += 1
            out.append(f'<circle cx="{x + CELL / 2}" cy="{y + CELL / 2}" r="5" fill="{color[pt]}"/>')
    for k in range(0, cols + 1, size):
        out.append(f'<line x1="{PAD + k * CELL}" y1="{PAD}" x2="{PAD + k * CELL}" y2="{PAD + rows * CELL}" class="tile"/>')
    for k in range(0, rows + 1, size):
        out.append(f'<line x1="{PAD}" y1="{PAD + k * CELL}" x2="{PAD + cols * CELL}" y2="{PAD + k * CELL}" class="tile"/>')
    # cells blocked by n-aries in the first round (Ivo, 2026-12-10): the
    # fairy's round 1 - every free cell's trial, all conditions, seats
    # layer by layer (test_block_explicit_pass.first_contradiction) - minus
    # what single links refute (Pyramid.single_link_phase1)
    removed = Pyramid.single_link_phase1(mem_for(st, m.shape, tiles, size, 0))[0]
    fairy1 = {x for x, v in st.items() if v == S.free and first_contradiction(st, x, m.shape)} if SHOW_NARY1 else set()
    nary1 = sorted(fairy1 - set(removed)) if SHOW_NARY1 else []
    for r, c in nary1:
        x, y = PAD + c * CELL, PAD + r * CELL
        out.append(f'<g class="nary1" style="stroke:{NARY_COLORS[nary1.index((r, c)) % len(NARY_COLORS)]}"><title>({r},{c}) blocked by n-aries in round 1</title>'
                   f'<line x1="{x + 5}" y1="{y + 5}" x2="{x + CELL - 5}" y2="{y + CELL - 5}"/>'
                   f'<line x1="{x + CELL - 5}" y1="{y + 5}" x2="{x + 5}" y2="{y + CELL - 5}"/></g>')
    out.append("</svg>")

    # the entries pass on this map
    # Phase1 first (2026-12-10): the candidates it finds ineligible are
    # suspended - no longer candidates - before the entries pass
    removed_c = sorted(x for x in removed if Pyramid.in_placement_tile(x))
    mem = mem_for(st, m.shape, tiles, size, 0)
    Pyramid.set_suspended(removed_c)
    Pyramid.entries_pass(mem)
    Pyramid.set_suspended(())
    base = mem.pyramid[0]
    # every n-ary blocked cell in its own colour, with the candidates whose
    # chain reaches it (they force an ineligible cell: ineligible too) and
    # the entry ids through which those chains enter its tile (Ivo,
    # 2026-12-10) - read from the entries pass of its tile
    nary_col = {x: NARY_COLORS[k % len(NARY_COLORS)] for k, x in enumerate(nary1)}
    nary_by = {}
    for x in nary1:
        tile = base[x[0] // size, x[1] // size]
        interior, forward, _exits, _ = Base.edges(tile)
        for c, ids in sorted(tile.entries.items()):
            if c == x:
                continue
            start = set()
            for e in ids:
                start |= {e} if e in interior else forward.get(e, set()) & interior
            if x in Base._walk_inside(start, interior, forward):
                nary_by.setdefault(x, []).append((c, sorted(e for e in ids if e != c)))
    for x in nary1:
        colx = nary_col[x]
        for c, ids in nary_by.get(x, ()):
            cx, cy = PAD + c[1] * CELL + CELL / 2, PAD + c[0] * CELL + CELL / 2
            out.insert(-1, f'<circle cx="{cx}" cy="{cy}" r="{CELL / 2 - 1.5}" fill="none" stroke="{colx}" stroke-width="3">'
                           f'<title>candidate ({c[0]},{c[1]}) reaches ({x[0]},{x[1]})</title></circle>')
            for e in ids:
                ex, ey = PAD + e[1] * CELL, PAD + e[0] * CELL
                out.insert(-1, f'<rect x="{ex + 4}" y="{ey + 4}" width="{CELL - 8}" height="{CELL - 8}" fill="none" '
                               f'stroke="{colx}" stroke-width="2.5" stroke-dasharray="3 2"><title>entry ({e[0]},{e[1]}) of ({c[0]},{c[1]}) into the tile of ({x[0]},{x[1]})</title></rect>')
    nary_legend = ("""
    <span><svg width="16" height="16"><line x1="3" y1="3" x2="13" y2="13" stroke="#d00" stroke-width="2.5"/><line x1="13" y1="3" x2="3" y2="13" stroke="#d00" stroke-width="2.5"/></svg>blocked by n-aries in round 1, one colour each (""" + str(len(nary1)) + """)</span>
    <span><svg width="16" height="16"><circle cx="8" cy="8" r="6.5" fill="none" stroke="#d00" stroke-width="2.5"/></svg>candidate reaching it</span>
    <span><svg width="16" height="16"><rect x="2" y="2" width="12" height="12" fill="none" stroke="#d00" stroke-width="2" stroke-dasharray="3 2"/></svg>its entry into the cell's tile</span>""" if SHOW_NARY1 else "")
    nary_txt = "; ".join(
        f'<span style="color:{nary_col[x]};font-weight:600">({x[0]},{x[1]})</span>: '
        + (", ".join(f"({c[0]},{c[1]})" + (" via " + " ".join(f"({e[0]},{e[1]})" for e in ids) if ids else " (directly: its own cell links into the tile, or lies in it)")
                     for c, ids in nary_by[x]) if x in nary_by else "no candidate reaches it")
        for x in nary1) or "none"
    nary_p = (" Crosses: the cells blocked by n-aries in the first round - the fairy's round 1 (every free cell placed on its own, all conditions and seats filled layer by layer until two cells block each other or a 2x2 block has no square left, <code>test_block_explicit_pass.first_contradiction</code>) refutes them, single links (<code>Pyramid.single_link_phase1</code>, " + str(len(set(removed))) + " cells) do not. Each has its own colour; a ring in that colour: a candidate whose single-link chain reaches the cell (so it is ineligible too); a dashed square: the entry id through which that chain enters the cell's tile (entries pass of the tile) - " + nary_txt + "." if SHOW_NARY1 else "")
    trows, tcols = base.shape
    supers = []
    for core in mem.pyramid[1].flat:
        (r0, r1), (c0, c1) = core.realm
        r1, c1 = min(r1, rows), min(c1, cols)
        supers.append((r0, r1, c0, c1))
        out.insert(-1, f'<rect x="{PAD + c0 * CELL}" y="{PAD + r0 * CELL}" width="{(c1 - c0) * CELL}" '
                       f'height="{(r1 - r0) * CELL}" class="super"/>')
    rank = {v: k for k, v in enumerate(sorted({a for a, _b in tiles}))}
    crank = {v: k for k, v in enumerate(sorted({b for _a, b in tiles}))}
    w2, h2 = PAD + tcols * TCELL + 6, PAD + trows * TCELL + 6
    out2 = [f'<svg viewBox="0 0 {w2} {h2}" width="{w2}" role="img" aria-label="tiles reached">']
    for i in range(tcols):
        out2.append(f'<text x="{PAD + i * TCELL + TCELL / 2}" y="{PAD - 7}" text-anchor="middle" class="ax">{i}</text>')
    for i in range(trows):
        out2.append(f'<text x="{PAD - 5}" y="{PAD + i * TCELL + TCELL / 2 + 3}" text-anchor="end" class="ax">{i}</text>')
    reached_count = {}
    for (ti, tj), tile in np.ndenumerate(base):
        x, y = PAD + tj * TCELL, PAD + ti * TCELL
        own = (ti, tj) in tiles
        out2.append(f'<rect x="{x + 2}" y="{y + 2}" width="{TCELL - 4}" height="{TCELL - 4}" rx="5" '
                    f'class="tcell"' + (f' style="fill:{color[(ti, tj)]};fill-opacity:.22;stroke:{color[(ti, tj)]};stroke-width:2.5"' if own else "") + "/>")
        for pt in tile.simultaneous:
            reached_count[pt] = reached_count.get(pt, 0) + 1
            cx = x + TCELL / 2 + (crank[pt[1]] - 1) * 20
            cy = y + TCELL / 2 + (rank[pt[0]] - 1) * 20
            out2.append(f'<circle cx="{cx}" cy="{cy}" r="7" fill="{color[pt]}"><title>reached by placement tile ({pt[0]},{pt[1]})</title></circle>')
    for r0, r1, c0, c1 in supers:
        out2.append(f'<rect x="{PAD + c0 // size * TCELL}" y="{PAD + r0 // size * TCELL}" '
                    f'width="{(c1 - c0) // size * TCELL}" height="{(r1 - r0) // size * TCELL}" class="super"/>')
    out2.append("</svg>")
    legend2 = "".join(f'<span><svg width="16" height="16"><circle cx="8" cy="8" r="6" fill="{color[t]}"/></svg>'
                      f'({t[0]},{t[1]}): reaches {reached_count.get(t, 0)} tiles</span>' for t in order)
    n_multi = sum(len(t.simultaneous) > 1 for t in base.flat)
    # tiles reached by >= 3 placement tiles, one of them in another supertile
    def sup(t):
        return (t[0] // 3, t[1] // 3)
    special = [(idx, sorted(t.simultaneous)) for idx, t in np.ndenumerate(base)
               if len(t.simultaneous) >= 3 and any(sup(pt) != sup(idx) for pt in t.simultaneous)]
    def n_other(idx, g):
        return len({sup(pt) for pt in g} - {sup(idx)})
    for (ti, tj), g in special:
        cls = "spec2" if n_other((ti, tj), g) >= 2 else "spec"
        out2.insert(-1, f'<rect x="{PAD + tj * TCELL - 1}" y="{PAD + ti * TCELL - 1}" width="{TCELL + 2}" '
                        f'height="{TCELL + 2}" rx="6" class="{cls}"/>')
    spec_txt = ("; ".join(f"tile ({i},{j}): " + ", ".join(f"({a},{b})" + ("*" if sup((a, b)) != sup((i, j)) else "")
                                                          for a, b in g) + (" (two other supertiles)" if n_other((i, j), g) >= 2 else "")
                         for (i, j), g in special)
                or "none")
    tl = ", ".join(f"({a},{b})" for a, b in sorted(tiles))
    doc = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Swept seed {key} map</title>
<style>{CSS}
:root {{ --cand:#f3d27a }} @media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --cand:#6b5512 }} }}
:root[data-theme="dark"] {{ --cand:#6b5512 }}
svg .cand {{ fill:var(--cand) }} svg .cho {{ fill:var(--fg); opacity:.85 }} svg .blk {{ fill:var(--blk); opacity:.6 }}
svg .free {{ fill:var(--panel); stroke:var(--muted); stroke-width:.8 }} .lgs {{ display:grid; gap:6px }} .lg {{ display:flex; flex-wrap:wrap; gap:6px 16px; align-items:center }} .lg b {{ min-width:11em; color:var(--fg) }}
svg .nary1 line {{ stroke:inherit; stroke-width:3; stroke-linecap:round }} svg .spec2 {{ fill:none; stroke:#d22; stroke-width:5 }} svg .spec {{ fill:none; stroke:#d22; stroke-width:3; stroke-dasharray:6 3 }} svg .super {{ fill:none; stroke:#000; stroke-width:4.5 }} svg .tcell {{ fill:var(--panel); stroke:var(--rule); stroke-width:1.2 }}
.card svg {{ max-width:100% }}
</style>
<div class="wrap">
  <nav><a href="trial_blocks.html">trial_blocks</a> {" ".join(f'<a href="original_map_seed{k}.html">seed {k}</a>' for k in SEEDS if k != key)} <a href="entries_pass.html">entries pass</a></nav>
  <h1>Swept seed {key}: the {"edited" if edits else "original"} map</h1>
  <p class="lede">The 21x21 map of swept seed {seed} (completable_swept_map(7, 3, {seed})) as it starts, before any fairy round: state only. Candidate tiles - the placement tiles of the superlattice, phase (1,1), base tiles 3x3 - are highlighted; a free cell in one of them is a candidate (dot).{edit_txt}</p>
  <div class="legend">
    <span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="3" fill="var(--panel)" stroke="var(--muted)"/></svg>free ({counts[S.free]})</span>
    <span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="3" fill="var(--fg)" opacity=".85"/></svg>chosen ({counts[S.chosen]})</span>
    <span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="3" fill="var(--blk)" opacity=".6"/></svg>blocked ({counts[S.blocked]})</span>
    <span><svg width="18" height="18"><rect x="0" y="0" width="18" height="18" fill="{COLORS[0]}" opacity=".28"/></svg>candidate tile, one colour each ({len(tiles)})</span>
    <span><svg width="16" height="16"><circle cx="8" cy="8" r="5" fill="{COLORS[0]}"/></svg>candidate: free cell in a candidate tile, in its tile's colour ({n_cand})</span>
{nary_legend}
  </div>
  <div class="card">{"".join(out)}<p>Candidate tiles (tile row, tile col): {tl}. Thin lines: base tiles 3x3; fat black lines: supertiles (3x3 base tiles, the last row and column of them only one base tile wide).{nary_p}</p></div>
  <h2 style="margin:0;font-size:1.2rem">Which placement tiles reach which tile</h2>
  <p>Phase1 first (single links, <code>Pyramid.single_link_phase1</code>): {len(removed_c)} of the {n_cand} candidates are ineligible and no longer count - {", ".join(f"({a},{b})" for a, b in removed_c) or "none"}. Then the entries pass (<code>Pyramid.entries_pass</code>, single links only) with the remaining candidates. Every base tile (7x7) gets one dot per placement tile at least one of whose candidates has a chain entering the tile or lying in it - the groups of the tile's <code>.simultaneous</code>. The dot has the placement tile's colour and sits at its position in the 3x3 layout of placement tiles (top left = (1,1), bottom right = (5,5)). The placement tiles themselves are framed in their colour; fat black lines: supertiles. {n_multi} of {trows * tcols} tiles are reached by more than one placement tile. Framed red: tiles reached by three or more placement tiles, at least one of them (marked *) in another supertile; solid red frame: the dots come from at least two other supertiles - {spec_txt}.</p>
  <div class="legend">{legend2}</div>
  <div class="card">{"".join(out2)}</div>{"".join(tile_detail(mem, DETAIL[key], st, color, f, DETAIL_MARGIN.get((key, DETAIL[key]), MARGIN)) for f in DETAIL_ALTERNATIVES.get((key, DETAIL[key]), [None])) if key in DETAIL else ""}
</div>
"""
    out_path = os.path.join(OUT_DIR, f"original_map_seed{key}.html")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print("wrote", os.path.normpath(out_path), "special", special)


SEEDS = (2, 11, 12, 23, "23e")

if __name__ == "__main__":
    for seed in SEEDS:
        main(seed)
