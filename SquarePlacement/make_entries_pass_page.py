"""Generate html_out/blocking/entries_pass.html: cases explaining the entries
pass (Pyramid.entries_pass, 2026-12-05) - for every base tile, the
candidates whose chain enters it, the ids they enter through, and which of
them may be chosen simultaneously.

Every case is a hand-built single-link map on 9x18 cells: two supertiles L
(cols 0-8) and R (cols 9-17), base tiles 3x3, so the pyramid has three
levels (base 3x6, L/R, top). For every case the pass runs, its entries on
every base tile are checked against the map-global reference
(test_entries_pass.reference), and the focus tile's entries against the
expected ones written next to the case (the script fails if they differ).
Run: python make_entries_pass_page.py"""
import html
import os

import numpy as np

from algo.conditions import update_forces
from algo.cores import Pyramid, DeviceMemory, DUMMY
from algo.map_of_squares import SquareItem, StateEnum as S, PlacementStatus
from make_skeleton_pages import CSS, fmt
from algo.cores import Base
from test_entries_pass import reference, reference_pairs

OUT = os.path.join(os.path.dirname(__file__), "..", "html_out", "blocking", "entries_pass.html")
SHAPE = (9, 18)
CELL, PAD = 21, 20
D = DUMMY
GROUP_COLORS = ["#1f9d55", "#c2410c", "#7a4fd0", "#0e7490"]


def tname(t):
    return f"T{t[0]}{t[1]}"


def compute(links, cands, ptiles, psize):
    free = {c for link in links for c in link} | set(cands)
    m = np.empty(SHAPE, dtype=object)
    for idx in np.ndindex(SHAPE):
        m[idx] = SquareItem()
        m[idx].state = S.free if idx in free else S.blocked
    for a, b in links:
        assert not (abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1), ("diagonal link", a, b)
        m[b].forced_by.add(frozenset({(a, PlacementStatus.unknown)}))
    update_forces(m)
    Pyramid.set_placement_tiles(ptiles if ptiles is not None else set(cands), psize, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3)
    entries = {t: e for t, e in Pyramid.entries_pass(mem).items() if e}
    assert entries == reference(mem), ("reference", entries, reference(mem))
    pairs = {t: tile.blocked_pairs for t, tile in np.ndenumerate(mem.pyramid[0]) if tile.blocked_pairs}
    assert pairs == reference_pairs(mem), ("pairs", pairs)
    assert {c for x in np.ndindex(SHAPE) if m[x].state == S.free and Pyramid.is_candidate(x)
            for c in [x]} == set(cands), "candidates"
    return free, mem, entries


# (id, title, links, candidates, (placement tiles, size) or None, focus tile, expected focus entries, text)
CASES = [
    ("E1", "A chain through a tile and on",
     [((1, 1), (1, 2)), ((1, 2), (1, 3)), ((1, 3), (1, 5)), ((1, 5), (1, 6)), ((1, 6), (1, 7))],
     [(1, 1)], None, (0, 1), {(1, 1): {(1, 2)}},
     "c = (1,1) in T00. Its chain leaves T00 at (1,2)->(1,3), so T01 is entered through (1,2) - the last "
     "cell of the sender, the receiver's id_in. T01's transit term ((1,2), (1,5), (1,6)) hands on to T02, "
     "entered through (1,5). Who tells T01? Not T00: one level up, L walks c's base term "
     "(c, (1,2), (1,3)) into its sibling T01 and records the key (T01, (1,2)), then follows T01's "
     "transit term to the key (T02, (1,5))."),
    ("E2", "Two candidates of different placement tiles meet",
     [((1, 4), (4, 4)), ((4, 7), (4, 5)), ((4, 5), (4, 4))],
     [(1, 4), (4, 7)], None, (1, 1), {(1, 4): {(1, 4)}, (4, 7): {(4, 7)}},
     "a = (1,4) enters T11 from the north, b = (4,7) from the east; both chains end in (4,4). a and b lie in "
     "different placement tiles, so T11's .simultaneous has two groups, and no cells of their chains block "
     "each other (no blocked pair): a and b may be chosen together, and both their entries are then in T11 at "
     "once - the input of the n-ary step at base."),
    ("E3", "Two candidates of the same placement tile",
     [((1, 3), (3, 3)), ((3, 3), (4, 3)), ((1, 5), (3, 5)), ((3, 5), (4, 5))],
     [(1, 3), (1, 5)], ({(0, 1)}, 3), (1, 1), {(1, 3): {(1, 3)}, (1, 5): {(1, 5)}},
     "Here the placement tile is T01 itself (size 3): a = (1,3) and b = (1,5) are its only free cells. Both "
     "enter T11, but they form one group in .simultaneous: one placement per placement tile, so at most one "
     "of them is chosen. Their entries are never in T11 together."),
    ("E4", "Leaving a tile and coming back",
     [((4, 1), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 6)), ((4, 6), (5, 6)), ((5, 6), (5, 4)), ((5, 4), (5, 3))],
     [(4, 1)], None, (1, 1), {(4, 1): {(4, 1), (5, 6)}},
     "c = (4,1) enters T11 through (4,1), leaves it at (4,4)->(4,6) into T12, and comes back through (5,6). "
     "T11 has two transit/sink terms, one per id_in; L's walk reaches the keys (T11, (4,1)), (T12, (4,4)), "
     "(T11, (5,6)), so c has two entries in T11. Both belong to one choice of c."),
    ("E5", "A candidate forced by another candidate",
     [((4, 1), (4, 4)), ((4, 4), (4, 7)), ((4, 7), (4, 8))],
     [(4, 1), (4, 4)], None, (1, 2), {(4, 1): {(4, 4)}, (4, 4): {(4, 4)}},
     "c2 = (4,4) is forced by c1 = (4,1), so it is no source of the skeleton - but in this pass .sources is "
     "limited to candidates, forced or not: T11's .sources holds (c2, (4,4), (4,7)), and T10's holds "
     "(c1, (4,1), (4,4)). Both reach T12 through the same id (4,4): two entries, one cell. In T11, c1 "
     "enters through (4,1) and c2 is T11's own candidate (c2: {c2})."),
    ("E6", "Entering a cycle",
     [((4, 1), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (3, 4)), ((3, 4), (3, 3)), ((3, 3), (4, 3))],
     [(4, 1)], None, (1, 1), {(4, 1): {(4, 1)}},
     "c = (4,1) enters T11 at (4,3), which lies on a cycle (4,3)->(4,4)->(3,4)->(3,3)->(4,3). The chain "
     "neither exits nor dies: T11 has no transit and no sink term for (4,1). The entry is still found: "
     "T11's .ins holds (4,1), every id outside the tile with a link into it, and the walk starts at every "
     "child an entry id links into."),
    ("E7", "Entering a tile and dying",
     [((1, 1), (1, 4)), ((1, 4), (1, 5))],
     [(1, 1)], None, (0, 1), {(1, 1): {(1, 1)}},
     "c = (1,1) links straight into T01, where (1,5) forces nothing: T01's sink term ((1,1), DUMMY, DUMMY). The "
     "walk records the key (T01, (1,1)) and stops - a sink only ends the walk, the entry is there."),
    ("E8", "Across the supertile border (two levels)",
     [((4, 4), (4, 6)), ((4, 6), (4, 8)), ((4, 8), (4, 10)), ((4, 10), (4, 12)), ((4, 12), (4, 13))],
     [(4, 4)], None, (1, 3), {(4, 4): {(4, 8)}},
     "c = (4,4) in L. Up: T11's term (c, (4,4), (4,6)) and T12's transit ((4,4), (4,8), (4,10)) combine in L "
     "into L.sources (c, (4,8), (4,10)) - it leaves L, so it goes up to the top. Down: the top walks it "
     "into R and gives R.entries {c: {(4,8)}}; R starts at its child T13, which (4,8) links into, and "
     "follows T13's transit to T14, entered through (4,10)."),
    ("E9", "Out of the supertile and back",
     [((4, 7), (4, 9)), ((4, 9), (2, 9)), ((2, 9), (2, 7)), ((2, 7), (2, 6))],
     [(4, 7)], None, (0, 2), {(4, 7): {(2, 9)}},
     "c = (4,7) in T12 leaves L into R and comes back into L's T02 through (2,9). For L alone, (2,9) is a "
     "different start (a sink term of L): L cannot know it is c's chain. The top joins them - L.sources "
     "(c, (4,7), (4,9)) into R, R's transit ((4,7), (2,9), (2,7)) back into L - and hands L the entry "
     "{c: {(2,9)}}, which L passes on to T02."),
    ("E10", "A blocked pair found far away",
     [((1, 1), (1, 4)), ((1, 4), (3, 4)), ((3, 4), (5, 4)), ((5, 4), (7, 4)), ((7, 4), (7, 2)),
      ((1, 7), (3, 7)), ((3, 7), (3, 5)), ((3, 5), (5, 5)), ((5, 5), (5, 1)), ((5, 1), (6, 1))],
     [(1, 1), (1, 7)], None, (1, 1), {(1, 1): {(1, 4)}, (1, 7): {(3, 7)}},
     "a = (1,1) and b = (1,7) both enter T11, and nothing of their chains blocks each other there. Further "
     "on, a reaches (7,2) and b (6,1): diagonal neighbours (red) in T20. T20 finds the pair from the reach "
     "of its own entries. Both chains also lie outside T20, so the pair goes up to L; down, L hands it to "
     "every child that both a and b enter or lie in - T11 among them. T11 keeps the two groups but lists "
     "(a, b) in .blocked_pairs: they are never chosen together."),
]


def svg(links, free, cands, groups, focus, focus_entries, blocks=()):
    w, h = PAD + SHAPE[1] * CELL + 6, PAD + SHAPE[0] * CELL + 6
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img">',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="var(--link)"/></marker></defs>']
    x0 = y0 = PAD
    fr, fc_ = focus
    out.append(f'<rect x="{x0 + 3 * fc_ * CELL}" y="{y0 + 3 * fr * CELL}" width="{3 * CELL}" height="{3 * CELL}" '
               f'fill="var(--zone)"/>')
    for i in range(SHAPE[1]):
        out.append(f'<text x="{x0 + i * CELL + CELL / 2}" y="{y0 - 6}" text-anchor="middle" class="ax">{i}</text>')
    for i in range(SHAPE[0]):
        out.append(f'<text x="{x0 - 5}" y="{y0 + i * CELL + CELL / 2 + 3}" text-anchor="end" class="ax">{i}</text>')
    ring = {}
    for c, ids in focus_entries.items():
        for x in ids:
            ring.setdefault(x, []).append(groups[c])
    for r in range(SHAPE[0]):
        for c in range(SHAPE[1]):
            x, y = x0 + c * CELL, y0 + r * CELL
            out.append(f'<rect x="{x + 2}" y="{y + 2}" width="{CELL - 4}" height="{CELL - 4}" rx="3" '
                       f'class="{"free" if (r, c) in free else "blk"}"/>')
            cx, cy = x + CELL / 2, y + CELL / 2
            if (r, c) in cands:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="6" fill="{GROUP_COLORS[groups[(r, c)]]}"/>')
            elif (r, c) in free:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="2.5" class="dot"/>')
            for k, g in enumerate(ring.get((r, c), ())):
                out.append(f'<circle cx="{cx}" cy="{cy}" r="{10 + 3 * k}" fill="none" stroke="{GROUP_COLORS[g]}" '
                           f'stroke-width="2.2" stroke-dasharray="3 2"/>')
    for k in range(SHAPE[1] // 3 + 1):
        p = x0 + 3 * k * CELL
        out.append(f'<line x1="{p}" y1="{y0}" x2="{p}" y2="{y0 + SHAPE[0] * CELL}" class="tile"/>')
    for k in range(SHAPE[0] // 3 + 1):
        p = y0 + 3 * k * CELL
        out.append(f'<line x1="{x0}" y1="{p}" x2="{x0 + SHAPE[1] * CELL}" y2="{p}" class="tile"/>')
    for k in (0, 1):
        out.append(f'<rect x="{x0 + 9 * k * CELL}" y="{y0}" width="{9 * CELL}" height="{9 * CELL}" class="super"/>')
    for a, b in links:
        ax, ay = x0 + a[1] * CELL + CELL / 2, y0 + a[0] * CELL + CELL / 2
        bx, by = x0 + b[1] * CELL + CELL / 2, y0 + b[0] * CELL + CELL / 2
        dx, dy = bx - ax, by - ay
        n = (dx * dx + dy * dy) ** .5
        ux, uy = dx / n, dy / n
        x1, y1, x2, y2 = ax + ux * 7, ay + uy * 7, bx - ux * 8, by - uy * 8
        if n > CELL * 1.5:
            mx, my = (x1 + x2) / 2 - uy * 9, (y1 + y2) / 2 + ux * 9
            out.append(f'<path d="M{x1:.1f},{y1:.1f} Q{mx:.1f},{my:.1f} {x2:.1f},{y2:.1f}" fill="none" class="lk" marker-end="url(#a)"/>')
        else:
            out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="lk" marker-end="url(#a)"/>')
    for a, b in blocks:
        ax, ay = x0 + a[1] * CELL + CELL / 2, y0 + a[0] * CELL + CELL / 2
        bx, by = x0 + b[1] * CELL + CELL / 2, y0 + b[0] * CELL + CELL / 2
        out.append(f'<line x1="{ax}" y1="{ay}" x2="{bx}" y2="{by}" stroke="#d22" stroke-width="4" opacity=".75"/>')
    out.append("</svg>")
    return "".join(out)


def blocking_cells(mem):
    """The diagonal neighbours a, b with a reached by one candidate and b by
    another one of a different placement tile - drawn in red."""
    m = mem.map
    succ = Base._single_forcers(m)
    reach = {}
    for c in np.ndindex(m.shape):
        if m[c].state == S.free and Pyramid.is_candidate(c):
            seen, stack = {c}, [c]
            while stack:
                for y in succ.get(stack.pop(), ()):
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            reach[c] = seen
    out = set()
    for c1 in reach:
        for c2 in reach:
            if c1 < c2 and Pyramid.placement_tile_of(c1) != Pyramid.placement_tile_of(c2):
                for a in reach[c1]:
                    for b in reach[c2]:
                        if abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1:
                            out.add((a, b))
    return sorted(out)


def fx(x):
    return "DUMMY" if x == D else f"({x[0]},{x[1]})"


def ent(e):
    return ", ".join(f"{fx(c)}: {{{', '.join(fx(i) for i in sorted(ids))}}}" for c, ids in sorted(e.items()))


def terms_block(mem, focus, cands):
    base, lvl1 = mem.pyramid[0], mem.pyramid[1]
    rows = ['<div class="hd">up - base .sources (candidates only)</div>']
    for t, tile in np.ndenumerate(base):
        if tile.sources:
            rows.append(f'<div><span class="kid">{tname(t)}</span> ' + ", ".join(fmt(x) for x in sorted(tile.sources, key=str)) + "</div>")
    ft = base[focus]
    parts = [f'<span class="f">.{f}</span> ' + ", ".join(fmt(x) for x in sorted(getattr(ft, f), key=str))
             for f in ("transit", "sinks") if getattr(ft, f)]
    parts.append('<span class="f">.ins</span> ' + (", ".join(fx(x) for x in sorted(ft.ins)) or "-"))
    rows.append(f'<div><span class="kid">{tname(focus)}</span> ' + "; ".join(parts) + "</div>")
    rows.append('<div class="hd">up - L, R .sources</div>')
    for (_i, j), core in np.ndenumerate(lvl1):
        body = ", ".join(fmt(x) for x in sorted(core.sources, key=str)) or '<span class="none">empty</span>'
        rows.append(f'<div><span class="kid">{"LR"[j]}</span> {body}</div>')
    rows.append('<div class="hd">down - top to L, R: .entries</div>')
    for (_i, j), core in np.ndenumerate(lvl1):
        rows.append(f'<div><span class="kid">{"LR"[j]}</span> {ent(core.entries) or "<span class=none>empty</span>"}</div>')
    rows.append('<div class="hd">down - L, R to base: .entries</div>')
    for t, tile in np.ndenumerate(base):
        if tile.entries:
            cls = ' class="main"' if t == focus else ""
            rows.append(f'<div{cls}><span class="kid">{tname(t)}</span> {ent(tile.entries)}</div>')
    groups = "; ".join("{" + ", ".join(f"{fx(c)}: {{{', '.join(fx(i) for i in sorted(ids))}}}" for c, ids in sorted(g.items())) + "}"
                       for _pt, g in sorted(ft.simultaneous.items()))
    rows.append(f'<div class="hd">{tname(focus)}.simultaneous - one group per placement tile</div>')
    rows.append(f'<div class="main">{groups or "-"}</div>')
    found = [(t, tile.pairs) for t, tile in np.ndenumerate(base) if tile.pairs]
    rows.append('<div class="hd">blocked pairs: found at base (.pairs)</div>')
    rows.append("<div>" + ("; ".join(f'<span class="kid">{tname(t)}</span> ' + ", ".join(f"({fx(a)}, {fx(b)})" for a, b in sorted(ps))
                                   for t, ps in found) or '<span class="none">none</span>') + "</div>")
    rows.append(f'<div class="hd">{tname(focus)}.blocked_pairs - removed from the simultaneous choices</div>')
    rows.append('<div class="main">' + (", ".join(f"({fx(a)}, {fx(b)})" for a, b in sorted(ft.blocked_pairs)) or "-") + "</div>")
    return '<div class="terms">' + "".join(rows) + "</div>"


EXTRA_CSS = """
svg .super { fill:none; stroke:var(--fg); stroke-width:3 }
.terms .hd { color:var(--muted); font-family:var(--sans); font-size:.75rem; text-transform:uppercase; letter-spacing:.04em; margin-top:4px }
.terms .kid { display:inline-block; min-width:2.6em; font-weight:600 }
.rules { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(250px,100%),1fr)); gap:10px }
.rule { background:var(--panel); border:1px solid var(--rule); border-radius:8px; padding:10px 12px; font-size:.88rem }
.rule b { display:block; margin-bottom:2px }
.grid { grid-template-columns:repeat(auto-fill,minmax(min(420px,100%),1fr)) }
"""

LEGEND = (
    f'<span><svg width="18" height="18"><circle cx="9" cy="9" r="6" fill="{GROUP_COLORS[0]}"/></svg>'
    f'<svg width="18" height="18"><circle cx="9" cy="9" r="6" fill="{GROUP_COLORS[1]}"/></svg>candidate, colour = placement tile (group)</span>'
    f'<span><svg width="24" height="24"><circle cx="12" cy="12" r="10" fill="none" stroke="{GROUP_COLORS[0]}" stroke-width="2.2" stroke-dasharray="3 2"/></svg>entry id of the focus tile, in its candidate\'s colour</span>'
    '<span><svg width="18" height="18"><rect x="1" y="1" width="16" height="16" fill="var(--zone)"/></svg>focus tile</span>'
    '<span><svg width="30" height="10"><line x1="2" y1="5" x2="26" y2="5" stroke="var(--link)" stroke-width="2"/></svg>single link</span>'
    '<span><svg width="30" height="10"><line x1="2" y1="5" x2="26" y2="5" stroke="#d22" stroke-width="4" opacity=".75"/></svg>two cells of different candidates\' chains that block each other</span>'
    '<span><svg width="30" height="14"><rect x="1" y="1" width="28" height="12" fill="none" stroke="var(--fg)" stroke-width="3"/></svg>supertiles L (cols 0-8), R (cols 9-17); thin: base tiles T<i>ij</i></span>')

RULES = [
    ("Entry", "An entry of tile T is (c, x): a candidate c whose chain of single links reaches x, a cell "
              "outside T with a link into T. x is the sender's last cell inside, the receiver's id_in. A "
              "tile's own free candidates are entries too, as c: {c}."),
    ("Up", "Base .sources holds only candidates, forced or not: (c, id_out, id_exit) per exit link c's "
           "chain reaches in the tile, (c, DUMMY, DUMMY) for a dead end. .transit and .sinks are the "
           "skeleton's; .ins: every id outside with a link in. Above, skeleton_combine carries a "
           "candidate's term up until the level where its chain leaves the realm."),
    ("Down", "Each core walks, per candidate, keys (child, id_in): from every child one of its own entry ids "
             "links into, and from every child candidate term handed over to a sibling. From a key it "
             "follows that child's .transit terms; a sink or an exit out of the core ends the walk. Every key "
             "reached is an entry of the child."),
    ("Simultaneous", "At base the entries are grouped by placement tile. One cell per placement tile is "
                     "chosen, so any choice of at most one candidate per group may be chosen together: those "
                     "entries can be in the tile at once."),
    ("Blocked pairs", "Two candidates of different groups whose chains reach two diagonal neighbours block "
                      "each other: never chosen together. Base: each tile's reach of its entries gives the "
                      "pairs at its cells (.pairs). Up: a pair goes on while both chains also reach outside the "
                      "realm. Down: a child gets the pairs whose both candidates enter it or lie in it. At base "
                      "the pairs of two entries are .blocked_pairs, removed from .simultaneous: a choice holds "
                      "at most one candidate per group and no blocked pair."),
]


def main():
    cards = []
    for cid, title, links, cands, place, focus, expect, text in CASES:
        ptiles, psize = place if place else (None, 1)
        free, mem, entries = compute(links, cands, ptiles, psize)
        got = entries.get(focus, {})
        assert got == expect, (cid, got)
        pts = sorted({Pyramid.placement_tile_of(c) for c in cands})
        groups = {c: pts.index(Pyramid.placement_tile_of(c)) for c in cands}
        cards.append(f'<div class="card"><h3><span class="id">{cid}</span>{html.escape(title)}</h3>'
                     f'{svg(links, free, set(cands), groups, focus, got, blocking_cells(mem))}'
                     f'{terms_block(mem, focus, cands)}<p>{html.escape(text)}</p></div>')
    rules = "".join(f'<div class="rule"><b>{html.escape(t)}</b>{html.escape(d)}</div>' for t, d in RULES)
    doc = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The entries pass</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{CSS}{EXTRA_CSS}</style>
<div class="wrap">
  <h1>The entries pass: which candidates enter a tile, and together</h1>
  <nav><a href="skeleton_sources.html">.sources</a> <a href="skeleton_transit.html">.transit</a> <a href="skeleton_sinks.html">.sinks</a> <a href="skeleton_matching.html">matching</a> <b>entries pass</b></nav>
  <p class="lede"><code>Pyramid.entries_pass</code> gives every base tile the candidates whose chain enters it, the ids they enter through, and which of them may be chosen simultaneously - groups by placement tile, minus the blocked pairs (Phase2: origin a candidate, terminal any cell). It runs on the skeleton with <code>.sources</code> limited to candidates: up with <code>skeleton_combine</code>, down with a walk over the children's <code>.transit</code>. Every case is a hand-built map of single links on 9x18 cells - two supertiles, three levels. Generated by <code>SquarePlacement/make_entries_pass_page.py</code>, which checks every base tile's entries and blocked pairs against the map-global reference and the focus tile's against the expected ones.</p>
  <div class="rules">{rules}</div>
  <div class="legend">{LEGEND}</div>
  <div class="grid">{"".join(cards)}</div>
</div>
"""
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
