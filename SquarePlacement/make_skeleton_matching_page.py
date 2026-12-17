"""Generate html_out/blocking/skeleton_matching.html: how the children's
.sources, .transit and .sinks are matched into a supertile's own terms and
.internal (Upstream.skeleton_combine, 2026-12-01).

Every case is a hand-built single-link map on 9x18 cells: two supertiles side
by side, C (cols 0-8) - the supertile in focus, children 3x3 base tiles - and
its neighbour C2 (cols 9-17), so that chains can enter C from outside and
leave it. The children's terms and C's terms are computed, and C's terms are
checked against the expected ones written next to each case (the script
fails if they differ). Run: python make_skeleton_matching_page.py"""
import html
import os

import numpy as np

from algo.conditions import update_forces
from algo.cores import Base, Upstream, Pyramid, DeviceMemory, DUMMY
from algo.map_of_squares import SquareItem, StateEnum as S, PlacementStatus
from make_skeleton_pages import CSS, fmt

OUT = os.path.join(os.path.dirname(__file__), "..", "html_out", "blocking", "skeleton_matching.html")
SHAPE = (9, 18)
VIEW_COLS = 12          # draw cols 0-11: C and a strip of C2
D = DUMMY
NAMES = {(0, 0): "NW", (0, 1): "N", (0, 2): "NE", (1, 0): "W", (1, 1): "Ctr", (1, 2): "E",
         (2, 0): "SW", (2, 1): "S", (2, 2): "SE"}
FIELDS = ("sources", "transit", "sinks", "internal")


def in_c(x):
    return 0 <= x[0] < 9 and 0 <= x[1] < 9


def child(x):
    return (x[0] // 3, x[1] // 3)


def compute(links):
    free = {c for link in links for c in link}
    m = np.empty(SHAPE, dtype=object)
    for idx in np.ndindex(SHAPE):
        m[idx] = SquareItem()
        m[idx].state = S.free if idx in free else S.blocked
    for a, b in links:
        assert not (abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1), (a, b)
        m[b].forced_by.add(frozenset({(a, PlacementStatus.unknown)}))
    update_forces(m)
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3)
    Base.build_level0(mem)
    Base.skeleton_level(mem)
    Upstream.build_level(mem, 1)
    Upstream.skeleton_level(mem, 1)
    c = mem.pyramid[1][0, 0]
    kids = {idx: c.elements[idx] for idx in np.ndindex(c.elements.shape)}
    return free, kids, {f: getattr(c, f) for f in FIELDS}


# (id, title, links, expected C terms {field: terms}, text, status)
CASES = [
    ("M1", "Source, transit, sink: one chain through three children",
     [((1, 1), (1, 2)), ((1, 2), (1, 3)), ((1, 3), (1, 4)), ((1, 4), (1, 5)), ((1, 5), (1, 6)), ((1, 6), (1, 7))],
     {"sources": {((1, 1), D, D)}, "internal": {((1, 2), (1, 3)), ((1, 5), (1, 6))}},
     "NW's source term ends at exit (1,2)->(1,3), which lies in sibling N. N's transit term with id_in (1,2) "
     "takes over and hands on at (1,5)->(1,6) to NE, whose sink term with id_in (1,5) ends the chain. C keeps "
     "one term, the source with DUMMY. The two handovers go to .internal.", "core"),
    ("M2", "A source leaves C",
     [((4, 6), (4, 7)), ((4, 7), (4, 8)), ((4, 8), (4, 9)), ((4, 9), (4, 10))],
     {"sources": {((4, 6), (4, 8), (4, 9))}},
     "E's source term exits to (4,9), outside C: the term goes up unchanged. Nothing is handed over inside C.",
     "core"),
    ("M3", "Transit through four children",
     [((7, 9), (7, 7)), ((7, 7), (7, 5)), ((7, 5), (5, 5)), ((5, 5), (5, 7)), ((5, 7), (5, 9))],
     {"transit": {((7, 9), (5, 7), (5, 9))}, "internal": {((7, 7), (7, 5)), ((7, 5), (5, 5)), ((5, 5), (5, 7))}},
     "(7,9) lies outside C, so SE's transit term starting there is a start for C. Each id_out is the next "
     "child's id_in: SE (7,9)->(7,7) | S (7,7)->(7,5) | Ctr (7,5)->(5,5) | E (5,5)->(5,7), which exits C. "
     "The transit terms of S, Ctr and E have their id_in inside C: they are only continuations, never starts.",
     "core"),
    ("M4", "Entering C and dying",
     [((4, 9), (4, 7)), ((4, 7), (4, 5)), ((4, 5), (4, 4))],
     {"sinks": {((4, 9), D, D)}, "internal": {((4, 7), (4, 5))}},
     "E's transit term from (4,9) hands over to Ctr, whose sink term ends the chain: C gets a sink term for "
     "the id outside it.", "core"),
    ("M5", "A source fans out over two children",
     [((4, 4), (4, 6)), ((4, 6), (4, 8)), ((4, 8), (4, 10)), ((4, 4), (4, 2))],
     {"sources": {((4, 4), (4, 8), (4, 10)), ((4, 4), D, D)}, "internal": {((4, 4), (4, 6)), ((4, 4), (4, 2))}},
     "Ctr's source (4,4) has two exit terms, one per link. One branch dies in W, the other leaves C through E. "
     "C gets both: an exit term and a DUMMY term for the same source.", "core"),
    ("M6", "Through three children, dead end in the third",
     [((4, 4), (4, 6)), ((4, 6), (2, 6)), ((2, 6), (2, 4)), ((2, 4), (2, 3))],
     {"sources": {((4, 4), D, D)}, "internal": {((4, 4), (4, 6)), ((4, 6), (2, 6)), ((2, 6), (2, 4))}},
     "Ctr -> E -> NE -> N, all inside C: the chain is followed through every handover and only its end "
     "survives.", "core"),
    ("M7", "Leaving C and coming back",
     [((4, 7), (4, 9)), ((4, 9), (2, 9)), ((2, 9), (2, 7)), ((2, 7), (2, 5))],
     {"sources": {((4, 7), (4, 7), (4, 9))}, "sinks": {((2, 9), D, D)}, "internal": {((2, 7), (2, 5))}},
     "The source leaves C at (4,7)->(4,9). The chain comes back from (2,9), an id outside C, so for C it is "
     "a different start: a sink term. C cannot tell these are one chain; the level above C joins them, "
     "since (2,9) is C2's last cell of that chain.", "core"),
    ("M8", "Two sources merge in a third child",
     [((1, 1), (1, 3)), ((1, 3), (1, 4)), ((4, 4), (2, 4)), ((2, 4), (1, 4)), ((1, 4), (1, 6)), ((1, 6), (1, 8)),
      ((1, 8), (1, 10))],
     {"sources": {((1, 1), (1, 8), (1, 10)), ((4, 4), (1, 8), (1, 10))},
      "internal": {((1, 1), (1, 3)), ((4, 4), (2, 4)), ((1, 4), (1, 6))}},
     "NW's source enters N at (1,3), Ctr's source enters N at (2,4). In N the two chains merge at (1,4). N "
     "has one transit term for each id_in ((1,1) and (4,4)), so each source keeps its own term up to the "
     "common exit.", "core"),
    ("M9", "A cycle across two children",
     [((2, 4), (4, 4)), ((4, 4), (4, 6)), ((4, 6), (4, 4))],
     {"internal": {((2, 4), (4, 4)), ((4, 4), (4, 6)), ((4, 6), (4, 4))}},
     "(4,4) and (4,6) force each other across the border of Ctr and E. The source (2,4) is walked from Ctr to E "
     "and back; the walk stops when it meets a handover it has seen, with no exit and no dead end: no term. "
     "The same open question as S11 / T11 / K9 on the base-level pages.", "open"),
]


CELL, PAD = 24, 20


def svg(links, free, res):
    w, h = PAD + VIEW_COLS * CELL + 6, PAD + 9 * CELL + 6
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img">',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="var(--link)"/></marker>'
           '<marker id="ai" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="var(--int)"/></marker></defs>']
    x0 = y0 = PAD
    out.append(f'<rect x="{x0}" y="{y0}" width="{9 * CELL}" height="{9 * CELL}" fill="var(--zone)"/>')
    for i in range(VIEW_COLS):
        out.append(f'<text x="{x0 + i * CELL + CELL / 2}" y="{y0 - 6}" text-anchor="middle" class="ax">{i}</text>')
    for i in range(9):
        out.append(f'<text x="{x0 - 5}" y="{y0 + i * CELL + CELL / 2 + 3}" text-anchor="end" class="ax">{i}</text>')
    starts_src = {t[0] for t in res["sources"]} | {a for a, b in links if in_c(a) and a not in {y for _x, y in links}}
    ins = {a for a, b in links if in_c(b) and not in_c(a)}
    outs = {t[1] for f in ("sources", "transit") for t in res[f] if t[1] != D}
    forcing = {a for a, _ in links}
    for r in range(9):
        for c in range(VIEW_COLS):
            x, y = x0 + c * CELL, y0 + r * CELL
            out.append(f'<rect x="{x + 2}" y="{y + 2}" width="{CELL - 4}" height="{CELL - 4}" rx="3" '
                       f'class="{"free" if (r, c) in free else "blk"}"/>')
            cx, cy = x + CELL / 2, y + CELL / 2
            if (r, c) in starts_src:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="6" class="src"/>')
            elif (r, c) in ins:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="6" class="in"/>')
            elif (r, c) in free and (r, c) not in forcing and in_c((r, c)):
                out.append(f'<rect x="{cx - 4.5}" y="{cy - 4.5}" width="9" height="9" class="dead"/>')
            elif (r, c) in free:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="2.5" class="dot"/>')
            if (r, c) in outs:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="10" class="out"/>')
    for k in range(VIEW_COLS // 3 + 1):
        p = x0 + 3 * k * CELL
        out.append(f'<line x1="{p}" y1="{y0}" x2="{p}" y2="{y0 + 9 * CELL}" class="tile"/>')
    for k in range(4):
        p = y0 + 3 * k * CELL
        out.append(f'<line x1="{x0}" y1="{p}" x2="{x0 + VIEW_COLS * CELL}" y2="{p}" class="tile"/>')
    out.append(f'<rect x="{x0}" y="{y0}" width="{9 * CELL}" height="{9 * CELL}" class="super"/>')
    linkset = set(links)
    for a, b in links:
        handover = in_c(a) and in_c(b) and child(a) != child(b)
        ax, ay = x0 + a[1] * CELL + CELL / 2, y0 + a[0] * CELL + CELL / 2
        bx, by = x0 + b[1] * CELL + CELL / 2, y0 + b[0] * CELL + CELL / 2
        dx, dy = bx - ax, by - ay
        n = (dx * dx + dy * dy) ** .5
        ux, uy = dx / n, dy / n
        off = 4 if (b, a) in linkset else 0
        ox, oy = -uy * off, ux * off
        x1, y1, x2, y2 = ax + ux * 7 + ox, ay + uy * 7 + oy, bx - ux * 8 + ox, by - uy * 8 + oy
        cls, mk = ("lki", "ai") if handover else ("lk", "a")
        if n > CELL * 1.5:
            mx, my = (x1 + x2) / 2 - uy * 10, (y1 + y2) / 2 + ux * 10
            out.append(f'<path d="M{x1:.1f},{y1:.1f} Q{mx:.1f},{my:.1f} {x2:.1f},{y2:.1f}" fill="none" class="{cls}" marker-end="url(#{mk})"/>')
        else:
            out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}" marker-end="url(#{mk})"/>')
    out.append("</svg>")
    return "".join(out)


def terms_block(kids, res):
    rows = ['<div class="hd">children (base tiles)</div>']
    for idx in sorted(kids):
        k = kids[idx]
        parts = []
        for f in ("sources", "transit", "sinks"):
            ts = sorted(getattr(k, f), key=str)
            if ts:
                parts.append(f'<span class="f">.{f}</span> ' + ", ".join(html.escape(fmt(t)) for t in ts))
        if parts:
            rows.append(f'<div><span class="kid">{NAMES[idx]}</span> ' + "; ".join(parts) + "</div>")
    rows.append('<div class="hd">C (combined)</div>')
    for f in FIELDS:
        ts = sorted(res[f], key=str)
        body = ", ".join(html.escape(fmt(t)) for t in ts) if ts else '<span class="none">empty</span>'
        rows.append(f'<div class="main"><span class="f">.{f}:</span> {body}</div>')
    return '<div class="terms">' + "".join(rows) + "</div>"


EXTRA_CSS = """
:root { --int:#8a3fc4 } @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --int:#c39af0 } }
:root[data-theme="dark"] { --int:#c39af0 }
svg .lki { stroke:var(--int); stroke-width:2.2 } svg .super { fill:none; stroke:var(--fg); stroke-width:3 }
.terms .hd { color:var(--muted); font-family:var(--sans); font-size:.75rem; text-transform:uppercase; letter-spacing:.04em; margin-top:4px }
.terms .kid { display:inline-block; min-width:2.6em; font-weight:600 }
.rules { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr)); gap:10px }
.rule { background:var(--panel); border:1px solid var(--rule); border-radius:8px; padding:10px 12px; font-size:.88rem }
.rule b { display:block; margin-bottom:2px }
.card.wide { grid-column: 1 / -1 }
"""

LEGEND = (
    '<span><svg width="18" height="18"><circle cx="9" cy="9" r="6" fill="var(--src)"/></svg>source of C (nothing forces it)</span>'
    '<span><svg width="18" height="18"><circle cx="9" cy="9" r="5" fill="none" stroke="var(--in)" stroke-width="3"/></svg>id outside C linking in</span>'
    '<span><svg width="22" height="22"><circle cx="11" cy="11" r="9" fill="none" stroke="var(--fg)" stroke-width="1.5" stroke-dasharray="3 2"/></svg>id_out of a term of C</span>'
    '<span><svg width="14" height="14"><rect x="2" y="2" width="9" height="9" fill="var(--dead)"/></svg>dead end in C</span>'
    '<span><svg width="30" height="10"><line x1="2" y1="5" x2="26" y2="5" stroke="var(--link)" stroke-width="2"/></svg>single link</span>'
    '<span><svg width="30" height="10"><line x1="2" y1="5" x2="26" y2="5" stroke="var(--int)" stroke-width="2.2"/></svg>handover between two children of C (.internal)</span>'
    '<span><svg width="18" height="18"><rect x="1" y="1" width="16" height="16" fill="var(--zone)" stroke="var(--fg)" stroke-width="2"/></svg>C, cols 0-8; thin lines: its 3x3 children</span>')

RULES = [
    ("Handover", "A child term (x, id_out, id_exit) whose id_exit lies in a sibling continues with that sibling's "
                 ".transit and .sinks terms whose id_in is id_out (\"last cell inside\": the sender's id_out is the "
                 "receiver's id_in). The pair (id_out, id_exit) goes to C.internal."),
    ("Starts", "Every child source is a source of C (nothing forces it, inside or outside). A child's .transit or "
               ".sinks term whose id_in lies outside C starts a chain of C; one whose id_in lies inside C is only "
               "a continuation and never starts anything."),
    ("Ends", "An exit out of C ends the walk with a term (start, id_out, id_exit): .sources for a source start, "
             ".transit for an outside start. Reaching a sink term ends it with (start, DUMMY, DUMMY): .sources or "
             ".sinks. A walk can end in several terms (fan-out) or in none (a cycle)."),
    ("Forgotten", "Everything between start and end - which children the chain passed, where it split or merged, "
                  "which cell was the dead end - is not kept in C's terms. Only .internal records the handovers, "
                  "one pair each, not which chain used them."),
]


def main():
    cards = []
    for cid, title, links, expect, text, status in CASES:
        free, kids, res = compute(links)
        for f in FIELDS:
            assert res[f] == expect.get(f, set()), (cid, f, res[f])
        chip = '<span class="chip open">open</span>' if status == "open" else ""
        cards.append(f'<div class="card"><h3><span class="id">{cid}</span>{html.escape(title)}{chip}</h3>'
                     f'{svg(links, free, res)}{terms_block(kids, res)}<p>{html.escape(text)}</p></div>')
    rules = "".join(f'<div class="rule"><b>{html.escape(t)}</b>{html.escape(d)}</div>' for t, d in RULES)
    doc = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Skeleton: matching</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{CSS}{EXTRA_CSS}</style>
<div class="wrap">
  <h1>Skeleton: matching one level up</h1>
  <nav><a href="skeleton_sources.html">.sources</a> <a href="skeleton_transit.html">.transit</a> <a href="skeleton_sinks.html">.sinks</a> <b>matching</b></nav>
  <p class="lede">How a supertile C combines the <code>.sources</code>, <code>.transit</code> and <code>.sinks</code> of its 3x3 children into its own, relative to its realm, plus <code>.internal</code> (<code>Upstream.skeleton_combine</code>). Every case is a hand-built map of single links on 9x18 cells. C is the left supertile (cols 0-8); cols 9-11 of its neighbour are drawn to show chains entering and leaving C. The terms are computed: first the children's, then C's. Generated by <code>SquarePlacement/make_skeleton_matching_page.py</code>, which checks C's terms against the expected ones for every case.</p>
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
