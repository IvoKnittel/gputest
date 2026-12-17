"""Generate html_out/blocking/skeleton_{sources,transit,sinks}.html: the cases
of CoreItem.sources / .transit / .sinks at base level (Base.skeleton_terms,
2026-11-30/12-01). Every case is a hand-built single-link map on 9x9 cells
(3x3 base tiles); the terms shown are computed, and checked against the
expected terms written next to the case (the script fails if they differ).

Links are schematic: they join cells up to two apart, never two diagonal
neighbours (those block each other, so neither can force the other).
Run: python make_skeleton_pages.py"""
import html
import os

import numpy as np

from algo.conditions import update_forces
from algo.cores import Base, Pyramid, DeviceMemory, DUMMY
from algo.map_of_squares import SquareItem, StateEnum as S, PlacementStatus
from originalMaps import state_only

OUT = os.path.join(os.path.dirname(__file__), "..", "html_out", "blocking")
SHAPE = (9, 9)
C = (1, 1)            # the tile in focus: rows 3-5, cols 3-5
D = DUMMY


def terms(links, extra=()):
    free = {c for link in links for c in link} | set(extra)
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
    t = mem.pyramid[0][C]
    return free, {"sources": t.sources, "transit": t.transit, "sinks": t.sinks}


# (id, title, links, extra free cells, expected {field: terms} for the
#  focus tile - fields not given must be empty, text, status)
SOURCES = [
    ("S1", "An isolated free cell", [], [(4, 4)], {"sources": {((4, 4), D, D)}},
     "Nothing forces (4,4) and it forces nothing: its chain is itself, a dead end.", "core"),
    ("S2", "The chain dies inside", [((3, 3), (3, 4)), ((3, 4), (4, 4))], [],
     {"sources": {((3, 3), D, D)}},
     "The dead end (4,4) is not named. At base it is recomputed from the cells when needed.", "core"),
    ("S3", "One exit", [((4, 3), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 6))], [],
     {"sources": {((4, 3), (4, 5), (4, 6))}},
     "id_out is the last cell inside, (4,5), and id_exit is the cell it links to, (4,6). The chain continues in E, which is not this tile's business.", "core"),
    ("S4", "The source links straight out", [((4, 5), (4, 6))], [],
     {"sources": {((4, 5), (4, 5), (4, 6))}},
     "id_intern = id_out: the source is its own last cell inside.", "core"),
    ("S5", "One last cell, two exit links", [((4, 4), (4, 5)), ((4, 5), (4, 7)), ((4, 5), (6, 5))], [],
     {"sources": {((4, 4), (4, 5), (4, 7)), ((4, 4), (4, 5), (6, 5))}},
     "One term per exit link: the same id_out with two id_exits.", "core"),
    ("S6", "Fan-out to two exits", [((4, 4), (3, 4)), ((3, 4), (2, 4)), ((4, 4), (5, 4)), ((5, 4), (6, 4))], [],
     {"sources": {((4, 4), (3, 4), (2, 4)), ((4, 4), (5, 4), (6, 4))}},
     "The source fans out inside the tile; each branch leaves through its own exit.", "core"),
    ("S7", "One branch exits, one dies", [((4, 4), (4, 5)), ((4, 5), (4, 6)), ((4, 4), (5, 4))], [],
     {"sources": {((4, 4), (4, 5), (4, 6)), ((4, 4), D, D)}},
     "A source can have an exit term and a DUMMY term at the same time.", "core"),
    ("S8", "Two sources merge (fan-in)", [((3, 4), (4, 4)), ((4, 3), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 6))], [],
     {"sources": {((3, 4), (4, 5), (4, 6)), ((4, 3), (4, 5), (4, 6))}},
     "Both sources reach the same exit, and each gets its own term. (3,4) and (4,3) block each other, but that belongs to the blocking lists, not to these terms.", "core"),
    ("S9", "The chain leaves and comes back",
     [((4, 4), (4, 5)), ((4, 5), (4, 6)), ((4, 6), (5, 6)), ((5, 6), (5, 5)), ((5, 5), (5, 4))], [],
     {"sources": {((4, 4), (4, 5), (4, 6))}, "sinks": {((5, 6), D, D)}},
     "The tile only sees the chain up to its first exit. The part that comes back in enters from (5,6), an id outside the tile, so it is a sink term. That the two are one chain is visible only one level up.", "core"),
    ("S10", "A cell forced from outside is no source", [((4, 2), (4, 3)), ((4, 3), (4, 4))], [],
     {"sinks": {((4, 2), D, D)}},
     "(4,3) is forced by (4,2), which lies in W. The chain belongs to (4,2): here it is a sink term, and W holds the source.", "core"),
    ("S11", "A cycle without exit or dead end", [((3, 4), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 4))], [],
     {},
     "(4,4) and (4,5) force each other. The source (3,4) reaches no exit and no cell that forces nothing, so it gets no term, against \"every source has at least one term\". To decide: should a cycle count as a dead end? Cycles are real: the five test maps have 50 cells on single-link cycles, almost all of them pairs that force each other (e.g. (4,2) and (4,3) on frozen_area). There, every chain into a cycle also reaches an exit or a dead end, so no start is left without a term yet.", "open"),
]

TRANSIT = [
    ("T1", "Straight through", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 6))], [],
     {"transit": {((4, 2), (4, 5), (4, 6))}},
     "id_in is the forcer outside the tile, (4,2) in W. Under the \"last cell inside\" convention it is W's id_out for the same chain.", "core"),
    ("T2", "Through, with a turn", [((4, 2), (4, 3)), ((4, 3), (5, 3)), ((5, 3), (6, 3))], [],
     {"transit": {((4, 2), (5, 3), (6, 3))}},
     "In from W, out to S.", "core"),
    ("T3", "One cell inside", [((3, 2), (3, 3)), ((3, 3), (2, 3))], [],
     {"transit": {((3, 2), (3, 3), (2, 3))}},
     "The chain clips the corner: the cell it enters is also the last cell inside.", "core"),
    ("T4", "A U-turn", [((4, 2), (4, 3)), ((4, 3), (5, 3)), ((5, 3), (5, 2))], [],
     {"transit": {((4, 2), (5, 3), (5, 2))}},
     "In from W and back out to W.", "core"),
    ("T5", "A split to two exits", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (3, 4)), ((3, 4), (2, 4)),
                                    ((4, 4), (5, 4)), ((5, 4), (6, 4))], [],
     {"transit": {((4, 2), (3, 4), (2, 4)), ((4, 2), (5, 4), (6, 4))}},
     "One id_in, two terms.", "core"),
    ("T6", "One id_in forces two cells inside", [((4, 2), (4, 3)), ((4, 3), (3, 3)), ((3, 3), (2, 3)),
                                                ((4, 2), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 6))], [],
     {"transit": {((4, 2), (3, 3), (2, 3)), ((4, 2), (4, 5), (4, 6))}},
     "The split happens at the handover: (4,2) links into the tile twice.", "core"),
    ("T7", "Two id_ins merge", [((3, 2), (3, 3)), ((5, 2), (5, 3)), ((3, 3), (4, 3)), ((5, 3), (4, 3)),
                                ((4, 3), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 6))], [],
     {"transit": {((3, 2), (4, 5), (4, 6)), ((5, 2), (4, 5), (4, 6))}},
     "Fan-in inside the tile: each id_in keeps its own term, with the same exit.", "core"),
    ("T8", "One branch exits, one dies", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 6)),
                                         ((4, 4), (5, 4))], [],
     {"transit": {((4, 2), (4, 5), (4, 6))}, "sinks": {((4, 2), D, D)}},
     "The exit goes to .transit and the dead end to .sinks, both under the same id_in.", "core"),
    ("T9", "Out and back in", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 6)),
                               ((4, 6), (5, 6)), ((5, 6), (5, 5)), ((5, 5), (5, 4)), ((5, 4), (6, 4))], [],
     {"transit": {((4, 2), (4, 5), (4, 6)), ((5, 6), (5, 4), (6, 4))}},
     "Two terms with different id_ins. The tile cannot tell that (5,6) continues (4,2)'s chain. The parent joins them: (4,5) -> (4,6) in E, (5,6) is E's last cell.", "core"),
    ("T10", "The same path from a source and from outside", [((4, 2), (4, 4)), ((4, 3), (4, 4)),
                                                              ((4, 4), (4, 5)), ((4, 5), (4, 6))], [],
     {"transit": {((4, 2), (4, 5), (4, 6))}, "sources": {((4, 3), (4, 5), (4, 6))}},
     "(4,4) is reached both from (4,2) outside and from the source (4,3). The path appears once in each field.", "core"),
    ("T11", "Entering a cycle", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 3))], [],
     {},
     "The chain from (4,2) ends in a cycle: no exit and no cell that forces nothing, so there is no term in .transit or .sinks. Same open question as S11.", "open"),
]

SINKS = [
    ("K1", "Dies at the first cell", [((4, 2), (4, 3))], [],
     {"sinks": {((4, 2), D, D)}},
     "The cell the chain enters forces nothing.", "core"),
    ("K2", "Dies after a walk", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (3, 4))], [],
     {"sinks": {((4, 2), D, D)}},
     "The dead end (3,4) is not named.", "core"),
    ("K3", "Fan-out to two dead ends", [((4, 2), (4, 3)), ((4, 3), (3, 3)), ((4, 3), (5, 3))], [],
     {"sinks": {((4, 2), D, D)}},
     "Two dead ends, one term: higher levels only need to know that the chain dies here.", "core"),
    ("K4", "Two id_ins, one dead end", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((2, 4), (3, 4)), ((3, 4), (4, 4))], [],
     {"sinks": {((4, 2), D, D), ((2, 4), D, D)}},
     "One term per id_in.", "core"),
    ("K5", "One id_in enters twice", [((4, 2), (4, 3)), ((4, 2), (4, 4)), ((4, 4), (3, 4))], [],
     {"sinks": {((4, 2), D, D)}},
     "Two entry cells, both chains die: still one term.", "core"),
    ("K6", "Dies and exits", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 6)),
                              ((4, 4), (5, 4))], [],
     {"sinks": {((4, 2), D, D)}, "transit": {((4, 2), (4, 5), (4, 6))}},
     "As T8, seen from .sinks: a sink term does not mean the whole chain ends here.", "core"),
    ("K7", "A dead end shared with a source", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((5, 4), (4, 4))], [],
     {"sinks": {((4, 2), D, D)}, "sources": {((5, 4), D, D)}},
     "(4,4) ends the chain from outside and the chain of the source (5,4). Each field gets its own DUMMY term.", "core"),
    ("K8", "The chain comes back and dies", [((4, 4), (4, 5)), ((4, 5), (4, 6)), ((4, 6), (5, 6)),
                                             ((5, 6), (5, 5))], [],
     {"sinks": {((5, 6), D, D)}, "sources": {((4, 4), (4, 5), (4, 6))}},
     "As S9: the returning part is a sink term of id_in (5,6).", "core"),
    ("K9", "A chain into a cycle is no sink", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 3))], [],
     {},
     "As T11: the chain never reaches a cell that forces nothing, so there is no sink term.", "open"),
]

PAGES = [
    ("sources", "Skeleton: .sources",
     "<code>.sources</code> of a base tile: <code>(id_intern, id_out, id_exit)</code>. id_intern is a free cell of the tile that no single link forces, from inside or outside. There is one term per exit link its chain reaches, with id_out the last cell inside. There is one <code>(id_intern, DUMMY, DUMMY)</code> if the chain reaches a cell that forces nothing; dead ends are not named. Blocked and chosen cells are never sources.",
     SOURCES),
    ("transit", "Skeleton: .transit",
     "<code>.transit</code> of a base tile: <code>(id_in, id_out, id_exit)</code>. id_in is a cell outside the tile that links into it, which is the neighbour's id_out for the same chain. id_out is the last cell inside before exit link id_exit. There are no DUMMY terms: a chain from outside that dies here is in <code>.sinks</code>.",
     TRANSIT),
    ("sinks", "Skeleton: .sinks",
     "<code>.sinks</code> of a base tile: <code>(id_in, DUMMY, DUMMY)</code>. id_in is a cell outside the tile whose chain reaches a cell of the tile that forces nothing. The dead end itself is not named: at base it is easily recomputed, and higher up it is not needed.",
     SINKS),
]

CELL, PAD = 30, 22


def fmt(t):
    def one(x):
        return "DUMMY" if x == DUMMY else f"({x[0]},{x[1]})"
    return "(" + ", ".join(one(x) for x in t) + ")"


def svg(links, free, res):
    w = PAD + 9 * CELL + 8
    out = [f'<svg viewBox="0 0 {w} {w}" width="{w}" role="img">',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="var(--link)"/></marker></defs>']
    x0 = y0 = PAD
    out.append(f'<rect x="{x0 + 3 * CELL}" y="{y0 + 3 * CELL}" width="{3 * CELL}" height="{3 * CELL}" fill="var(--zone)"/>')
    for i in range(9):
        out.append(f'<text x="{x0 - 6}" y="{y0 + i * CELL + CELL / 2 + 4}" text-anchor="end" class="ax">{i}</text>')
        out.append(f'<text x="{x0 + i * CELL + CELL / 2}" y="{y0 - 7}" text-anchor="middle" class="ax">{i}</text>')
    # markers by definition (not from the terms, so a start without terms shows too)
    focus = lambda x: 3 <= x[0] <= 5 and 3 <= x[1] <= 5
    forced = {b for _a, b in links}
    starts_src = {x for x in free if focus(x) and x not in forced}
    ins = {a for a, b in links if focus(b) and not focus(a)}
    outs = {t[1] for k in ("sources", "transit") for t in res[k] if t[1] != DUMMY}
    forcing = {a for a, _ in links}
    for r in range(9):
        for c in range(9):
            x, y = x0 + c * CELL, y0 + r * CELL
            cls = "free" if (r, c) in free else "blk"
            out.append(f'<rect x="{x + 2}" y="{y + 2}" width="{CELL - 4}" height="{CELL - 4}" rx="3" class="{cls}"/>')
            cx, cy = x + CELL / 2, y + CELL / 2
            if (r, c) in starts_src:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="7" class="src"/>')
            elif (r, c) in ins:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="7" class="in"/>')
            elif (r, c) in free and (r, c) not in forcing and 3 <= r <= 5 and 3 <= c <= 5:
                out.append(f'<rect x="{cx - 5}" y="{cy - 5}" width="10" height="10" class="dead"/>')
            else:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="3" class="dot"/>' if (r, c) in free else "")
            if (r, c) in outs:
                out.append(f'<circle cx="{cx}" cy="{cy}" r="11" class="out"/>')
    for k in range(4):
        p = x0 + 3 * k * CELL
        out.append(f'<line x1="{p}" y1="{y0}" x2="{p}" y2="{y0 + 9 * CELL}" class="tile"/>')
        out.append(f'<line x1="{x0}" y1="{p}" x2="{x0 + 9 * CELL}" y2="{p}" class="tile"/>')
    linkset = set(links)
    for a, b in links:
        ax, ay = x0 + a[1] * CELL + CELL / 2, y0 + a[0] * CELL + CELL / 2
        bx, by = x0 + b[1] * CELL + CELL / 2, y0 + b[0] * CELL + CELL / 2
        dx, dy = bx - ax, by - ay
        n = (dx * dx + dy * dy) ** .5
        ux, uy = dx / n, dy / n
        off = 4 if (b, a) in linkset else 0          # a cycle: draw both directions apart
        ox, oy = -uy * off, ux * off
        x1, y1, x2, y2 = ax + ux * 8 + ox, ay + uy * 8 + oy, bx - ux * 9 + ox, by - uy * 9 + oy
        if n > CELL * 1.5:       # a link over two cells: bend it, so it does not run over the cell between
            mx, my = (x1 + x2) / 2 - uy * 12, (y1 + y2) / 2 + ux * 12
            out.append(f'<path d="M{x1:.1f},{y1:.1f} Q{mx:.1f},{my:.1f} {x2:.1f},{y2:.1f}" fill="none" '
                       f'class="lk" marker-end="url(#a)"/>')
        else:
            out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="lk" marker-end="url(#a)"/>')
    out.append("</svg>")
    return "".join(out)


CSS = """
:root { --bg:#f6f7f9; --panel:#fff; --fg:#1b2230; --muted:#5d6676; --rule:#d5dae2; --zone:#e6ecf5;
  --blk:#c9ced6; --link:#1e6fd9; --src:#1f9d55; --in:#e07b00; --dead:#1b2230; --ok:#1f9d55; --open:#c27a12;
  --sans:"IBM Plex Sans",system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,monospace; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#151a1f; --panel:#1c232a; --fg:#e3e7e2;
  --muted:#a3acb3; --rule:#2e3740; --zone:#25303b; --blk:#3a444e; --link:#5fa8ff; --src:#4cd38a; --in:#ffad4d;
  --dead:#e3e7e2; --ok:#4cd38a; --open:#e9a53c; color-scheme:dark } }
:root[data-theme="dark"] { --bg:#151a1f; --panel:#1c232a; --fg:#e3e7e2; --muted:#a3acb3; --rule:#2e3740;
  --zone:#25303b; --blk:#3a444e; --link:#5fa8ff; --src:#4cd38a; --in:#ffad4d; --dead:#e3e7e2; --ok:#4cd38a;
  --open:#e9a53c; color-scheme:dark }
* { box-sizing:border-box } body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 var(--sans) }
.wrap { max-width:1180px; margin:0 auto; padding:40px 16px 80px; display:grid; gap:22px }
h1 { font-size:1.6rem; margin:0 } p { margin:0; max-width:86ch } .lede { color:var(--muted) }
code { font-family:var(--mono); font-size:.84rem } a { color:var(--link) }
nav { display:flex; gap:16px; flex-wrap:wrap; font-size:.9rem }
.legend { display:flex; flex-wrap:wrap; gap:8px 20px; font-size:.85rem; color:var(--muted); background:var(--panel);
  border:1px solid var(--rule); border-radius:8px; padding:10px 14px; align-items:center }
.legend svg { vertical-align:middle; margin-right:6px }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(min(330px,100%),1fr)); gap:16px }
.card { background:var(--panel); border:1px solid var(--rule); border-radius:8px; padding:14px 16px; display:grid;
  gap:8px; align-content:start; min-width:0 }
.card h3 { font-size:1rem; margin:0; display:flex; gap:8px; align-items:baseline; flex-wrap:wrap }
.card h3 .id { font-family:var(--mono); color:var(--muted); font-weight:500 }
.chip { font-size:.72rem; font-weight:600; padding:1px 8px; border-radius:99px; border:1px solid currentColor }
.chip.open { color:var(--open) }
.card svg { max-width:100%; height:auto; display:block; margin:0 auto }
svg text.ax { font-family:var(--mono); font-size:9px; fill:var(--muted) }
svg .free { fill:var(--panel); stroke:var(--muted); stroke-width:.8 } svg .blk { fill:var(--blk); opacity:.45 }
svg .tile { stroke:var(--fg); stroke-width:1.6; opacity:.7 } svg .lk { stroke:var(--link); stroke-width:2 }
svg .src { fill:var(--src) } svg .in { fill:none; stroke:var(--in); stroke-width:3 }
svg .dead { fill:var(--dead) } svg .dot { fill:var(--muted) } svg .out { fill:none; stroke:var(--fg); stroke-width:1.5; stroke-dasharray:3 2 }
.terms { font-family:var(--mono); font-size:.8rem; background:var(--bg); border-radius:6px; padding:8px 10px;
  display:grid; gap:2px; overflow-wrap:anywhere }
.terms .f { color:var(--muted) } .terms .main { font-weight:600 } .terms .none { color:var(--muted) }
"""

LEGEND = (
    '<span><svg width="18" height="18"><circle cx="9" cy="9" r="7" fill="var(--src)"/></svg>source (id_intern)</span>'
    '<span><svg width="18" height="18"><circle cx="9" cy="9" r="6" fill="none" stroke="var(--in)" stroke-width="3"/></svg>id_in (outside, links in)</span>'
    '<span><svg width="24" height="24"><circle cx="12" cy="12" r="10" fill="none" stroke="var(--fg)" stroke-width="1.5" stroke-dasharray="3 2"/></svg>id_out (last cell inside)</span>'
    '<span><svg width="14" height="14"><rect x="2" y="2" width="10" height="10" fill="var(--dead)"/></svg>dead end in the tile (forces nothing; becomes DUMMY)</span>'
    '<span><svg width="30" height="10"><line x1="2" y1="5" x2="26" y2="5" stroke="var(--link)" stroke-width="2"/></svg>single link (forcer &rarr; forced)</span>'
    '<span><svg width="18" height="18"><rect x="1" y="1" width="16" height="16" fill="var(--zone)"/></svg>the tile in focus (rows 3-5, cols 3-5)</span>'
    '<span><svg width="18" height="18"><rect x="2" y="2" width="14" height="14" fill="var(--blk)" opacity=".45"/></svg>blocked</span>')


def single_link_cycles():
    """Single-link cycles on the five test maps (for the open cases)."""
    import test_block_explicit_pass as T
    found = 0
    for _name, raw, *_ in T.MAPS:
        Pyramid.set_placement_tiles((), 3, 0)
        Pyramid.set_suspended(())
        mem = DeviceMemory(state_only(raw), 3, clip=True)
        Base.init_map(mem)
        succ = Base._single_forcers(mem.map)
        for x in succ:
            seen, stack = set(), list(succ[x])
            while stack:
                y = stack.pop()
                if y == x:
                    found += 1
                    break
                if y not in seen:
                    seen.add(y)
                    stack.extend(succ.get(y, ()))
    return found


def page(key, title, lede, cases):
    nav = " ".join(f'<a href="skeleton_{k}.html">.{k}</a>' if k != key else f"<b>.{k}</b>"
                   for k, *_ in PAGES) + ' <a href="skeleton_matching.html">matching</a>'
    cards = []
    for cid, ctitle, links, extra, expect, text, status in cases:
        free, res = terms(links, extra)
        for f in ("sources", "transit", "sinks"):
            assert res[f] == expect.get(f, set()), (cid, f, res[f])
        rows = []
        for f in [key] + [f for f in ("sources", "transit", "sinks") if f != key]:
            items = sorted(res[f], key=str)
            body = ", ".join(html.escape(fmt(t)) for t in items) if items else '<span class="none">empty</span>'
            rows.append(f'<div class="{"main" if f == key else ""}"><span class="f">.{f}:</span> {body}</div>')
        chip = '<span class="chip open">open</span>' if status == "open" else ""
        cards.append(f'<div class="card"><h3><span class="id">{cid}</span>{html.escape(ctitle)}{chip}</h3>'
                     f'{svg(links, free, res)}<div class="terms">{"".join(rows)}</div>'
                     f'<p>{html.escape(text)}</p></div>')
    doc = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <nav>{nav}</nav>
  <p class="lede">{lede}</p>
  <p class="lede">Each case is a hand-built map of single links (schematic: links span up to two cells and never join two diagonal neighbours). The terms are those of the tile in focus, computed by <code>Base.skeleton_terms</code>; the field this page is about comes first. Generated by <code>SquarePlacement/make_skeleton_pages.py</code>, which checks every case against its expected terms. Cells on single-link cycles on the five test maps: {CYCLES} (see the open cases).</p>
  <div class="legend">{LEGEND}</div>
  <div class="grid">{"".join(cards)}</div>
</div>
"""
    path = os.path.join(OUT, f"skeleton_{key}.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    CYCLES = single_link_cycles()
    for key, title, lede, cases in PAGES:
        page(key, title, lede, cases)
