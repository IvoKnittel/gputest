"""Generate html_out/blocking/blocked_explicit_results.html: the result of
pass 1a (Pyramid.fanout_blocking_pass, the .blocked_explicit of every level)
on the usual maps (test_block_explicit_pass.MAPS), on the board before every
round of the block-explicit pass, judged against
test_block_explicit_pass.single_link_split. Run:
python make_blocked_explicit_results_page.py"""
import html
import os
from collections import deque

import numpy as np

import test_block_explicit_pass as T
from algo.cores import Base, Pyramid, DeviceMemory
from algo.map_of_squares import SquareItem, StateEnum as S
from make_skeleton_pages import CSS

OUT = os.path.join(os.path.dirname(__file__), "..", "html_out", "blocking", "blocked_explicit_results.html")
CELL, PAD = 22, 22
LEVEL_NAMES = {0: "base", 1: "level 1", 2: "level 2 (top)"}


def analyse(states, shape):
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = states[idx]
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3, clip=True)
    Base.init_map(mem)
    succ = Base._single_forcers(mem.map)
    found = Pyramid.fanout_blocking_pass(mem)
    level = {}
    for lv, arr in enumerate(mem.pyramid):
        for core in arr.flat:
            for f in core.blocked_explicit:
                level.setdefault(f, lv)
    split = T.single_link_split(states, shape)
    return succ, found, level, split


def path(succ, start, goal):
    """Shortest chain start -> ... -> goal over single links, or None."""
    prev, todo = {start: None}, deque([start])
    while todo:
        x = todo.popleft()
        if x == goal:
            out = []
            while x is not None:
                out.append(x)
                x = prev[x]
            return out[::-1]
        for y in succ.get(x, ()):
            if y not in prev:
                prev[y] = x
                todo.append(y)
    return None


def branches(succ, f, a, b):
    """Two chains from f, through different successors if there are any,
    ending on a and on b."""
    best = None
    for s1 in succ.get(f, ()):
        for s2 in succ.get(f, ()):
            if s1 == s2 and len(succ.get(f, ())) > 1:
                continue
            pa, pb = path(succ, s1, a), path(succ, s2, b)
            if pa and pb:
                cand = ([f] + pa, [f] + pb)
                if best is None or len(pa) + len(pb) < len(best[0]) + len(best[1]):
                    best = cand
    return best


def board_svg(states, shape, succ, found, split):
    rows, cols = shape
    w, h = PAD + cols * CELL + 6, PAD + rows * CELL + 6
    o = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img">',
         '<defs>' + "".join(
             f'<marker id="m{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
             f'<path d="M0,0 L10,5 L0,10 z" fill="var({v})"/></marker>'
             for k, v in (("l", "--faint"), ("a", "--ba"), ("b", "--bb"))) + '</defs>']
    x0 = y0 = PAD
    ineligible = split["self_blocked"] | split["pairwise_blocked"]
    for i in range(cols):
        o.append(f'<text x="{x0 + i * CELL + CELL / 2}" y="{y0 - 6}" text-anchor="middle" class="ax">{i}</text>')
    for i in range(rows):
        o.append(f'<text x="{x0 - 5}" y="{y0 + i * CELL + CELL / 2 + 3}" text-anchor="end" class="ax">{i}</text>')
    for (r, c), v in states.items():
        cls = {S.free: "free", S.chosen: "cho", S.blocked: "blk"}[v]
        if v == S.free and (r, c) in ineligible:
            cls = "inel"
        o.append(f'<rect x="{x0 + c * CELL + 1.5}" y="{y0 + r * CELL + 1.5}" width="{CELL - 3}" height="{CELL - 3}" rx="2" class="{cls}"/>')
    for k in range(0, max(rows, cols) + 1, 3):
        if k <= cols:
            o.append(f'<line x1="{x0 + k * CELL}" y1="{y0}" x2="{x0 + k * CELL}" y2="{y0 + rows * CELL}" class="{"sup" if k % 9 == 0 else "tile"}"/>')
        if k <= rows:
            o.append(f'<line x1="{x0}" y1="{y0 + k * CELL}" x2="{x0 + cols * CELL}" y2="{y0 + k * CELL}" class="{"sup" if k % 9 == 0 else "tile"}"/>')

    def arrow(a, b, cls, mk, inset=6):
        ax, ay = x0 + a[1] * CELL + CELL / 2, y0 + a[0] * CELL + CELL / 2
        bx, by = x0 + b[1] * CELL + CELL / 2, y0 + b[0] * CELL + CELL / 2
        dx, dy = bx - ax, by - ay
        n = (dx * dx + dy * dy) ** .5 or 1
        ux, uy = dx / n, dy / n
        o.append(f'<line x1="{ax + ux * inset:.1f}" y1="{ay + uy * inset:.1f}" x2="{bx - ux * inset:.1f}" '
                 f'y2="{by - uy * inset:.1f}" class="{cls}" marker-end="url(#{mk})"/>')

    for a, bs in succ.items():
        for b in bs:
            arrow(a, b, "lkf", "ml")
    for f, (a, b) in found.items():
        br = branches(succ, f, a, b)
        if br:
            for chain, cls, mk in ((br[0], "lka", "ma"), (br[1], "lkb", "mb")):
                for p, q in zip(chain, chain[1:]):
                    arrow(p, q, cls, mk)
        for z, cls in ((a, "pa"), (b, "pb")):
            o.append(f'<rect x="{x0 + z[1] * CELL + 3}" y="{y0 + z[0] * CELL + 3}" width="{CELL - 6}" height="{CELL - 6}" rx="2" class="{cls}"/>')
    for f in found:
        cls = "fx" if f in split["fanouts"] else "fe"
        o.append(f'<circle cx="{x0 + f[1] * CELL + CELL / 2}" cy="{y0 + f[0] * CELL + CELL / 2}" r="6" class="{cls}"/>')
    for f in split["fanouts"] - set(found):
        o.append(f'<circle cx="{x0 + f[1] * CELL + CELL / 2}" cy="{y0 + f[0] * CELL + CELL / 2}" r="7" class="fm"/>')
    o.append("</svg>")
    return "".join(o)


def verdict(f, split):
    if f in split["fanouts"]:
        return "fan-out", "ok"
    if f in split["pairwise_blocked"]:
        return "upstream of a fan-out", "warn"
    if f in split["self_blocked"]:
        return "only self-blocked", "warn"
    return "unsound", "bad"


EXTRA_CSS = """
:root { --cho:#1b2230; --faint:#9fb4d6; --ba:#1e6fd9; --bb:#e07b00; --inel:#f6d7d3; --bad:#d62f2f; --warn:#c27a12 }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --cho:#e3e7e2; --faint:#3f5675; --ba:#5fa8ff;
  --bb:#ffad4d; --inel:#4a2a2a; --bad:#ff6b5e; --warn:#e9a53c } }
:root[data-theme="dark"] { --cho:#e3e7e2; --faint:#3f5675; --ba:#5fa8ff; --bb:#ffad4d; --inel:#4a2a2a; --bad:#ff6b5e; --warn:#e9a53c }
svg .cho { fill:var(--cho) } svg .blk { fill:var(--blk); opacity:1 } svg .inel { fill:var(--inel); stroke:var(--muted); stroke-width:.6 }
svg .sup { stroke:var(--fg); stroke-width:2.2; opacity:.8 }
svg .lkf { stroke:var(--faint); stroke-width:1.1; opacity:.8 } svg .lka { stroke:var(--ba); stroke-width:2.4 }
svg .lkb { stroke:var(--bb); stroke-width:2.4 }
svg .pa { fill:none; stroke:var(--ba); stroke-width:2.5 } svg .pb { fill:none; stroke:var(--bb); stroke-width:2.5 }
svg .fx { fill:var(--bad); stroke:var(--panel); stroke-width:1.5 } svg .fe { fill:var(--warn); stroke:var(--panel); stroke-width:1.5 }
svg .fm { fill:none; stroke:var(--bad); stroke-width:2.5; stroke-dasharray:3 2 }
.boards { display:grid; grid-template-columns:repeat(auto-fill,minmax(min(520px,100%),1fr)); gap:16px }
.card table { font-size:.8rem } td.ok { color:var(--ok) } td.warn { color:var(--warn) } td.bad { color:var(--bad); font-weight:600 }
table.sum { font-size:.85rem; background:var(--panel); border:1px solid var(--rule); border-collapse:collapse }
table th, table td { padding:4px 10px; border-bottom:1px solid var(--rule); text-align:right; font-variant-numeric:tabular-nums }
table td { white-space:nowrap } table th:first-child, table td:first-child { text-align:left } table th { color:var(--muted); font-weight:500; vertical-align:bottom }
.tablewrap { overflow-x:auto }
"""

LEGEND = (
    '<span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="2" fill="var(--cho)"/></svg>chosen</span>'
    '<span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="2" fill="var(--blk)"/></svg>blocked</span>'
    '<span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="2" fill="var(--inel)" stroke="var(--muted)" stroke-width=".6"/></svg>free, ineligible (single-link reference)</span>'
    '<span><svg width="16" height="16"><circle cx="8" cy="8" r="6" fill="var(--bad)"/></svg>found: a fan-out</span>'
    '<span><svg width="16" height="16"><circle cx="8" cy="8" r="6" fill="var(--warn)"/></svg>found: ineligible, but not the split point</span>'
    '<span><svg width="18" height="18"><circle cx="9" cy="9" r="7" fill="none" stroke="var(--bad)" stroke-width="2.5" stroke-dasharray="3 2"/></svg>fan-out missed</span>'
    '<span><svg width="34" height="12"><line x1="2" y1="6" x2="30" y2="6" stroke="var(--ba)" stroke-width="2.4"/></svg><svg width="16" height="16"><rect x="2" y="2" width="12" height="12" fill="none" stroke="var(--ba)" stroke-width="2.5"/></svg>branch to a, and a</span>'
    '<span><svg width="34" height="12"><line x1="2" y1="6" x2="30" y2="6" stroke="var(--bb)" stroke-width="2.4"/></svg><svg width="16" height="16"><rect x="2" y="2" width="12" height="12" fill="none" stroke="var(--bb)" stroke-width="2.5"/></svg>branch to b, and b</span>'
    '<span><svg width="34" height="12"><line x1="2" y1="6" x2="30" y2="6" stroke="var(--faint)" stroke-width="1.2"/></svg>other single links</span>'
    '<span>thin lines: base tiles; thick: level-1 supertiles</span>')


def main():
    summary, cards = [], []
    for name, raw, tiles, size, origin in T.MAPS:
        mem = T._run_pass(raw, tiles, size, origin)
        boards = [b for b, _r, _s in mem.block_explicit_pass_rounds] or [T._states(mem.map)]
        for rnd, states in enumerate(boards, 1):
            succ, found, level, split = analyse(states, raw.shape)
            fan = split["fanouts"]
            inel = split["self_blocked"] | split["pairwise_blocked"]
            exact, extra, missed = set(found) & fan, set(found) - fan, fan - set(found)
            unsound = set(found) - inel
            per_level = [sum(1 for f in found if level[f] == lv) for lv in range(3)]
            nfree = sum(1 for v in states.values() if v == S.free)
            label = f"{name}, round {rnd}" if mem.block_explicit_pass_rounds else f"{name} (nothing ineligible)"
            summary.append(f"<tr><td>{html.escape(label)}</td><td>{nfree}</td><td>{sum(len(v) for v in succ.values())}</td>"
                           f"<td>{len(inel)}</td><td>{len(fan)}</td><td>{len(found)}</td><td>{len(exact)}</td>"
                           f"<td>{len(extra)}</td><td>{len(missed)}</td><td>{len(unsound)}</td>"
                           f"<td>{' / '.join(map(str, per_level))}</td></tr>")
            rows = []
            for f in sorted(found):
                a, b = found[f]
                v, cls = verdict(f, split)
                rows.append(f"<tr><td>{f}</td><td>{a} / {b}</td><td>{LEVEL_NAMES.get(level[f], level[f])}</td>"
                            f"<td>{', '.join(map(str, sorted(succ.get(f, ()))))}</td><td class=\"{cls}\">{v}</td></tr>")
            for f in sorted(missed):
                rows.append(f"<tr><td>{f}</td><td>-</td><td>-</td><td>{', '.join(map(str, sorted(succ.get(f, ()))))}</td>"
                            f"<td class=\"bad\">missed fan-out</td></tr>")
            table = ('<div class="tablewrap"><table><tr><th>found f</th><th>pair a / b</th><th>found at</th>'
                     '<th>f forces</th><th>verdict</th></tr>' + "".join(rows) + "</table></div>") if rows else \
                "<p>Nothing found, nothing to find.</p>"
            cards.append(f'<div class="card"><h3>{html.escape(label)}</h3>'
                         f'{board_svg(states, raw.shape, succ, found, split)}{table}</div>')
    doc = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blocked-explicit results</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{CSS}{EXTRA_CSS}</style>
<div class="wrap">
  <h1>Pass 1a on the usual maps: .blocked_explicit</h1>
  <nav><a href="skeleton_sources.html">.sources</a> <a href="skeleton_transit.html">.transit</a> <a href="skeleton_sinks.html">.sinks</a> <a href="skeleton_matching.html">matching</a></nav>
  <p class="lede">The result of <code>Pyramid.fanout_blocking_pass</code> (blocking without self-blocking): every fan-out it puts on the <code>.blocked_explicit</code> of some level, on the board before every round of the block-explicit pass, for the five usual maps (<code>test_block_explicit_pass.MAPS</code>). Judged against the brute force <code>single_link_split</code>: "fan-out" means a cell with two different successors whose chains end on the two cells of a pair that is not self-blocked. The other single links are drawn faintly; for every found cell, one chain to a and one to b. Generated by <code>SquarePlacement/make_blocked_explicit_results_page.py</code>.</p>
  <div class="tablewrap"><table class="sum">
    <tr><th>board</th><th>free</th><th>single links</th><th>ineligible<br>(reference)</th><th>fan-outs<br>(reference)</th><th>found</th><th>exact</th><th>found, not<br>the split point</th><th>missed</th><th>unsound</th><th>found at<br>base / L1 / L2</th></tr>
    {"".join(summary)}
  </table></div>
  <p class="lede">The two cells found that are not the split point are correct (ineligible) but not minimal. (17,11) on swept_seed2: its links into the next tile are looked up by its id, not per link, and only one of its successors reaches both cells. (12,15) on swept_seed4: the pair is self-blocked, but across tiles, so base level cannot drop it. On these maps every ineligible cell is both self-blocked and pairwise-blocked.</p>
  <div class="legend">{LEGEND}</div>
  <div class="boards">{"".join(cards)}</div>
</div>
"""
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
