"""Swept seed 2, trial placements of (10,9) and (11,7) on the board before the fairy's
round 3 (trial_blocks.html, trial_10_9_seed2_steps.html), redone against the
Phase1 single-link passes (1a fan-out blocking, 1b self-blocking, the
ineligible pass; 2026-12-05).

The page shows the passes find nothing on that board, and why: the fairy's
chains from (10,9) and (11,7) to the pair (14,3)/(15,4) runs through n-ary seats -
blocks with several free corners that get down to one only after several
cells of the same chain are placed. Each layer of the trial is drawn with
its seats split into single-link steps and n-ary steps (with their inputs).

Output: html_out/blocking/trial_10_9_seed2_passes.html, trial_11_7_seed2_passes.html"""
import html
import os

import numpy as np

import test_block_explicit_pass as T
from algo.cores import Base, Pyramid
from algo.map_of_squares import StateEnum as S
from make_skeleton_pages import CSS
from test_self_blocking import board_mem
from originalMaps import state_only

CELL, PAD = 22, 22
CROP = ((8, 17), (0, 14))          # rows, cols shown on the step cards (inclusive)


def board():
    name, raw, *_ = [m for m in T.MAPS if m[0] == "swept_seed2"][0]
    m = state_only(raw)
    st0 = {i: m[i].state for i in np.ndindex(m.shape)}
    _final, rounds = T.fairy_reference(st0, raw.shape)
    return rounds, raw.shape


def corners(p):
    r, c = p
    return [(r - 1, c - 1), (r - 1, c), (r, c - 1), (r, c)]


def trial(b, shape, X):
    """The fairy's trial of X, layer by layer. Each layer: [(seat, pixel,
    [(other corner, chain cells that blocked it)])], plus the closing pair."""
    st, chain = dict(b), {X}
    T._place(st, [X], shape)
    layers, pair = [], None
    while True:
        seats, holes = T._scan(st, shape)
        assert not holes
        if not seats:
            break
        layer = []
        for a in sorted(seats):
            p = seats[a]
            others = [k for k in corners(p) if k != a and b.get(k) == S.free]
            inputs = [(k, sorted(c for c in chain if k in T._diag(c, shape))) for k in others]
            layer.append((a, p, inputs))
        layers.append(layer)
        bad = [(a, d) for a in sorted(seats) for d in T._diag(a, shape) if d in seats or d in chain]
        if bad:
            pair = bad[0]
            break
        chain |= set(seats)
        T._place(st, list(seats), shape)
    return layers, pair


def closure(succ, x):
    seen, stack = {x}, [x]
    while stack:
        for y in succ.get(stack.pop(), ()):
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return seen


# --- drawing ---------------------------------------------------------------------

def svg(b, shape, crop=None, trial_cells=(), new_single=(), new_nary=(), arrows=(), dashed=(),
        boxes=(), pair=(), mark=(), links=()):
    (r0, r1), (c0, c1) = crop or ((0, shape[0] - 1), (0, shape[1] - 1))
    nr, nc = r1 - r0 + 1, c1 - c0 + 1
    w, h = PAD + nc * CELL + 6, PAD + nr * CELL + 6
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img">',
           '<defs>'
           '<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="var(--link)"/></marker>'
           '<marker id="n" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="var(--in)"/></marker>'
           '<marker id="g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4" markerHeight="4" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="var(--muted)"/></marker></defs>']

    def at(x):
        return PAD + (x[1] - c0) * CELL + CELL / 2, PAD + (x[0] - r0) * CELL + CELL / 2

    def shown(x):
        return r0 <= x[0] <= r1 and c0 <= x[1] <= c1

    for i in range(nc):
        out.append(f'<text x="{PAD + i * CELL + CELL / 2}" y="{PAD - 6}" text-anchor="middle" class="ax">{c0 + i}</text>')
    for i in range(nr):
        out.append(f'<text x="{PAD - 4}" y="{PAD + i * CELL + CELL / 2 + 3}" text-anchor="end" class="ax">{r0 + i}</text>')
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            x, y = PAD + (c - c0) * CELL, PAD + (r - r0) * CELL
            s = b[(r, c)]
            cls = {S.free: "free", S.blocked: "blk", S.chosen: "cho"}[s]
            if (r, c) in trial_cells:
                cls = "tri"
            if (r, c) in new_single:
                cls = "nsl"
            if (r, c) in new_nary:
                cls = "nna"
            out.append(f'<rect x="{x + 2}" y="{y + 2}" width="{CELL - 4}" height="{CELL - 4}" rx="3" class="{cls}"/>')
            if (r, c) in mark:
                cx, cy = x + CELL / 2, y + CELL / 2
                out.append(f'<circle cx="{cx}" cy="{cy}" r="9" class="mark"/>')
    for k in range(0, nc + 1):
        if (c0 + k) % 3 == 0:
            p = PAD + k * CELL
            out.append(f'<line x1="{p}" y1="{PAD}" x2="{p}" y2="{PAD + nr * CELL}" class="tile"/>')
    for k in range(0, nr + 1):
        if (r0 + k) % 3 == 0:
            p = PAD + k * CELL
            out.append(f'<line x1="{PAD}" y1="{p}" x2="{PAD + nc * CELL}" y2="{p}" class="tile"/>')
    for p in boxes:
        (pr, pc) = p
        x, y = PAD + (pc - 1 - c0) * CELL, PAD + (pr - 1 - r0) * CELL
        out.append(f'<rect x="{x}" y="{y}" width="{2 * CELL}" height="{2 * CELL}" rx="4" class="box"/>')
    for a, d in pair:
        (ax, ay), (bx, by) = at(a), at(d)
        out.append(f'<line x1="{ax}" y1="{ay}" x2="{bx}" y2="{by}" class="pair"/>')

    def arrow(a, d, cls, mk):
        if not (shown(a) and shown(d)):
            return
        (ax, ay), (bx, by) = at(a), at(d)
        dx, dy = bx - ax, by - ay
        n = (dx * dx + dy * dy) ** .5
        ux, uy = dx / n, dy / n
        x1, y1, x2, y2 = ax + ux * 6, ay + uy * 6, bx - ux * 8, by - uy * 8
        if n > CELL * 1.5:
            mx, my = (x1 + x2) / 2 - uy * 8, (y1 + y2) / 2 + ux * 8
            out.append(f'<path d="M{x1:.1f},{y1:.1f} Q{mx:.1f},{my:.1f} {x2:.1f},{y2:.1f}" fill="none" class="{cls}" marker-end="url(#{mk})"/>')
        else:
            out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}" marker-end="url(#{mk})"/>')

    for a, d in links:
        arrow(a, d, "lkg", "g")
    for a, d in arrows:
        arrow(a, d, "lk", "a")
    for a, d in dashed:
        arrow(a, d, "lkn", "n")
    out.append("</svg>")
    return "".join(out)


EXTRA_CSS = """
svg .cho { fill:var(--fg); opacity:.85 } svg .tri { fill:#7a4fd0 } svg .nsl { fill:var(--link) } svg .nna { fill:var(--in) }
svg .box { fill:none; stroke:var(--in); stroke-width:1.6; stroke-dasharray:4 3 }
svg .lkn { stroke:var(--in); stroke-width:2; stroke-dasharray:5 3 } svg .lkg { stroke:var(--muted); stroke-width:1.1; opacity:.7 }
svg .pair { stroke:#d22; stroke-width:4; opacity:.8 } svg .mark { fill:none; stroke:#d22; stroke-width:2 }
.steps { display:grid; grid-template-columns:repeat(auto-fill,minmax(min(380px,100%),1fr)); gap:16px }
table.t { border-collapse:collapse; font-size:.85rem } table.t td, table.t th { border-bottom:1px solid var(--rule); padding:3px 10px; text-align:left }
table.t th { color:var(--muted); font-weight:600 } .k-s { color:var(--link); font-weight:600 } .k-n { color:var(--in); font-weight:600 }
.box2 { background:var(--panel); border:1px solid var(--rule); border-radius:8px; padding:14px 16px; display:grid; gap:10px }
.box2 h2 { font-size:1.15rem; margin:0 }
"""

LEGEND = (
    '<span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="3" fill="var(--fg)" opacity=".85"/></svg>chosen on the board</span>'
    '<span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="3" fill="var(--blk)" opacity=".45"/></svg>blocked on the board</span>'
    '<span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="3" fill="#7a4fd0"/></svg>placed by the trial (earlier layers)</span>'
    '<span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="3" fill="var(--link)"/></svg>seat of this layer: single link</span>'
    '<span><svg width="16" height="16"><rect x="1" y="1" width="14" height="14" rx="3" fill="var(--in)"/></svg>seat of this layer: n-ary</span>'
    '<span><svg width="30" height="10"><line x1="2" y1="5" x2="26" y2="5" stroke="var(--link)" stroke-width="2"/></svg>single link (on the board)</span>'
    '<span><svg width="30" height="10"><line x1="2" y1="5" x2="26" y2="5" stroke="var(--in)" stroke-width="2" stroke-dasharray="5 3"/></svg>input of an n-ary seat</span>'
    '<span><svg width="20" height="20"><rect x="1" y="1" width="18" height="18" rx="3" fill="none" stroke="var(--in)" stroke-dasharray="4 3"/></svg>2x2 block whose last corner is the seat</span>'
    '<span><svg width="30" height="10"><line x1="2" y1="5" x2="26" y2="5" stroke="#d22" stroke-width="4" opacity=".8"/></svg>contradiction: two chain cells diagonal to each other</span>')


def fc(x):
    return f"({x[0]},{x[1]})"


TRIALS = [(10, 9), (11, 7)]


def page_name(x):
    return f"trial_{x[0]}_{x[1]}_seed2_passes.html"


def main(X):
    rounds, shape = board()
    assert sorted(rounds[2][1]) == TRIALS
    b = rounds[2][0]
    reason = rounds[2][1][X]
    mem = board_mem(b, shape)
    succ = Base._single_forcers(mem.map)
    ineligible, fan, selfb = Pyramid.single_link_phase1(mem, with_1a=True)
    split = T.single_link_split(b, shape)
    layers, pair = trial(b, shape, X)
    assert pair == (reason[1], reason[2])
    reach = closure(succ, X)
    fanouts = {a: sorted(v) for a, v in succ.items() if len(v) > 1}

    all_links = [(a, d) for a, ds in succ.items() for d in ds]
    chain_links = [(a, d) for a, d in all_links if a in reach]

    # --- per-layer cards
    cards, rows, placed = [], [], {X}
    n_single = n_nary = 0
    out_x = sorted(succ.get(X, ()))
    cards.append(
        f'<div class="card"><h3><span class="id">layer 0</span> place {fc(X)}</h3>'
        + svg(b, shape, CROP, trial_cells={X}, mark={X}, links=all_links)
        + f"<p>{fc(X)} is chosen; its diagonal neighbours are blocked. The grey arrows are every single "
          f"link on the board; {fc(X)} has {len(out_x)}: {', '.join(fc(c) for c in out_x) or 'none'}.</p></div>")
    first_nary = None
    for i, layer in enumerate(layers, 1):
        single, nary, arrows, dashed, boxes, notes = set(), set(), [], [], [], []
        for a, p, inputs in layer:
            boxes.append(p)
            srcs = sorted({c for _k, cs in inputs for c in cs})
            if len(inputs) == 1:
                single.add(a)
                n_single += 1
                arrows += [(c, a) for c in srcs]
                kind = '<span class="k-s">single link</span>'
            else:
                nary.add(a)
                n_nary += 1
                dashed += [(c, a) for c in srcs]
                kind = f'<span class="k-n">{len(inputs) + 1}-ary</span>'
                if first_nary is None:
                    first_nary = (i, a, srcs)
            why = "; ".join(f"{fc(k)} blocked by {', '.join(fc(c) for c in cs)}" for k, cs in inputs)
            notes.append(f"<li><b>{fc(a)}</b> {kind}, block at pixel {fc(p)}: {why}</li>")
            rows.append(f"<tr><td>{i}</td><td>{fc(a)}</td><td>{fc(p)}</td><td>{kind}</td>"
                        f"<td>{', '.join(fc(c) for c in srcs)}</td></tr>")
        last = i == len(layers)
        title = f"layer {i}" + (" - contradiction" if last else "")
        txt = "<ul>" + "".join(notes) + "</ul>"
        if last:
            txt += (f"<p>{fc(pair[0])} and {fc(pair[1])} are both seats of this layer and diagonal to each "
                    f"other: the trial of {fc(X)} ends in a contradiction, {fc(X)} is blocked.</p>")
        cards.append(f'<div class="card"><h3><span class="id">{title}</span></h3>'
                     + svg(b, shape, CROP, trial_cells=placed, new_single=single, new_nary=nary,
                           arrows=arrows, dashed=dashed, boxes=boxes, pair=[pair] if last else ())
                     + txt + "</div>")
        placed |= single | nary

    # --- the single-link view
    fo = [f"{fc(a)} is a fan-out, to {', '.join(fc(c) for c in fanouts[a])}" for a in sorted(reach) if a in fanouts]
    sl_card = (
        f'<div class="card"><h3><span class="id">single links</span> what Phase1 sees from {fc(X)}</h3>'
        + svg(b, shape, CROP, trial_cells=reach, mark={X}, arrows=chain_links)
        + f"<p>The chain of {fc(X)} through single links: {', '.join(fc(c) for c in sorted(reach))}. "
          + ("; ".join(fo) + ". " if fo else "")
          + "No two of these cells are diagonal to each other: nothing for 1a (no fan-out's branches "
            "block each other), nothing for 1b (no cell reaches a diagonal neighbour).</p></div>")

    overview = (
        '<div class="card wide"><h3><span class="id">board</span> swept seed 2 before the fairy\'s round 3</h3>'
        + svg(b, shape, None, mark={X}, links=all_links)
        + f"<p>21x21 cells, {sum(v == S.free for v in b.values())} free, {len(all_links)} single links "
          f"(grey), {len(fanouts)} fan-outs. Thick lines: base tiles 3x3.</p></div>")

    # how this trial relates to the other trial of round 3
    rel = []
    for y in TRIALS:
        if y == X:
            continue
        ly, _p = trial(b, shape, y)
        where = [k for k, layer in enumerate(ly, 1) for a, _q, _i in layer if a == X]
        mine = [k for k, layer in enumerate(layers, 1) for a, _q, _i in layer if a == y]
        shared = sorted({a for layer in ly for a, _q, _i in layer} & {a for layer in layers for a, _q, _i in layer})
        if where:
            rel.append(f"{fc(X)} is itself a seat of {fc(y)}'s trial (layer {where[0]}). The two trials share "
                       f"{len(shared)} seats and end in the same pair, but not along the same steps: seats can "
                       f"be forced through different blocks in the two trials.")
        elif mine:
            rel.append(f"{fc(y)} is a seat of this trial (layer {mine[0]}).")
    rel_txt = " ".join(rel)

    fl, fa, fs = first_nary
    nary_list = sorted(a for layer in layers for a, _p, inp in layer if len(inp) > 1)
    others = " ".join(f'<a href="{page_name(y)}">passes for {fc(y)}</a>' for y in TRIALS if y != X)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Swept seed 2, {fc(X)}: the Phase1 passes step by step</title>
<style>{CSS}{EXTRA_CSS}</style></head><body><div class="wrap">
<nav><a href="trial_blocks.html">trial_blocks</a><a href="trial_10_9_seed2_steps.html">fairy trial of (10,9)</a>
{others}<a href="blocked_explicit_results.html">.blocked_explicit results</a></nav>
<h1>Swept seed 2, {fc(X)}: the Phase1 passes step by step</h1>
<p class="lede">The fairy blocks {fc(X)} in round 3 with reason {html.escape(str(reason))}. Below, the same
board goes through the new Phase1 single-link passes (1a fan-out blocking, 1b self-blocking, the
ineligible pass), and the fairy's trial is redone layer by layer, with each forced cell marked as a
single-link step or an n-ary step.</p>

<div class="box2"><h2>Result</h2>
<table class="t"><tr><th>pass</th><th>found on this board</th></tr>
<tr><td>1a fan-out blocking (<code>Pyramid.fanout_blocking_pass</code>)</td><td>{len(fan)} fan-outs blocked {sorted(fan) or ''}</td></tr>
<tr><td>1b self-blocking (<code>Pyramid.self_blocking_pass</code>)</td><td>{len(selfb)} self-blocked sources {sorted(selfb) or ''}</td></tr>
<tr><td>ineligible pass</td><td>{len(ineligible)} cells {sorted(ineligible) or ''}</td></tr>
<tr><td>brute force <code>single_link_split</code></td><td>self-blocked {len(split['self_blocked'])}, pairwise-blocked {len(split['pairwise_blocked'])}</td></tr>
<tr><td>fairy (seat rule, all layers)</td><td>{len(rounds[2][1])} cells: {', '.join(fc(c) for c in sorted(rounds[2][1]))}</td></tr>
</table>
<p>The passes are not wrong: they match the single-link brute force exactly (nothing). {fc(X)}'s
contradiction is not a single-link fact. Its trial takes {len(layers)} layers and {n_single + n_nary}
seats: <b>{n_single} single-link steps</b> and <b>{n_nary} n-ary steps</b>. The first n-ary step is in
layer {fl}: {fc(fa)} gets its last corner only when {' <i>and</i> '.join(fc(c) for c in fs)} are all placed.
From there on the chain runs through n-ary seats ({', '.join(fc(c) for c in nary_list)}) and reaches the
pair {fc(pair[0])}/{fc(pair[1])}. Every input of every n-ary seat is a cell of the same chain. {rel_txt}
This is TODO 7: n-ary seats whose inputs all come from one chain behave like single links for that chain,
and the skeleton has to decide which of them matter.</p></div>

<div class="legend">{LEGEND}</div>
<div class="steps">{overview}{sl_card}</div>
<h2 style="margin:0;font-size:1.15rem">The fairy's trial, layer by layer</h2>
<div class="steps">{''.join(cards)}</div>
<div class="box2"><h2>All seats of the trial</h2>
<table class="t"><tr><th>layer</th><th>seat</th><th>pixel</th><th>kind</th><th>forced by (chain cells)</th></tr>
{''.join(rows)}</table></div>
</div></body></html>"""
    out = os.path.join(os.path.dirname(__file__), "..", "html_out", "blocking", page_name(X))
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(os.path.abspath(out), "single", n_single, "nary", n_nary)


if __name__ == "__main__":
    for x in TRIALS:
        main(x)
