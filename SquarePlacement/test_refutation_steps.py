"""A refutation through n-ary facts, step by step (2026-11-21, Ivo: "recall
the situation in Figure 1 bottom. If there is no test for it, create one.
Display what is going on in several steps.") - Figure 1 bottom of
docs/block_explicit: candidate Z = (9,11) on swept map seed 1 with superlattice
placement tiles is refuted, but only through n-ary facts: over single links
alone its chain ends at (11,12) without a contradiction.

The test takes the links and n-ary collapses the pass has when it finds the
refutation (a snapshot at Base.contradictory_after_nary, before the rerun
drops them), grows Z's chain layer by layer - single links, and n-ary
collapse targets once all members of one of their conditions are in the
chain - up to the first contradiction, and checks every step: which cells,
from where, and in real space the pixel each new cell is the last square
for. Page: html_out/blocking/refutation_9_11_steps.html.
"""
import os

import numpy as np

from algo.cores import Base, Pyramid, DeviceMemory
from links_html import render_refutation_steps_html
from algo.map_of_squares import StateEnum
from test_nary_isolation import HTML_DIR
from originalMaps import state_only, simulate_forced, completable_swept_map, find_holes
from test_nary_superlattice import superlattice_tiles

Z = (9, 11)
DIAG = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _snapshot_at_refutation(monkeypatch, raw, z=Z):
    """One pass; returns (mem, snapshot): the single links and z's n-ary
    collapses at the moment the pass looks for refutations with z still a
    candidate (the first run)."""
    snap = {}
    after_nary = Base.contradictory_after_nary

    def spy(mem):
        if z not in mem.suspended and "forcers" not in snap:
            snap["forcers"] = Base._single_forcers(mem.map)
            snap["nary"] = {y: [frozenset(m) for m in members]
                            for (c, y), members in mem.collapsed.items() if c == z}
        return after_nary(mem)
    monkeypatch.setattr(Base, "contradictory_after_nary", staticmethod(spy))
    Pyramid.set_placement_tiles(superlattice_tiles(7, 7, (1, 1)), 3, 0)
    mem = DeviceMemory(state_only(raw), 3)
    Pyramid.onepass(mem)
    return mem, snap


def _derive(forcers, nary, z=Z):
    """Z's chain, layer by layer, to the first contradiction: [(new cells
    {cell: ("single", forcer) or ("nary", members)}, blocking pairs)]."""
    chain, layer, src, steps = set(), {z: ("candidate", None)}, {}, []
    while layer:
        chain |= set(layer)
        pairs = Base.blocking_pairs(chain, chain)
        steps.append((layer, pairs))
        if pairs:
            return steps
        nxt = {}
        for x in sorted(layer):
            for y in sorted(forcers.get(x, ())):
                if y not in chain:
                    nxt.setdefault(y, ("single", x))
        for y, members in sorted(nary.items()):
            if y not in chain and y not in nxt:
                done = [m for m in members if m <= chain]
                if done:
                    nxt[y] = ("nary", tuple(sorted(done[0])))
        layer = nxt
    return steps


def _last_square_pixel(states, chain, y):
    """The pixel that has only the square y left once the cells of chain are
    placed: a 2x2 block around y whose other three corners are each blocked -
    already, or by a diagonal neighbour in chain - with none of them chosen.
    Returns (pixel, {corner: blocker or "already"})."""
    for p in (y[0] - 1, y[0]):
        for q in (y[1] - 1, y[1]):
            corners = [k for k in ((p, q), (p, q + 1), (p + 1, q), (p + 1, q + 1)) if k != y]
            if any(states[k] == StateEnum.chosen or k in chain for k in corners):
                continue
            why = {}
            for k in corners:
                by = [c for c in chain if abs(c[0] - k[0]) == 1 and abs(c[1] - k[1]) == 1]
                if by:
                    why[k] = by[0]
                elif states[k] == StateEnum.blocked:
                    why[k] = "already"
            if len(why) == 3:
                return (p + 1, q + 1), why
    return None


def test_refutation_through_nary_facts_step_by_step(monkeypatch):
    raw, filled = completable_swept_map(7, 3, 1)
    states = {idx: raw[idx].state for idx in np.ndindex(raw.shape)}
    mem, snap = _snapshot_at_refutation(monkeypatch, raw)
    assert Z in mem.refuted

    # over single links alone: (9,11) -> (11,12), no contradiction
    chain, pairs = Base.chain_until_contradiction(Z, snap["forcers"])
    assert chain == {Z, (11, 12)} and not pairs

    steps = _derive(snap["forcers"], snap["nary"])
    assert [layer for layer, _p in steps] == [
        {Z: ("candidate", None)},
        {(11, 12): ("single", Z)},
        {(9, 13): ("nary", (Z, (11, 12)))},
        {(8, 15): ("single", (9, 13)), (9, 15): ("single", (9, 13)), (11, 14): ("nary", ((9, 13), (11, 12)))},
        {(7, 16): ("single", (9, 15)), (8, 16): ("single", (8, 15))},
    ]
    final_pairs = steps[-1][1]
    assert final_pairs == {((7, 16), (8, 15)), ((8, 16), (9, 15))}
    full_chain = set().union(*(set(layer) for layer, _p in steps))
    assert Base.test.refutation(mem, Z) == (full_chain, final_pairs)   # what the pages show

    # real space: the pixel each new cell is the last square for
    pixels, so_far = {}, {Z}
    for layer, _p in steps[1:]:
        for y in layer:
            pixels[y] = _last_square_pixel(states, so_far, y)
        so_far |= set(layer)
    assert {y: px[0] for y, px in pixels.items()} == {
        (11, 12): (11, 12), (9, 13): (10, 13), (8, 15): (8, 15), (9, 15): (10, 15),
        (11, 14): (11, 14), (7, 16): (8, 17), (8, 16): (8, 17)}
    # the two n-ary cells need two cells of the chain for their pixel
    assert sorted(b for b in pixels[(9, 13)][1].values() if b != "already") == [Z, (11, 12)]
    assert sorted(b for b in pixels[(11, 14)][1].values() if b != "already") == [(9, 13), (11, 12)]
    # the hole: pixel (8,17) needs (7,16) and (8,16), each forbidding the other's partner
    assert pixels[(7, 16)][1][(8, 16)] == (9, 15) and pixels[(8, 16)][1][(7, 16)] == (8, 15)

    # and it is real: choosing Z on the board leaves a pixel nothing can cover
    _forced, final = simulate_forced(states, raw.shape, Z, return_states=True)
    assert find_holes(final, raw.shape)

    _write_page(raw, steps, pixels)


def _write_page(raw, steps, pixels):
    code = {StateEnum.free: 0, StateEnum.chosen: 1, StateEnum.blocked: 2}
    rows, cols = raw.shape
    cell = lambda p: list(p)
    texts = [
        ("Step 0: the candidate",
         "Z = (9,11), a candidate of its placement tile. One pass on this map reports Z refuted. Below, Z's "
         "chain is grown step by step from the links and n-ary facts the pass had when it found that - up to "
         "the first contradiction."),
        ("Step 1: a single link",
         "(9,11) forces (11,12) through a single link. In real space: pixel (11,12) has only the square (11,12) "
         "left - (10,11) and (11,11) are forbidden already, and Z forbids (10,12). Over single links alone the "
         "chain ends here, without a contradiction."),
        ("Step 2: two cells of the chain together (n-ary)",
         "No single link reaches (9,13): its condition {(9,11), (11,12)} needs both, and both are now forced by "
         "Z. In real space: pixel (10,13) - (9,12) is forbidden already, Z forbids (10,12) and (11,12) forbids "
         "(10,13), so only (9,13) is left."),
        ("Step 3: two single links and one n-ary fact",
         "(9,13) forces (8,15) (pixel (8,15)) and (9,15) (pixel (10,15)) through single links. (11,14) again "
         "needs two cells of the chain: (11,12) forbids (10,13) and (9,13) forbids (10,14), so pixel (11,14) "
         "has only (11,14) left."),
        ("Step 4: the first contradiction",
         "(9,15) forces (7,16) and (8,15) forces (8,16) - both for the same pixel, (8,17): (9,15) forbids (8,16), "
         "so (7,16) must cover it; (8,15) forbids (7,16), so (8,16) must. They block each other: (7,16) with "
         "(8,15), overlapping in pixel (8,16), and (8,16) with (9,15), overlapping in pixel (9,16). Pixel (8,17) "
         "becomes a hole: Z can never be chosen."),
    ]
    data = {"states": [[code[raw[r, c].state] for c in range(cols)] for r in range(rows)],
            "rows": [5, 13], "cols": [8, 18], "candidate": cell(Z), "steps": []}
    chain = set()
    for k, ((layer, pairs), (title, text)) in enumerate(zip(steps, texts)):
        chain |= set(layer)
        links = []
        for y, (kind, src) in layer.items():
            if kind == "single":
                links.append([cell(src), cell(y), "single"])
            elif kind == "nary":
                links += [[cell(m), cell(y), "nary"] for m in src]
        data["steps"].append({
            "title": title, "text": text, "chain": [cell(x) for x in sorted(chain)],
            "new": [cell(y) for y in sorted(layer)], "links": links,
            "pixels": [[cell(pixels[y][0]), cell(y)] for y in sorted(layer) if y in pixels],
            "pairs": [[cell(x), cell(y)] for x, y in sorted(pairs)],
            "hole": [8, 17] if pairs else None})
    out = os.path.join(HTML_DIR, "blocking")
    os.makedirs(out, exist_ok=True)
    render_refutation_steps_html(
        os.path.join(out, "refutation_9_11_steps.html"), "Refutation of (9,11), step by step",
        "Swept map seed 1 with its open seats filled, superlattice placement tiles (Figure 1 bottom of "
        "docs/block_explicit). Each step: the map of squares (left) and real space (right). (9,11) is refuted only "
        "through n-ary facts - two cells of its chain that force a third together.", data)


# --- the same board with (12,12) not chosen and (9,13) placed (2026-11-21) ------------

def _moved_board():
    """Swept map seed 1 (open seats filled) with the placement (12,12) taken
    away and (9,13) placed instead; every blocked cell is again a diagonal
    neighbour of a chosen one."""
    raw, _filled = completable_swept_map(7, 3, 1)
    rows, cols = raw.shape
    chosen = {idx for idx in np.ndindex(raw.shape) if raw[idx].state == StateEnum.chosen}
    chosen = (chosen - {(12, 12)}) | {(9, 13)}
    blocked = {(c[0] + a, c[1] + b) for c in chosen for a, b in DIAG
               if 0 <= c[0] + a < rows and 0 <= c[1] + b < cols} - chosen
    m = state_only(raw)
    for idx in np.ndindex(m.shape):
        m[idx].state = (StateEnum.chosen if idx in chosen else
                        StateEnum.blocked if idx in blocked else StateEnum.free)
    return raw, m


def test_placing_9_13_leaves_the_same_hole(monkeypatch):
    """Ivo: "redo with (12,12) not chosen and the placement at (9,13) - are
    there still two blocking pairs?" Yes - and now the board itself is dead:
    (9,13) forbids (8,14) and (10,14), so the seat rule must place (8,15)
    (pixel (8,15)) and (9,15) (pixel (10,15)); they forbid (7,16) and (8,16)
    - the two pairs (7,16)/(8,15) and (8,16)/(9,15) - and pixel (8,17) has
    no square left. (12,12) plays no part. (9,13) was refuted on the
    original board already, by single links alone, but it is no candidate
    (its placement tile is not one), so no pass reported it; (9,11) was
    refuted because two cells of its chain force (9,13)."""
    from algo.cores import Pyramid as P, Uncompletable
    raw, m = _moved_board()
    assert raw[12, 12].state == StateEnum.chosen and raw[9, 13].state == StateEnum.free
    before = {idx: m[idx].state for idx in np.ndindex(m.shape)}

    # on the original board, (9,13)'s own chain hits the same two pairs
    _mem, snap = _snapshot_at_refutation(monkeypatch, raw)
    chain, pairs = Base.chain_until_contradiction((9, 13), snap["forcers"])
    assert pairs == {((7, 16), (8, 15)), ((8, 16), (9, 15))}
    # (9,13) forces (9,11) by a single link - the reverse of Figure 1, where
    # (9,11) needed (11,12) as well to force (9,13)
    assert chain == {(9, 13), (8, 15), (9, 15), (7, 16), (8, 16), (9, 11), (11, 12)}
    assert not P.in_placement_tile((9, 13))

    # the seat rule on the moved board: round 1, then the hole
    rounds, states = [], dict(before)
    while True:
        seats = {}
        for x in sorted(s for s, v in states.items() if v == StateEnum.free):
            px = _last_square_pixel(states, set(), x)
            if px:
                seats[x] = px[0]
        if not seats:
            break
        placed = {}
        for x in sorted(seats):
            if states[x] != StateEnum.free:
                continue
            states[x] = StateEnum.chosen
            placed[x] = seats[x]
            for a, b in DIAG:
                y = (x[0] + a, x[1] + b)
                if y in states and states[y] == StateEnum.free:
                    states[y] = StateEnum.blocked
        rounds.append(placed)
        if find_holes(states, m.shape):
            break
    assert rounds == [{(8, 15): (8, 15), (9, 11): (10, 12), (9, 15): (10, 15)}]
    assert find_holes(states, m.shape) == [(7, 16)]          # the block whose pixel is (8,17)
    assert states[(7, 16)] == states[(8, 16)] == StateEnum.blocked

    # cores' own seat rule refuses the board
    mem = DeviceMemory(m, 3)
    try:
        P.fill_seats(mem)
        raise AssertionError("expected Uncompletable")
    except Uncompletable as e:
        assert "(7,16)" in str(e)

    code = {StateEnum.free: 0, StateEnum.chosen: 1, StateEnum.blocked: 2}
    grid = [[code[before[(r, c)]] for c in range(m.shape[1])] for r in range(m.shape[0])]
    seats1 = sorted(rounds[0])
    steps = [
        {"title": "Step 0: (12,12) taken away, (9,13) placed",
         "text": "The board of Figure 1 with one placement moved: (12,12) is no longer chosen - (11,11), (11,13), "
                 "(13,11), (13,13) are free again - and (9,13) is placed, which forbids (8,12), (8,14), (10,12) "
                 "and (10,14). Z marks (9,13).",
         "chain": [], "new": [], "links": [], "pixels": [], "pairs": [], "hole": None},
        {"title": "Step 1: the seat rule",
         "text": "Three pixels have one square left: (8,15) has only (8,15), since (9,13) forbids (8,14); (10,15) "
                 "has only (9,15), since (9,13) forbids (10,14); (10,12) has only (9,11), since (9,13) forbids "
                 "(10,12). All three are placed. Before, (9,11) forced (9,13); now (9,13) forces (9,11).",
         "chain": [list(x) for x in seats1], "new": [list(x) for x in seats1], "links": [],
         "pixels": [[list(rounds[0][x]), list(x)] for x in seats1], "pairs": [], "hole": None},
        {"title": "Step 2: the hole",
         "text": "Pixel (8,17) can be covered by (7,16), (7,17), (8,16) or (8,17). (7,17) and (8,17) are forbidden "
                 "already; (8,15) forbids (7,16) and (9,15) forbids (8,16) - the same two pairs as in Figure 1, "
                 "(7,16)/(8,15) and (8,16)/(9,15). No square is left: the board cannot be completed.",
         "chain": [list(x) for x in seats1], "new": [], "links": [], "pixels": [],
         "pairs": [[[7, 16], [8, 15]], [[8, 16], [9, 15]]], "hole": [8, 17]},
    ]
    out = os.path.join(HTML_DIR, "blocking")
    os.makedirs(out, exist_ok=True)
    render_refutation_steps_html(
        os.path.join(out, "placing_9_13_steps.html"), "Placing (9,13), step by step",
        "Swept map seed 1 (Figure 1 of docs/block_explicit) with (12,12) not chosen and (9,13) placed instead. "
        "Each step: the map of squares (left) and real space (right).",
        {"states": grid, "rows": [5, 13], "cols": [8, 18], "candidate": [9, 13], "steps": steps})


# --- a fairy blocks (9,13), (8,15), (9,15) on the original board (2026-11-21) ---------

def test_fairy_blocks_9_13_8_15_9_15(monkeypatch):
    """Ivo: "now before placing anything, some fairy blocks fields (9,13),
    (8,15), and (9,15). recompute everything". On the board of Figure 1
    (swept seed 1, open seats filled, superlattice placement tiles):
    - no hole; the seat rule places (8,14) (pixel (8,15)) and (10,14) (pixel
      (10,15)) - (10,14) blocks the candidate (11,15);
    - refuted: (9,11) and (5,11) (before: (9,11), (9,15), (11,15)). (9,11)
      now by single links in one step: it forces (11,12) (pixel (11,12)) and
      (10,13) (pixel (10,13), whose other squares the fairy and (9,11) took)
      - diagonal neighbours. (5,11) is new, through n-ary facts;
    - blocking pairs: (3,15)/(5,11) is gone with (5,11), the other three stay."""
    raw, _filled = completable_swept_map(7, 3, 1)
    board = state_only(raw)
    for c in ((9, 13), (8, 15), (9, 15)):
        assert board[c].state == StateEnum.free
        board[c].state = StateEnum.blocked
    states = {idx: board[idx].state for idx in np.ndindex(board.shape)}
    assert find_holes(states, board.shape) == []
    from originalMaps import fill_open_seats
    assert fill_open_seats(board) == [(8, 14), (10, 14)]
    states = {idx: board[idx].state for idx in np.ndindex(board.shape)}
    assert find_holes(states, board.shape) == [] and states[(11, 15)] == StateEnum.blocked

    Pyramid.set_placement_tiles(superlattice_tiles(7, 7, (1, 1)), 3, 0)
    mem = DeviceMemory(state_only(board), 3)
    Pyramid.onepass(mem)
    assert mem.refuted == {(5, 11), (9, 11)}
    forcers = Base._single_forcers(mem.map)
    chain, pairs = Base.chain_until_contradiction(Z, forcers)
    assert chain == {Z, (11, 12), (10, 13)} and pairs == {((10, 13), (11, 12))}
    assert _last_square_pixel(states, {Z}, (10, 13))[0] == (10, 13)
    assert _last_square_pixel(states, {Z}, (11, 12))[0] == (11, 12)
    assert (5, 11) in mem.nary_refuted and not Base.chain_until_contradiction((5, 11), forcers)[1]
    blocked = set().union(*(t.blocked for t in mem.pyramid[0].flat))
    assert sorted(p for p in blocked if p[0] != p[1]) == [((3, 5), (5, 9)), ((11, 9), (15, 11)), ((11, 17), (15, 15))]
    # each refutation is real on this board
    for c in mem.refuted:
        _forced, final = simulate_forced(states, board.shape, c, return_states=True)
        assert find_holes(final, board.shape), c


def _fairy_board():
    """The board of Figure 1 with (9,13), (8,15), (9,15) blocked by a fairy and
    the seats that makes filled: (8,14), (10,14)."""
    from originalMaps import fill_open_seats
    raw, _filled = completable_swept_map(7, 3, 1)
    board = state_only(raw)
    for c in ((9, 13), (8, 15), (9, 15)):
        board[c].state = StateEnum.blocked
    fill_open_seats(board)
    return board


def _pixel_for(states, chain, y, source):
    """The pixel y is the last square for, preferring one whose blockers from
    the chain are among the step's source cells. Returns (pixel, why)."""
    found = []
    for p in (y[0] - 1, y[0]):
        for q in (y[1] - 1, y[1]):
            corners = [k for k in ((p, q), (p, q + 1), (p + 1, q), (p + 1, q + 1)) if k != y]
            if any(states[k] == StateEnum.chosen or k in chain for k in corners):
                continue
            why = {}
            for k in corners:
                by = [c for c in sorted(chain) if abs(c[0] - k[0]) == 1 and abs(c[1] - k[1]) == 1]
                by = [c for c in by if c in source] or by
                if by:
                    why[k] = by[0]
                elif states[k] == StateEnum.blocked:
                    why[k] = "already"
            if len(why) == 3:
                found.append(((p + 1, q + 1), why))
    found.sort(key=lambda f: not all(b == "already" or b in source for b in f[1].values()))
    return found[0] if found else None


def _steps_page(board, z, steps, crop_rows, crop_cols, name, title, note):
    """Writes a step page for a derivation from _derive; the texts are
    generated from the data (sources, pixels, blockers). Returns the pixels."""
    code = {StateEnum.free: 0, StateEnum.chosen: 1, StateEnum.blocked: 2}
    states = {idx: board[idx].state for idx in np.ndindex(board.shape)}
    fmt = lambda p: f"({p[0]},{p[1]})"
    data_steps, chain, pixels = [], set(), {}
    for k, (layer, pairs) in enumerate(steps):
        sentences, links, px_list = [], [], []
        for y, (kind, src) in sorted(layer.items()):
            if kind == "candidate":
                sentences.append(f"{fmt(y)} is the candidate Z.")
                continue
            source = {src} if kind == "single" else set(src)
            px, why = _pixel_for(states, chain, y, source)
            pixels[y] = px
            px_list.append([list(px), list(y)])
            how = (f"single link from {fmt(src)}" if kind == "single"
                   else "n-ary: " + " and ".join(fmt(m) for m in src) + " together")
            parts = [f"{fmt(c)} forbidden already" if b == "already" else f"{fmt(b)} forbids {fmt(c)}"
                     for c, b in sorted(why.items())]
            sentences.append(f"{fmt(y)} - {how}. Pixel {fmt(px)} has only {fmt(y)} left: " + ", ".join(parts) + ".")
            if kind == "single":
                links.append([list(src), list(y), "single"])
            else:
                links += [[list(m), list(y), "nary"] for m in src]
        chain |= set(layer)
        hole = None
        if pairs:
            a, b = sorted(pairs)[0]
            hole = list(pixels.get(a) or pixels.get(b))
            sentences.append("First contradiction: " + ", ".join(f"{fmt(x)} and {fmt(w)}" for x, w in sorted(pairs))
                             + " block each other. Whichever is placed, the other's pixel is left with no square "
                             f"- e.g. pixel {fmt(hole)}. Z can never be chosen.")
        data_steps.append({"title": f"Step {k}", "text": " ".join(sentences),
                           "chain": [list(x) for x in sorted(chain)], "new": [list(y) for y in sorted(layer)],
                           "links": links, "pixels": px_list,
                           "pairs": [[list(x), list(w)] for x, w in sorted(pairs)], "hole": hole})
    out = os.path.join(HTML_DIR, "blocking")
    os.makedirs(out, exist_ok=True)
    render_refutation_steps_html(
        os.path.join(out, name), title, note,
        {"states": [[code[board[r, c].state] for c in range(board.shape[1])] for r in range(board.shape[0])],
         "rows": crop_rows, "cols": crop_cols, "candidate": list(z), "steps": data_steps})
    return pixels


FAIRY_NOTE = ("Swept map seed 1 with its open seats filled, superlattice placement tiles (Figure 1 of "
              "docs/block_explicit); a fairy has blocked (9,13), (8,15) and (9,15), and the seat rule has placed "
              "(8,14) and (10,14). Each step: the map of squares (left) and real space (right).")


def test_fairy_board_step_pages(monkeypatch):
    """Step pages for the two refutations on the fairy board: (9,11), now by
    single links in one step, and (5,11), new, through n-ary facts."""
    board = _fairy_board()
    mem, snap = _snapshot_at_refutation(monkeypatch, board, Z)
    steps = _derive(snap["forcers"], snap["nary"], Z)
    assert [dict(layer) for layer, _p in steps] == [
        {Z: ("candidate", None)},
        {(10, 13): ("single", Z), (11, 12): ("single", Z)}]
    px = _steps_page(board, Z, steps, [5, 13], [8, 18], "fairy_9_11_steps.html",
                     "Fairy board: refutation of (9,11)", FAIRY_NOTE)
    assert px == {(10, 13): (10, 13), (11, 12): (11, 12)}

    mem, snap = _snapshot_at_refutation(monkeypatch, board, (5, 11))
    steps = _derive(snap["forcers"], snap["nary"], (5, 11))
    kinds = [{y: kind for y, (kind, _s) in layer.items()} for layer, _p in steps]
    assert kinds == [{(5, 11): "candidate"},
                     {(3, 12): "single", (6, 13): "single"},
                     {(2, 14): "single", (5, 13): "nary"},
                     {(3, 14): "nary", (6, 15): "single"},
                     {(2, 16): "single", (4, 14): "nary", (4, 16): "single", (8, 16): "single"}]
    assert steps[-1][1] == {((4, 14), (5, 13))}
    _steps_page(board, (5, 11), steps, [1, 9], [9, 18], "fairy_5_11_steps.html",
                "Fairy board: refutation of (5,11)", FAIRY_NOTE)


# --- fairy, seats, fairy blocks (9,11), seats (2026-11-21) ----------------------------

def test_fairy_then_block_explicit_9_11(monkeypatch):
    """Ivo: "We use the initial map of Figure 1 bottom. First the fairy
    blocks the said three squares. Then you fill seats. Then the fairy
    blocks (9,11), then you fill seats." Blocking (9,11) is what the
    block-explicit rule does with it - it is refuted on the fairy board.
    1. fairy: (9,13), (8,15), (9,15) blocked - no hole;
    2. seats: (8,14) (pixel (8,15)), (10,14) (pixel (10,15)); they forbid
       (7,13) and the candidate (11,15) - no hole;
    3. fairy: (9,11) blocked - no hole;
    4. seats: (10,12) (pixel (10,12): (9,12), (10,11) forbidden already,
       now (9,11) as well) - its diagonal neighbours are all blocked
       already; no hole;
    5. one pass: only (5,11) is refuted (through n-ary facts, as on the
       fairy board); the three blocking pairs stay."""
    from originalMaps import fill_open_seats
    raw, _filled = completable_swept_map(7, 3, 1)
    board = state_only(raw)
    code = {StateEnum.free: 0, StateEnum.chosen: 1, StateEnum.blocked: 2}
    snap = lambda: [[code[board[r, c].state] for c in range(board.shape[1])] for r in range(board.shape[0])]
    states = lambda: {idx: board[idx].state for idx in np.ndindex(board.shape)}
    frames = [snap()]

    for c in ((9, 13), (8, 15), (9, 15)):
        board[c].state = StateEnum.blocked
    assert find_holes(states(), board.shape) == []
    frames.append(snap())
    before = states()
    seats1 = fill_open_seats(board)
    assert seats1 == [(8, 14), (10, 14)] and find_holes(states(), board.shape) == []
    px1 = {x: _pixel_for(before, set(), x, set())[0] for x in seats1}
    assert px1 == {(8, 14): (8, 15), (10, 14): (10, 15)}
    frames.append(snap())

    assert board[Z].state == StateEnum.free
    board[Z].state = StateEnum.blocked
    assert find_holes(states(), board.shape) == []
    frames.append(snap())
    before = states()
    seats2 = fill_open_seats(board)
    assert seats2 == [(10, 12)] and find_holes(states(), board.shape) == []
    px2 = {x: _pixel_for(before, set(), x, set())[0] for x in seats2}
    assert px2 == {(10, 12): (10, 12)}
    frames.append(snap())

    Pyramid.set_placement_tiles(superlattice_tiles(7, 7, (1, 1)), 3, 0)
    mem = DeviceMemory(state_only(board), 3)
    Pyramid.onepass(mem)
    assert mem.refuted == {(5, 11)} and (5, 11) in mem.nary_refuted
    pairs = sorted(p for p in set().union(*(t.blocked for t in mem.pyramid[0].flat)) if p[0] != p[1])
    assert pairs == [((3, 5), (5, 9)), ((11, 9), (15, 11)), ((11, 17), (15, 15))]

    L = lambda cells: [list(x) for x in cells]
    steps = [
        {"title": "Step 0: the board of Figure 1", "states": frames[0],
         "text": "Swept map seed 1 with its open seats filled. One pass refutes (9,11), (9,15) and (11,15).",
         "chain": [], "new": [], "links": [], "pixels": [], "pairs": [], "hole": None},
        {"title": "Step 1: the fairy blocks (9,13), (8,15), (9,15)", "states": frames[1],
         "text": "Three cells blocked with no chosen cell behind them. No pixel is left without a square.",
         "chain": [], "new": L([(9, 13), (8, 15), (9, 15)]), "links": [], "pixels": [], "pairs": [], "hole": None},
        {"title": "Step 2: fill seats", "states": frames[2],
         "text": "Pixel (8,15) has only (8,14) left, pixel (10,15) only (10,14): both are placed. (8,14) forbids "
                 "(7,13); (10,14) forbids (11,15), a candidate. No hole.",
         "chain": [], "new": L(seats1), "links": [], "pixels": [[list(px1[x]), list(x)] for x in seats1],
         "pairs": [], "hole": None},
        {"title": "Step 3: the fairy blocks (9,11)", "states": frames[3],
         "text": "(9,11) is refuted on this board (it forces (10,13) and (11,12), which block each other), so "
                 "blocking it is what the block-explicit rule would do. No hole.",
         "chain": [], "new": L([Z]), "links": [], "pixels": [], "pairs": [], "hole": None},
        {"title": "Step 4: fill seats", "states": frames[4],
         "text": "Pixel (10,12) has only (10,12) left - (9,12) and (10,11) were forbidden already, now (9,11) "
                 "as well. (10,12) is placed; its diagonal neighbours are blocked already. No hole. One pass on "
                 "this board refutes only (5,11) (through n-ary facts); the blocking pairs (3,5)/(5,9), "
                 "(11,9)/(15,11) and (11,17)/(15,15) stay.",
         "chain": [], "new": L(seats2), "links": [], "pixels": [[list(px2[x]), list(x)] for x in seats2],
         "pairs": [], "hole": None},
    ]
    out = os.path.join(HTML_DIR, "blocking")
    os.makedirs(out, exist_ok=True)
    render_refutation_steps_html(
        os.path.join(out, "fairy_sequence_steps.html"), "Fairy, seats, (9,11) blocked, seats",
        "The board of Figure 1 (docs/block_explicit): a fairy blocks (9,13), (8,15) and (9,15), the seats are "
        "filled, the fairy blocks (9,11), the seats are filled again. Each step: the map of squares (left) and "
        "real space (right); Z marks (9,11).",
        {"states": frames[0], "rows": [5, 13], "cols": [8, 18], "candidate": list(Z), "steps": steps})
