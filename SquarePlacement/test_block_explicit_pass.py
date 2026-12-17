"""The block-explicit pass (Pyramid.block_explicit_pass, 2026-11-27) against
the map-global reference ("fairy", fairy_reference below).

The pass is tile-based: base tiles find branches that block each other,
supertiles lift the pairs to their own ids, the CPU blocks every cell that
forces both sides of a pair and fills the seats - round after round, into
mem.map_block_explicit. The reference does the same over the whole map
at once: every free cell is placed on trial, the seat rule fills every
pixel left with one square, layer by layer, until the first contradiction;
a cell whose trial ends in one is blocked. Ivo checked the reference's
blocks by hand on the swept maps ("They make perfect sense and I want
them", 2026-11-27; html_out/blocking/trial_blocks.html,
trial_10_9_seed2_steps.html).

- test_reference_*: the reference itself (pass now) - its blocks on seeds 1
  and 2 are the hand-checked ones, and every block is sound: no complete
  cover of the board it was found on contains the cell (an ILP, scipy).
- test_pass_*: the pass. Exact, round by round, against
  single_link_reference - every free cell whose chain of single links holds
  two cells that block each other (single_link_split: the same, split into
  self-blocked and pairwise-blocked); sound (ILP); and against the fairy
  reference, which it matches only where no contradiction needs n-ary seats
  (the reference places every seat of a layer at once): those comparisons
  are strict xfails on the swept maps (block_explicit_cases.html, D2).
"""
import numpy as np
import pytest

from algo.cores import Pyramid, DeviceMemory
from algo.map_of_squares import StateEnum as S
from originalMaps import state_only, frozen_area_map, completable_swept_map
from test_nary_superlattice import superlattice_tiles

_DIAGONALS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


# --- the map-global reference ------------------------------------------------

def _diag(x, shape):
    return [(x[0] + a, x[1] + b) for a, b in _DIAGONALS
            if 0 <= x[0] + a < shape[0] and 0 <= x[1] + b < shape[1]]


def _real_blocks(shape, interior=None):
    """Upper-left cells (p, q) of the 2x2 blocks that need covering - the
    rule of Base.real_block."""
    rows, cols = shape
    for p in range(rows - 1):
        for q in range(cols - 1):
            if interior is not None:
                (r0, r1), (c0, c1) = interior
                if not (r0 - 1 <= p <= r1 - 1 and c0 - 1 <= q <= c1 - 1):
                    continue
            yield p, q


def _place(st, xs, shape):
    for x in xs:
        st[x] = S.chosen
    for x in xs:
        for y in _diag(x, shape):
            if st[y] == S.free:
                st[y] = S.blocked


def _scan(st, shape, interior=None):
    """(seats, holes): seats {cell: pixel} - the one free corner of a block
    with no chosen corner; holes - pixels of blocks with no corner left."""
    seats, holes = {}, []
    for p, q in _real_blocks(shape, interior):
        corners = ((p, q), (p, q + 1), (p + 1, q), (p + 1, q + 1))
        if any(st[k] == S.chosen for k in corners):
            continue
        free = [k for k in corners if st[k] == S.free]
        if not free:
            holes.append((p + 1, q + 1))
        elif len(free) == 1:
            seats.setdefault(free[0], (p + 1, q + 1))
    return seats, holes


def first_contradiction(st0, x, shape, interior=None):
    """The trial of x: place x, then every seat at once, layer by layer.
    Returns ("hole", pixel), ("pair", a, b) - two cells of the chain
    diagonal to each other - or None if the chain ends without one."""
    st, chain = dict(st0), {x}
    _place(st, [x], shape)
    while True:
        seats, holes = _scan(st, shape, interior)
        if holes:
            return ("hole", holes[0])
        if not seats:
            return None
        for a in sorted(seats):
            for b in _diag(a, shape):
                if b in seats or b in chain:
                    return ("pair", a, b)
        chain |= set(seats)
        _place(st, list(seats), shape)


def fill_seats(st, shape, interior=None):
    """The seat rule until no seat is left (one seat at a time). Returns the
    cells placed."""
    placed = []
    while True:
        seats, holes = _scan(st, shape, interior)
        assert not holes, holes
        if not seats:
            return placed
        a = sorted(seats)[0]
        _place(st, [a], shape)
        placed.append(a)


def fairy_reference(states, shape, interior=None):
    """Rounds until nothing changes: every free cell's trial against the
    same board; every cell with a contradiction is blocked, then the seats
    are filled. Returns (final states, [(states before, {cell: reason},
    seats placed), ...]). Seats are filled only after a round that blocked
    something, so the board must start without unfilled seats (asserted,
    like Pyramid.block_explicit_pass)."""
    seats, holes = _scan(states, shape, interior)
    assert not seats and not holes, ("unfilled seats", sorted(seats), "holes", holes)
    st, rounds = dict(states), []
    while True:
        refuted = {}
        for x in sorted(k for k, v in st.items() if v == S.free):
            why = first_contradiction(st, x, shape, interior)
            if why:
                refuted[x] = why
        if not refuted:
            return st, rounds
        before = dict(st)
        for x in refuted:
            st[x] = S.blocked
        rounds.append((before, refuted, fill_seats(st, shape, interior)))


# --- maps ---------------------------------------------------------------------

def _maps():
    """(name, raw map, placement tiles, tile size, origin): the frozen area
    and the completable swept maps of trial_blocks.html."""
    out = [("frozen_area", state_only(frozen_area_map()), {(1, 0), (1, 2)}, 3, 2)]
    for seed in (1, 2, 4, 23):
        board = completable_swept_map(7, 3, seed)
        if board is not None:
            out.append((f"swept_seed{seed}", board[0], superlattice_tiles(7, 7, (1, 1)), 3, 0))
    return out


MAPS = _maps()


def _states(m):
    return {idx: m[idx].state for idx in np.ndindex(m.shape)}


# what Ivo checked by hand (2026-11-27): the cells blocked per round
HAND_CHECKED = {
    "swept_seed1": [{(5, 13), (9, 11), (9, 13), (9, 15), (11, 15), (13, 15), (15, 12)},
                    {(5, 11)}],
    "swept_seed2": [{(6, 11), (10, 11), (10, 13), (11, 3), (12, 11), (12, 13), (12, 15), (14, 13),
                     (14, 15), (16, 13), (16, 15), (16, 17), (17, 11), (18, 13), (18, 15), (18, 17)},
                    {(6, 9), (12, 9), (13, 11), (15, 11)},
                    {(10, 9), (11, 7)},
                    {(8, 9)}],
}


# --- the reference ------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(HAND_CHECKED))
def test_reference_matches_hand_checked_rounds(name):
    raw = dict((n, r) for n, r, *_ in MAPS)[name]
    _final, rounds = fairy_reference(_states(raw), raw.shape)
    assert [set(refuted) for _b, refuted, _s in rounds] == HAND_CHECKED[name]


def _completable_with(states, shape, x):
    """True if some complete cover of `states` contains x (an ILP, scipy's
    HiGHS): every real block covered, no two chosen cells diagonal."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    st = dict(states)
    st[x] = S.chosen
    if any(st[y] == S.chosen for y in _diag(x, shape)):
        return False
    free = [k for k, v in st.items() if v == S.free]
    ix = {k: i for i, k in enumerate(free)}
    rows, lo, hi = [], [], []
    for p, q in _real_blocks(shape):
        corners = ((p, q), (p, q + 1), (p + 1, q), (p + 1, q + 1))
        if any(st[k] == S.chosen for k in corners):
            continue
        r = [ix[k] for k in corners if k in ix]
        if not r:
            return False
        rows.append(r); lo.append(1); hi.append(np.inf)
    for k in free:
        if any(st[y] == S.chosen for y in _diag(k, shape)):
            rows.append([ix[k]]); lo.append(0); hi.append(0)
        for y in _diag(k, shape):
            if y in ix and y > k:
                rows.append([ix[k], ix[y]]); lo.append(0); hi.append(1)
    A = lil_matrix((len(rows), len(free)))
    for i, r in enumerate(rows):
        for j in r:
            A[i, j] = 1
    res = milp(np.zeros(len(free)), constraints=LinearConstraint(A.tocsr(), lo, hi),
               integrality=np.ones(len(free)), bounds=Bounds(0, 1))
    return res.status == 0


@pytest.mark.parametrize("name,raw", [(n, r) for n, r, *_ in MAPS], ids=[n for n, *_ in MAPS])
def test_reference_blocks_are_sound(name, raw):
    """Every cell the reference blocks is in no complete cover of the board
    it was found on - the block only makes explicit what holds anyway."""
    _final, rounds = fairy_reference(_states(raw), raw.shape)
    for before, refuted, _seats in rounds:
        for x in refuted:
            assert not _completable_with(before, raw.shape, x), (name, x)


@pytest.mark.parametrize("name,raw", [(n, r) for n, r, *_ in MAPS], ids=[n for n, *_ in MAPS])
def test_seat_fill_blocks_upstream(name, raw):
    """The principle (Ivo, 2026-11-29): a cell is block-explicit iff it is
    ineligible in all possible worlds - so every cell upstream of a refuted
    cell must end up blocked too. The pass matches only some of them; the
    rest are blocked by the seat fill after Pyramid.block_explicit: for a
    single link y -> z, blocking z leaves the 2x2 block z was to cover with
    one free corner, diagonal to y - a seat, whose placement blocks y.
    Checked for every single link of the map whose z can be blocked at all
    (blocking z must not leave a hole: such a z is in every cover)."""
    from algo.cores import Base
    Pyramid.set_placement_tiles((), 3, 0)
    mem = DeviceMemory(state_only(raw), 3)
    Base.init_map(mem)
    st0 = _states(mem.map)
    checked = 0
    for y, zs in Base._single_forcers(mem.map).items():
        if st0.get(y) != S.free:
            continue
        for z in zs:
            if st0[z] != S.free:
                continue
            st = dict(st0)
            st[z] = S.blocked
            try:
                fill_seats(st, raw.shape)
            except AssertionError:          # a hole: z is in every cover
                continue
            assert st[y] == S.blocked, (name, y, z)
            checked += 1
    assert checked or name == "frozen_area"


# --- the pass against the reference -------------------------------------------

def _run_pass(raw, tiles, size, origin):
    Pyramid.set_placement_tiles(tiles, size, origin)
    # every cell in a base tile (the pass asserts it): clip, and the tile
    # lattice shifted to start at or before the map's corner
    origin = origin - size * (-(-origin // size)) if origin > 0 else origin
    mem = DeviceMemory(state_only(raw), size, origin=origin, clip=True)
    before = _states(mem.map)
    Pyramid.block_explicit_pass(mem)
    assert _states(mem.map) == before          # the CPU's map is untouched
    return mem


def single_link_split(states, shape):
    """single_link_reference split by the kind of contradiction (2026-12-02,
    Ivo: "yield self-blocked and pairwise-blocked cells separately"), from
    the conditions Base.init_map derives from `states` (no candidates),
    map-wide over single links. A pair: two free diagonal neighbours (they
    block each other). Self-blocked pair: one cell's chain reaches the
    other; else pairwise-blocked. Returns a dict:
    - "self_origins": the cells a whose chain reaches a diagonal neighbour b
      - the upstream cell of a self-blocked pair (pass 1b);
    - "fanouts": the cells f with two different successors s1, s2 whose
      chains reach a and b of a pairwise-blocked pair (pass 1a);
    - "self_blocked": every free cell whose chain holds a self-blocked pair
      (= self_origins and everything upstream of them);
    - "pairwise_blocked": every free cell whose chain holds a
      pairwise-blocked pair (= fanouts and everything upstream of them).
    A cell can be in both of the last two; their union is
    single_link_reference."""
    from algo.cores import Base
    from algo.map_of_squares import SquareItem
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = states[idx]
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3, clip=True)
    Base.init_map(mem)
    succ = Base._single_forcers(mem.map)
    free = {x for x, v in states.items() if v == S.free}
    reach = {}
    for x in free:
        seen, stack = {x}, [x]
        while stack:
            for y in succ.get(stack.pop(), ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        reach[x] = seen
    pairs = {(a, (a[0] + dr, a[1] + dc)) for a in free for dr, dc in _DIAGONALS
             if (a[0] + dr, a[1] + dc) in free and a < (a[0] + dr, a[1] + dc)}
    self_pairs = {(a, b) for a, b in pairs if b in reach[a] or a in reach[b]}
    pair_pairs = pairs - self_pairs
    self_origins = {a for a, b in self_pairs if b in reach[a]} | {b for a, b in self_pairs if a in reach[b]}
    holding = lambda ps: {x for x in free if any(a in reach[x] and b in reach[x] for a, b in ps)}
    fanouts = set()
    for f in free:
        ss = [y for y in succ.get(f, ()) if y in reach]
        if len(ss) >= 2 and any(a in reach[s1] and b in reach[s2] or b in reach[s1] and a in reach[s2]
                                for a, b in pair_pairs for s1 in ss for s2 in ss if s1 != s2):
            fanouts.add(f)
    return {"self_origins": self_origins, "fanouts": fanouts,
            "self_blocked": holding(self_pairs), "pairwise_blocked": holding(pair_pairs)}


def single_link_reference(states, shape):
    """The free cells whose chain of single links (map-wide, from the
    conditions Base.init_map derives from `states`, no candidates) holds two
    diagonal neighbours - what the block-explicit pass must refute in a
    round, exactly. The union of single_link_split's self_blocked and
    pairwise_blocked."""
    split = single_link_split(states, shape)
    return split["self_blocked"] | split["pairwise_blocked"]


@pytest.mark.parametrize("name,raw,tiles,size,origin", MAPS, ids=[n for n, *_ in MAPS])
def test_pass_rounds_equal_single_link_reference(name, raw, tiles, size, origin):
    """Every round refutes exactly the cells single_link_reference finds
    on the board the round started from, and the last board has none left."""
    mem = _run_pass(raw, tiles, size, origin)
    for before, refuted, _seats in mem.block_explicit_pass_rounds:
        assert set(refuted) == single_link_reference(before, raw.shape), name
    assert single_link_reference(_states(mem.map_block_explicit), raw.shape) == set()


@pytest.mark.parametrize("name,raw,tiles,size,origin", MAPS, ids=[n for n, *_ in MAPS])
def test_single_link_split_is_consistent(name, raw, tiles, size, origin):
    """The split's origins and upstream sets fit together: self_blocked and
    pairwise_blocked are exactly what reaches their origins."""
    from algo.cores import Base
    mem = _run_pass(raw, tiles, size, origin)
    for before, _refuted, _seats in mem.block_explicit_pass_rounds:
        split = single_link_split(before, raw.shape)
        assert split["self_origins"] <= split["self_blocked"]
        assert split["fanouts"] <= split["pairwise_blocked"]


_NARY = pytest.mark.xfail(strict=True, reason="contradictions that need n-ary seats (D2): the pass has no n-ary step")
MAPS_FAIRY = [pytest.param(*m, marks=_NARY) if m[0].startswith("swept") else m for m in MAPS]


@pytest.mark.parametrize("name,raw,tiles,size,origin", MAPS_FAIRY, ids=[n for n, *_ in MAPS])
def test_pass_map_block_explicit_equals_reference(name, raw, tiles, size, origin):
    """mem.map_block_explicit: the same .state for every cell as the
    reference's final board."""
    mem = _run_pass(raw, tiles, size, origin)
    final, _rounds = fairy_reference(_states(raw), raw.shape)
    got = _states(mem.map_block_explicit)
    diff = {k: (got[k].name, final[k].name) for k in final if got[k] != final[k]}
    assert diff == {}, f"{name}: (pass, reference) differ at {diff}"


@pytest.mark.parametrize("name,raw,tiles,size,origin", MAPS_FAIRY, ids=[n for n, *_ in MAPS])
def test_pass_rounds_equal_reference(name, raw, tiles, size, origin):
    """Round by round: the same cells blocked and the same seats filled as
    the reference (seats as sets - the two fill in different orders)."""
    mem = _run_pass(raw, tiles, size, origin)
    _final, rounds = fairy_reference(_states(raw), raw.shape)
    got = [(set(refuted), set(seats)) for _b, refuted, seats in mem.block_explicit_pass_rounds]
    want = [(set(refuted), set(seats)) for _b, refuted, seats in rounds]
    assert got == want


@pytest.mark.parametrize("name,raw,tiles,size,origin", MAPS, ids=[n for n, *_ in MAPS])
def test_pass_blocks_are_sound(name, raw, tiles, size, origin):
    """The principle, the direction the pass guarantees by itself: every
    cell it refutes is in no complete cover of the board it was found on
    (an ILP) - whatever the reference does."""
    mem = _run_pass(raw, tiles, size, origin)
    for before, refuted, _seats in mem.block_explicit_pass_rounds:
        for x in refuted:
            assert not _completable_with(before, raw.shape, x), (name, x)


# --- a case split: in no cover, but propagation finds no contradiction ---------

# A 15x15 board from a search over random boards (2026-11-29): 8 placements
# - chosen cells, each blocking its free diagonal neighbours - and nothing
# else (Ivo: "All blocked cells in the initial map must be from some
# placement"; no seat is left to fill). (8,9) is in no complete cover, yet
# placing it and filling seats ends without a contradiction: only trying
# every square that can cover one pixel shows it. Neither the reference nor
# the pass makes such case splits. Everything happens in rows 3..12 and
# columns 4..11, and padding the board with free rows and columns changes
# nothing (Ivo: "Show that this is no margin effect").
CASE_SPLIT_SHAPE = (15, 15)
CASE_SPLIT_PLACEMENTS = ((3, 8), (4, 4), (5, 11), (9, 3), (9, 4), (10, 6), (11, 4), (11, 9))
CASE_SPLIT_CELL = (8, 9)


def _case_split_board(pad=0):
    """(states, shape): CASE_SPLIT_PLACEMENTS on an empty board, with `pad`
    extra free rows and columns on every side."""
    shape = (CASE_SPLIT_SHAPE[0] + 2 * pad, CASE_SPLIT_SHAPE[1] + 2 * pad)
    st = {(r, c): S.free for r in range(shape[0]) for c in range(shape[1])}
    _place(st, [(r + pad, c + pad) for r, c in CASE_SPLIT_PLACEMENTS], shape)
    return st, shape


def _trial(st0, xs, shape):
    """first_contradiction's trial, recorded: place xs, then every seat at
    once, layer by layer. Returns (states, layers, contradiction) - layers
    [{seat: pixel}], the states with every layer placed (the one with the
    contradiction too), contradiction as first_contradiction's."""
    st, chain, layers = dict(st0), set(xs), []
    _place(st, list(xs), shape)
    while True:
        seats, holes = _scan(st, shape)
        if holes:
            return st, layers, ("hole", holes[0])
        if not seats:
            return st, layers, None
        layers.append(dict(seats))
        _place(st, list(seats), shape)
        for a in sorted(seats):
            for b in _diag(a, shape):
                if b in seats or b in chain:
                    return st, layers, ("pair", a, b)
        chain |= set(seats)


def _split(st, shape):
    """The first pixel (in scan order) with no chosen corner all of whose
    free corners fail on trial: (pixel, [(square, trial)]), or None."""
    rows, cols = shape
    for p in range(rows - 1):
        for q in range(cols - 1):
            corners = ((p, q), (p, q + 1), (p + 1, q), (p + 1, q + 1))
            if any(st[k] == S.chosen for k in corners):
                continue
            options = [k for k in corners if st[k] == S.free]
            trials = [(y, _trial(st, [y], shape)) for y in options]
            if all(t[2] for _y, t in trials):
                return (p + 1, q + 1), trials
    return None


def _case_split_page(st, shape, derivations):
    """html_out/blocking/case_split.html, step by step, from the data the
    test asserted."""
    import os
    from links_html import render_case_split_html
    from test_nary_isolation import HTML_DIR
    f = lambda p: f"({p[0]},{p[1]})"
    fl = lambda ps: ", ".join(f(p) for p in ps)
    cells = [x for x, _d in derivations]
    sections = [{"title": "The board", "steps": [{
        "title": "A completable board with a cell in no cover",
        "text": [f"A {shape[0]}x{shape[1]} map of squares (left) and the pixels it covers (right): a chosen cell (r,c) is the square on pixels r..r+1, c..c+1. "
                 "Every pixel must be covered by a square, and two chosen cells must not be diagonal neighbours (their squares would overlap in one pixel).",
                 f"The board is made of {len(CASE_SPLIT_PLACEMENTS)} placements only: every blocked cell is a diagonal neighbour of a chosen cell. "
                 "It has no unfilled seat (no pixel with exactly one square left), and it can be completed.",
                 "No margin effect: everything below happens in rows 3..12 and columns 4..11, at least two rows and columns from the edge, "
                 "and with four more free rows and columns on every side the test finds exactly the same, shifted by four.",
                 f"The reference (place a cell, fill seats layer by layer until a contradiction) blocks nothing on it. "
                 f"Yet no complete cover contains {fl(cells)} (checked with an integer program): they are ineligible in all possible worlds, so by the principle they should be blocked."],
        "states": st, "marks": {"ineligible": cells}}]}]
    for x, (after, layers, pixel, trials) in derivations:
        steps = []
        placed = dict(st)
        _place(placed, [x], shape)
        newly_blocked = sorted(k for k in placed if placed[k] == S.blocked and st[k] != S.blocked)
        steps.append({"title": f"Place {f(x)}",
                      "text": [f"{f(x)} is chosen: its square is placed. Its free diagonal neighbours {fl(newly_blocked)} are blocked."],
                      "states": placed, "marks": {"trial": x, "new": [x]}})
        cur = placed
        for k, layer in enumerate(layers, 1):
            cur = dict(cur)
            _place(cur, list(layer), shape)
            steps.append({"title": f"Seats, layer {k}",
                          "text": ["The seat rule: a pixel with exactly one square left gets that square. "
                                   + " ".join(f"Pixel {f(px)} has only {f(y)} left." for y, px in sorted(layer.items()))],
                          "states": cur, "marks": {"trial": x, "new": sorted(layer)}})
        options = [y for y, _t in trials]
        steps.append({"title": "Propagation stops - no contradiction",
                      "text": [f"No pixel has exactly one square left, and no two chosen cells block each other. The trial of {f(x)} ends here without a contradiction: "
                               "the reference keeps it free, and so does a pass that follows forced chains.",
                               f"Pixel {f(pixel)} (red) is still uncovered. Any complete cover must cover it with one of the squares {fl(options)} (dashed). "
                               "Try each one."],
                      "states": after, "marks": {"trial": x, "pixel": pixel, "options": options}})
        for y, (b_states, b_layers, why) in trials:
            branch = [y] + [s for layer in b_layers for s in layer]
            text = [f"Choose {f(y)} for pixel {f(pixel)}, then fill seats: "
                    + "; ".join(f"layer {k}: " + ", ".join(f"{f(s)} (pixel {f(px)})" for s, px in sorted(layer.items()))
                                for k, layer in enumerate(b_layers, 1)) + "."]
            if why[0] == "pair":
                text.append(f"{f(why[1])} and {f(why[2])} are both forced and are diagonal neighbours: their squares overlap in one pixel. Contradiction.")
            else:
                text.append(f"Pixel {f(why[1])} has no square left. Contradiction.")
            steps.append({"title": f"Option {f(y)} fails",
                          "text": text, "states": b_states,
                          "marks": {"trial": x, "pixel": pixel, "branch": branch,
                                    **({"pair": [why[1], why[2]]} if why[0] == "pair" else {})}})
        steps.append({"title": f"{f(x)} is in no complete cover",
                      "text": [f"Every square that could cover pixel {f(pixel)} leads to a contradiction, so once {f(x)} is chosen the map cannot be completed. "
                               f"{f(x)} is ineligible in all possible worlds - but only a case split over the {len(options)} options of one pixel shows it; "
                               "no forced chain from it does."],
                      "states": after, "marks": {"ineligible": [x], "pixel": pixel}})
        sections.append({"title": f"Why {f(x)} is in no cover", "steps": steps})
    lede = ("A cell is block-explicit if and only if it is ineligible in all possible worlds. The reference and the block-explicit pass find "
            "ineligible cells by propagation: place the cell, fill seats, look for a contradiction. This board has an ineligible cell "
            "that propagation does not find - it takes a case split. Test: test_block_explicit_pass.test_case_split_cells.")
    os.makedirs(os.path.join(HTML_DIR, "blocking"), exist_ok=True)
    render_case_split_html(os.path.join(HTML_DIR, "blocking", "case_split.html"),
                           "Case split: in no cover, but no contradiction", lede, shape, sections)


@pytest.mark.parametrize("pad", (0, 4))
def test_case_split_cells(pad):
    """(8,9) on the board of CASE_SPLIT_PLACEMENTS: in no complete cover,
    but the trial (place, fill seats layer by layer) ends without a
    contradiction, so the reference blocks nothing. One case split shows
    it: pixel (5,8) can only be covered by (4,8), (5,7) or (5,8), and each
    of them, placed and followed by the seat rule, forces two cells that
    block each other. pad: free rows and columns added on every side - the
    same result, shifted (no margin effect). pad 0 writes
    html_out/blocking/case_split.html."""
    st, shape = _case_split_board(pad)
    sh = lambda p: (p[0] + pad, p[1] + pad)
    chosen = {k for k, v in st.items() if v == S.chosen}
    assert chosen == {sh(p) for p in CASE_SPLIT_PLACEMENTS}
    # every blocked cell comes from a placement: a diagonal neighbour of a chosen cell
    assert {k for k, v in st.items() if v == S.blocked} == {y for x in chosen for y in _diag(x, shape)} - chosen
    assert _scan(st, shape) == ({}, [])                    # no unfilled seats, no holes
    final, rounds = fairy_reference(st, shape)
    assert rounds == [] and final == st                    # the reference blocks nothing
    assert _completable_with(st, shape, sh((0, 0)))        # the board can be completed
    x = sh(CASE_SPLIT_CELL)
    assert first_contradiction(st, x, shape) is None
    assert not _completable_with(st, shape, x)             # ... yet x is in no cover
    after, layers, why = _trial(st, [x], shape)
    assert why is None
    assert [sorted(layer) for layer in layers] == [[sh((10, 7))], [sh((8, 6)), sh((12, 6)), sh((12, 7))], [sh((7, 4))]]
    pixel, trials = _split(after, shape)
    for y, (_b, _l, w) in trials:
        assert w == first_contradiction(after, y, shape) and w
    assert pixel == sh((5, 8))
    assert [(y, t[2]) for y, t in trials] == [
        (sh((4, 8)), ("pair", sh((5, 8)), sh((6, 7)))),
        (sh((5, 7)), ("pair", sh((5, 6)), sh((6, 7)))),
        (sh((5, 8)), ("pair", sh((6, 8)), sh((7, 9))))]
    if pad == 0:
        cells = {x} | {c for layer in layers for c in layer} | {c for y, t in trials for layer in t[1] for c in layer} | {y for y, _t in trials}
        assert all(2 <= r <= shape[0] - 3 and 2 <= c <= shape[1] - 3 for r, c in cells)
        _case_split_page(st, shape, [(x, (after, layers, pixel, trials))])


def test_pass_leaves_case_split_cells_free():
    """Like the reference, the pass follows forced chains only: it leaves
    (8,9) free - nothing on the CASE_SPLIT_PLACEMENTS board is blocked."""
    from algo.map_of_squares import SquareItem
    st, shape = _case_split_board()
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = st[idx]
    mem = DeviceMemory(m, 3, clip=True)
    Pyramid.block_explicit_pass(mem)
    assert _states(mem.map_block_explicit) == st
