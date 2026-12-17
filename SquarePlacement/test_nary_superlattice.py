"""N-ary link generation with placement tiles on the SUPERLATTICE (2026-11-13,
Ivo: "So far, we have used the supersuper lattice for placement tiles. Now
create a new subfolder and create new htmls using the superlattice. Then we
have several candidates placed simultaneously").

Supersuperlattice (originalMaps.placement_core_indices, all other
tests so far): placement tiles at (1+4I, 1+4J) - period 4 tiles, as the 16
colour codes of Quality/image_to_squares.tile_upper_left_indices(super=True).
Superlattice (here): period 2 tiles - one shift phase of the 4-colour sweep,
e.g. (1+2I, 1+2J). Placement tiles are then only one transit tile apart,
so candidates of different placement tiles - placed simultaneously in one
pass - meet in each other's conditions far more often.

Maps:
- the swept maps (build_swept_map, seeds 0/1/2), odd-odd phase: 9 placement
  tiles. The sweep that builds them places without any check and never
  fills the seats its placements create, so the open seats are filled first
  (fill_open_seats) - they are forced by the current state alone, before
  any candidate is chosen. A map left with a 2x2 block nothing can cover is
  discarded (Ivo, 2026-11-13: "the original placement without check is
  wrong. for now, just check for this and discard") - seed 0;
- the frozen area (origin 2, 3x3 tiles), even-even phase: tiles (0,0),
  (0,2), (2,0), (2,2) - the only phase with more than one tile there.

Each test runs one pass, checks the n-ary step reached its fixed point,
compares every candidate's claims with the board simulation, and writes
the map page and one page with a map per candidate of every placement tile
into html_out/superlattice/.
"""
import os

import numpy as np

from algo import cores
from algo.cores import DeviceMemory, Pyramid, Base, DUMMY
from links_html import (render_links_html, render_candidate_maps_html, candidate_schema, _contradiction,
                        render_open_seats_html, render_entries_html, candidate_entries)
from algo.map_of_squares import StateEnum
from algo.placement import superlattice_tiles   # moved to algo 2026-12-17; others import it from here
from originalMaps import (build_swept_map, completable_swept_map, fill_open_seats, find_holes, SWEPT_SEEDS,
                          DIAGONALS, state_only, frozen_area_map, simulate_forced)
from test_nary_isolation import HTML_DIR, _onepass_recording_entries, _check_entries, _nary_in_isolation

SUPER_DIR = os.path.join(HTML_DIR, "superlattice")


def _check_against_simulation(mem, states, shape):
    """Every free candidate: if its claims contain two cells that block each
    other, choosing it must really leave an uncoverable 2x2 block (a
    contradiction the suspension steps did not catch); otherwise its claims
    must equal the simulation exactly. Returns the contradictory
    candidates."""
    interior = getattr(mem, "interior", None)
    contradictory = []
    for c in np.ndindex(shape):
        if not (Pyramid.is_candidate(c) and mem.map[c].state == StateEnum.free):
            continue
        schema = candidate_schema(mem, c)
        claimed = {tuple(int(v) for v in k.split(",")) for k in schema["forced"]}
        forced, final = simulate_forced(states, shape, c, return_states=True, interior=interior)
        if _contradiction(schema):
            assert find_holes(final, shape, interior), c
            contradictory.append(c)
        else:
            assert claimed == forced, c
    return contradictory


def _run(raw, tiles, size, origin, monkeypatch, clip=False, interior=None):
    """One pass (clip, interior: see cores.DeviceMemory), checked: fixed point
    of the round trips, every candidate against the simulation."""
    Pyramid.set_placement_tiles(tiles, size, origin)
    states = {idx: raw[idx].state for idx in np.ndindex(raw.shape)}
    assert find_holes(states, raw.shape, interior) == []
    mem = DeviceMemory(state_only(raw), size, origin=origin, clip=clip, interior=interior)
    entries = _onepass_recording_entries(mem, monkeypatch)
    _check_entries(mem, entries)
    assert _nary_in_isolation(mem, entries) == []   # the round trips reached a fixed point
    # the pass is analysis only (2026-11-16): no .state changed. Every
    # candidate it reports refuted (mem.refuted, suspended in the pass) is
    # really impossible - choosing it leaves a hole
    assert {idx: mem.map[idx].state for idx in np.ndindex(raw.shape)} == states
    assert set(mem.refuted) == mem.suspended
    for c in mem.refuted:
        _forced, final = simulate_forced(states, raw.shape, c, return_states=True, interior=interior)
        assert find_holes(final, raw.shape, interior), c
    contradictory = _check_against_simulation(mem, states, raw.shape)
    return mem, entries, contradictory


def _write_pages(mem, entries, tiles, name, title, note):
    os.makedirs(SUPER_DIR, exist_ok=True)
    render_links_html(mem, os.path.join(SUPER_DIR, name + ".html"), title, entries, note)
    render_candidate_maps_html(mem, os.path.join(SUPER_DIR, name + "_candidates.html"),
                               title + ": every candidate", sorted(tiles),
                               note + " One map per free candidate of every placement tile - what it "
                               "forces on its own; its tile is outlined bold.")


def test_superlattice_swept_maps(monkeypatch):
    """The swept maps with the odd-odd superlattice phase as placement tiles
    (9 tiles), open seats filled first; uncompletable boards discarded."""
    discarded = []
    for seed in SWEPT_SEEDS:
        board = completable_swept_map(7, 3, seed)
        if board is None:
            discarded.append(seed)
            continue
        raw, filled = board
        tiles = superlattice_tiles(7, 7, (1, 1))
        mem, entries, contradictory = _run(raw, tiles, 3, 0, monkeypatch)
        assert len(tiles) == 9
        # suspended after the n-ary step (2026-11-13, Base.contradictory_after_nary)
        assert contradictory == []
        late = {1: {(9, 11)}, 2: set()}[seed]
        assert late <= mem.suspended
        _write_pages(mem, entries, tiles, f"swept_seed{seed}",
                     f"Swept map seed {seed}, superlattice placement tiles",
                     f"build_swept_map(n=7, M=3, seed={seed}), reduced to .state; its {len(filled)} open "
                     "seats filled first; placement tiles (1+2I, 1+2J) - 9 tiles, all candidates in one "
                     "pass; Base.init_map and one pass."
                     + (f" Suspended only after the n-ary step (their n-ary facts make them "
                        f"force two cells that block each other; the pass was rerun): "
                        f"{', '.join(map(str, sorted(late)))}." if late else ""))
    # seed 0: filling its open seats is a cascade of 18 seats in 10 rounds;
    # in round 8, seats (8,13) and (11,14) block (9,12) and (10,13), the
    # last free cells of the 2x2 block at (9,12) (test_swept_maps_open_seats_page)
    assert discarded == [0]


def test_superlattice_frozen_area(monkeypatch):
    """The frozen area with the even-even superlattice phase as placement
    tiles: (0,0), (0,2), (2,0), (2,2) - four placement tiles at once."""
    raw = state_only(frozen_area_map())
    assert fill_open_seats(raw) == []
    tiles = superlattice_tiles(3, 3, (0, 0))
    mem, entries, contradictory = _run(raw, tiles, 3, 2, monkeypatch)
    assert contradictory == []
    _write_pages(mem, entries, tiles, "frozen_area",
                 "Frozen area, superlattice placement tiles",
                 "test_sudden_appearance.test_frozen_area's board after round 2, reduced to .state; "
                 "placement tiles (0,0), (0,2), (2,0), (2,2) (origin 2) - four tiles, all candidates "
                 "in one pass; Base.init_map and one pass.")


def _grid(m):
    code = {StateEnum.free: 0, StateEnum.chosen: 1, StateEnum.blocked: 2}
    return [[code[m[r, k].state] for k in range(m.shape[1])] for r in range(m.shape[0])]


def test_swept_maps_open_seats_page():
    """The swept maps carry seats the sweep never filled (Ivo, 2026-11-13:
    "The swept maps had seats that were never filled. show it"): one page,
    per seed the board as build_swept_map leaves it with its open seats,
    and the board after filling them round by round - for seed 0 with the
    uncoverable 2x2 block at (9,12)."""
    maps = []
    for seed in SWEPT_SEEDS:
        m, N = build_swept_map(7, 3, seed=seed)
        raw = state_only(m)
        before = _grid(raw)
        log = []
        filled = fill_open_seats(raw, log)
        holes = find_holes({idx: raw[idx].state for idx in np.ndindex(raw.shape)}, raw.shape)
        assert len(log[0]) == {0: 4, 1: 9, 2: 6}[seed]          # open seats as given
        assert len(filled) == {0: 18, 1: 19, 2: 8}[seed]
        assert holes == ([(9, 12)] if seed == 0 else [])
        maps.append({"name": f"Swept map, seed {seed}", "rows": N, "cols": N, "tile_size": 3, "origin": 0,
                     "before": before, "after": _grid(raw), "rounds": log, "holes": holes})
    os.makedirs(SUPER_DIR, exist_ok=True)
    render_open_seats_html(os.path.join(SUPER_DIR, "swept_open_seats.html"), "Swept maps: unfilled seats",
                           maps, "build_swept_map(n=7, M=3, seed) places one cell per core in five phases "
                           "but never fills the seats those placements create - free cells whose 2x2 block "
                           "has its three other corners blocked, so they must be chosen. Left: the board as "
                           "built, its open seats and the blocked corners that make them seats. Right: the "
                           "board after choosing every seat (blocking its free diagonal neighbours) until "
                           "none is left; filling a seat can create new ones, so it runs in rounds. Red in "
                           "the round list: a cell of an uncoverable 2x2 block.")


# --- .blocked lists (2026-11-14) -------------------------------------------------------

def _conflict_when_both_chosen(states, shape, pair):
    """Choose both cells of pair (the second only if the first left it
    free), fill the seats to a fixed point: True if that fails - the second
    got blocked, or a 2x2 block is left that nothing can cover."""
    rows, cols = shape
    st = dict(states)

    def choose(x):
        st[x] = StateEnum.chosen
        for a, b in DIAGONALS:
            y = (x[0] + a, x[1] + b)
            if 0 <= y[0] < rows and 0 <= y[1] < cols and st[y] == StateEnum.free:
                st[y] = StateEnum.blocked

    def blocked(r, k):
        return 0 <= r < rows and 0 <= k < cols and st[(r, k)] == StateEnum.blocked

    for c in pair:
        if st[c] != StateEnum.free:
            return True
        choose(c)
    while True:
        seats = [x for x, v in st.items() if v == StateEnum.free and any(
            all(blocked(r, k) for r, k in ((x[0] + a, x[1]), (x[0], x[1] + b), (x[0] + a, x[1] + b)))
            for a, b in DIAGONALS)]
        if not seats:
            return bool(find_holes(st, shape))
        for x in seats:
            if st[x] == StateEnum.free:
                choose(x)


def _global_blocking_pairs(mem):
    """The blocking pairs from each free candidate's global closure over
    the map's single links (Base.test.global_closure), not from the
    pyramid."""
    m = mem.map
    cands = [c for c in np.ndindex(m.shape) if m[c].state == StateEnum.free and Pyramid.is_candidate(c)]
    forcers = Base._single_forcers(m)
    reach = {c: Base.test.global_closure(mem, c, forcers, single_only=True) | {c} for c in cands}

    def ptile(c):
        return ((c[0] - cores.PLACEMENT_ORIGIN) // cores.PLACEMENT_TILE_SIZE,
                (c[1] - cores.PLACEMENT_ORIGIN) // cores.PLACEMENT_TILE_SIZE)
    out = set()
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            if ptile(a) != ptile(b) and Base.blocking_pairs(reach[a], reach[b]):
                out.add((a, b) if a <= b else (b, a))
    return out


def _check_blocked(mem, states, shape, origin):
    """After a pass: the base tiles' .blocked lists against the simulation,
    the supertiles' as the union of their children's. Returns (pairs,
    self-blocking)."""
    base = set().union(*(t.blocked for t in mem.pyramid[0].flat))
    for level in range(1, len(mem.pyramid)):
        for core in mem.pyramid[level].flat:
            assert core.blocked == set().union(*(c.blocked for c in core.elements.flat))
    assert mem.pyramid[-1][0, 0].blocked == base
    pairs = {p for p in base if p[0] != p[1]}
    selfs = {p[0] for p in base if p[0] == p[1]}
    assert selfs == mem.suspended                  # self-blocking = suspended
    for pair in pairs:                             # every pair listed is a real conflict
        assert _conflict_when_both_chosen(states, shape, pair), pair
    # Completeness: since 2026-11-21 the pairs are read from the single-link
    # chains the pyramid delivered to the tiles (Base.blocked_level), so they
    # are complete relative to the single links -
    # test_blocking_pairs_come_from_the_pyramid. Conflicts that only facts
    # beyond single links reveal are not listed: that waits for the n-ary
    # step (postponed).
    return pairs, selfs


def test_blocked_lists(monkeypatch):
    """Ivo, 2026-11-14: "Its time to re-introduce keeping tab of blocking and
    self-blocking but we dont do unblocking yet. So each time we touch base
    and done everything else, fill the tile's .blocked list and also update
    the .blocked list of supertiles." (Pyramid.update_blocked, run when the
    round trips of a step reach their fixed point.) On the superlattice
    maps: every listed pair is a real conflict, the self-blocking entries
    are the suspended candidates, supertiles hold the union of their
    children's lists. (Completeness relative to single links:
    test_blocking_pairs_come_from_the_pyramid.)"""
    raw = state_only(frozen_area_map())
    tiles = superlattice_tiles(3, 3, (0, 0))
    mem, _entries, _c = _run(raw, tiles, 3, 2, monkeypatch)
    states = {idx: raw[idx].state for idx in np.ndindex(raw.shape)}
    pairs, selfs = _check_blocked(mem, states, raw.shape, 2)
    # 27 (30 until 2026-11-21: three more pairs only show through n-ary facts)
    assert len(pairs) == 27 and selfs == set()
    for seed, n_pairs in ((1, 4), (2, 0)):
        raw, _filled = completable_swept_map(7, 3, seed)
        mem, _entries, _c = _run(raw, superlattice_tiles(7, 7, (1, 1)), 3, 0, monkeypatch)
        states = {idx: raw[idx].state for idx in np.ndindex(raw.shape)}
        pairs, selfs = _check_blocked(mem, states, raw.shape, 0)
        assert len(pairs) == n_pairs and selfs == mem.suspended


def test_blocking_pairs_come_from_the_pyramid(monkeypatch):
    """The blocking pairs (Base.update_blocked) are read from what the
    pyramid delivered to the base tiles in each secondary pass (Base.blocked_level, 2026-11-21), not
    from a global walk. With single links only (the n-ary step switched
    off - postponed), they are exactly the pairs of the global closure over
    the map's single links: the pyramid misses no chain part. Frozen area
    in both layouts, every completable swept map."""
    monkeypatch.setattr(Base, "nary_links", staticmethod(lambda mem, tile, entries: set()))
    maps = [(state_only(frozen_area_map()), superlattice_tiles(3, 3, (0, 0)), 2, 8),
            (state_only(frozen_area_map()), {(1, 0), (1, 2)}, 2, 0)]
    for seed, n in ((1, 4), (2, 0), (3, 0), (4, 0), (5, 6), (6, 1)):
        raw, _filled = completable_swept_map(7, 3, seed)
        maps.append((raw, superlattice_tiles(7, 7, (1, 1)), 0, n))
    for raw, tiles, origin, n_pairs in maps:
        Pyramid.set_placement_tiles(tiles, 3, origin)
        mem = DeviceMemory(state_only(raw), 3, origin=origin)
        Pyramid.onepass(mem)
        pairs = {p for p in set().union(*(t.blocked for t in mem.pyramid[0].flat)) if p[0] != p[1]}
        assert pairs == _global_blocking_pairs(mem)
        assert len(pairs) == n_pairs


def _record_secondary_passes(monkeypatch):
    """Record every secondary pass (a round trip's descent to base level):
    returns a list that gets one ((phase, level), {base tile index:
    candidates delivered}) per Base.blocked_level call, phase "up" or
    "down", level the round trip's level - of the last run of the pass."""
    log, state = [], {"phase": "up", "level": None}
    round_trip, downward, blocked_level = Pyramid.round_trip, Pyramid.downward, Base.blocked_level
    init_map = Base.init_map

    def init(mem):
        # onepass reruns the pass when it finds a refutation late: only the
        # last run counts
        log.clear()
        state["phase"] = "up"
        return init_map(mem)

    def rt(mem, level, inbox):
        state["level"] = level
        return round_trip(mem, level, inbox)

    def down(mem, observe=None):
        state["phase"] = "down"
        return downward(mem, observe)

    def bl(mem, entries):
        log.append(((state["phase"], state["level"]),
                    {idx: {c for c, _cell in entries[idx]} for idx in np.ndindex(entries.shape)}))
        return blocked_level(mem, entries)
    monkeypatch.setattr(Base, "init_map", staticmethod(init))
    monkeypatch.setattr(Pyramid, "round_trip", staticmethod(rt))
    monkeypatch.setattr(Pyramid, "downward", staticmethod(down))
    monkeypatch.setattr(Base, "blocked_level", staticmethod(bl))
    return log


def test_refuted_candidates_come_from_the_pyramid(monkeypatch):
    """Self-blocking is found by the pyramid (2026-11-21): onepass reruns the
    pass with the candidates whose reach holds two cells that block each
    other ((c, c) from Base.blocked_level) suspended - no global walk before
    the pass any more. With single links only (the n-ary step switched off),
    they are exactly the candidates the global walk over the map's single
    links refutes (Base.chain_until_contradiction) - frozen area and the
    completable swept maps."""
    monkeypatch.setattr(Base, "nary_links", staticmethod(lambda mem, tile, entries: set()))
    maps = [(state_only(frozen_area_map()), superlattice_tiles(3, 3, (0, 0)), 2, set())]
    for seed, phase, refuted in ((1, (1, 1), {(9, 15), (11, 15)}),
                                 (2, (1, 1), {(10, 11), (11, 3), (16, 15), (16, 17), (17, 11)}),
                                 (4, (0, 0), {(13, 18)}), (5, (1, 1), {(17, 11)}),
                                 (9, (1, 1), {(15, 3)}), (23, (0, 0), {(7, 7)})):
        raw, _filled = completable_swept_map(7, 3, seed)
        maps.append((raw, superlattice_tiles(7, 7, phase), 0, refuted))
    for raw, tiles, origin, refuted in maps:
        Pyramid.set_placement_tiles(tiles, 3, origin)
        mem = DeviceMemory(state_only(raw), 3, origin=origin)
        Pyramid.onepass(mem)
        m = mem.map
        forcers = Base._single_forcers(m)
        globally = {c for c in np.ndindex(m.shape)
                    if m[c].state == StateEnum.free and Pyramid.in_placement_tile(c)
                    and Base.chain_until_contradiction(c, forcers)[1]}
        assert mem.refuted == globally == refuted


def test_blocking_pairs_delivered_in_different_secondary_passes(monkeypatch):
    """A blocking pair is found only when one secondary pass delivers both
    chains to the tiles where they meet (the reach is not kept between
    secondary passes, 2026-11-21). The case at risk: a pair whose two chains
    reach those tiles in DIFFERENT secondary passes. Swept maps seed 9
    (superlattice phase (1,1)) and seed 23 (phase (0,0)) have such pairs -
    one candidate arrives in the secondary pass from level 1, the other only
    in the one from level 2, the top. Each must be delivered together in a
    later secondary pass and be in .blocked. (Single links only, the n-ary
    step switched off.)

    Why it holds in general: the up pass ends with a secondary pass from the
    top level, whose realm is the whole map - it delivers every chain to
    every base tile it reaches at once."""
    monkeypatch.setattr(Base, "nary_links", staticmethod(lambda mem, tile, entries: set()))
    log = _record_secondary_passes(monkeypatch)

    def ptile(c):
        return ((c[0] - cores.PLACEMENT_ORIGIN) // cores.PLACEMENT_TILE_SIZE,
                (c[1] - cores.PLACEMENT_ORIGIN) // cores.PLACEMENT_TILE_SIZE)
    expected = {9: ((1, 1), [((5, 15), (11, 16))]),
                23: ((0, 0), [((12, 13), (13, 6)), ((13, 6), (14, 13)), ((13, 6), (18, 13))])}
    for seed, (phase, pairs_at_risk) in expected.items():
        raw, _filled = completable_swept_map(7, 3, seed)
        Pyramid.set_placement_tiles(superlattice_tiles(7, 7, phase), 3, 0)
        mem = DeviceMemory(state_only(raw), 3)
        log.clear()
        Pyramid.onepass(mem)
        m = mem.map
        cands = [c for c in np.ndindex(m.shape) if m[c].state == StateEnum.free and Pyramid.is_candidate(c)]
        forcers = Base._single_forcers(m)
        reach = {c: Base.test.global_closure(mem, c, forcers, single_only=True) | {c} for c in cands}
        blocked = set().union(*(t.blocked for t in mem.pyramid[0].flat))
        at_risk = []
        for i, a in enumerate(cands):
            for b in cands[i + 1:]:
                cell_pairs = Base.blocking_pairs(reach[a], reach[b])
                if ptile(a) == ptile(b) or not cell_pairs:
                    continue
                meet = {((x[0] - mem.origin) // mem.tile_size, (x[1] - mem.origin) // mem.tile_size)
                        for pair in cell_pairs for x in pair}
                at = [k for k, (_label, per) in enumerate(log)]
                has = {c: [k for k in at if any(c in log[k][1].get(t, ()) for t in meet)] for c in (a, b)}
                if has[a][0] == has[b][0]:
                    continue
                at_risk.append((a, b))
                together = sorted(set(has[a]) & set(has[b]))
                assert together, (seed, a, b)                     # some secondary pass delivers both
                assert log[together[0]][0] == ("up", len(mem.pyramid) - 1), (seed, a, b)   # the top one
                assert (a, b) in blocked, (seed, a, b)
        assert at_risk == pairs_at_risk, seed


def test_every_base_tile_gets_every_candidate_that_reaches_it(monkeypatch):
    """Downstream complete (2026-11-21): after the pass, every base tile
    holds an alias (candidate, entry) in its final inbox, and a triple with
    the candidate as id_in, for exactly the free candidates whose chain over
    single links reaches one of its cells (its own candidates count as
    present). Swept seeds 1 and 5 lost chains that leave the candidate's
    level-1 tile and come back into it (Downstream._walk never told the
    origin's own child) - seed 1: (9,16) -> (8,14) -> (10,14). Single links
    only, the n-ary step switched off."""
    monkeypatch.setattr(Base, "nary_links", staticmethod(lambda mem, tile, entries: set()))
    maps = [(state_only(frozen_area_map()), superlattice_tiles(3, 3, (0, 0)), 2)]
    for seed, phase in ((1, (1, 1)), (5, (1, 1)), (9, (1, 1)), (23, (0, 0))):
        raw, _filled = completable_swept_map(7, 3, seed)
        maps.append((raw, superlattice_tiles(7, 7, phase), 0))
    for raw, tiles, origin in maps:
        Pyramid.set_placement_tiles(tiles, 3, origin)
        mem = DeviceMemory(state_only(raw), 3, origin=origin)
        Pyramid.onepass(mem)
        m = mem.map

        def free_candidate(c):
            return (c != DUMMY and Pyramid.is_candidate(c) and 0 <= c[0] < m.shape[0]
                    and 0 <= c[1] < m.shape[1] and m[c].state == StateEnum.free)
        cands = [c for c in np.ndindex(m.shape) if free_candidate(c)]
        forcers = Base._single_forcers(m)
        reach = {c: Base.test.global_closure(mem, c, forcers, single_only=True) | {c} for c in cands}
        for idx, tile in np.ndenumerate(mem.pyramid[0]):
            (r0, r1), (c0, c1) = tile.realm
            cells = {(r, c) for r in range(r0, r1) for c in range(c0, c1)}
            reaching = {c for c in cands if reach[c] & cells}
            own = {c for c in cells if free_candidate(c)}
            assert {c for c, _entry in mem.inbox[0][idx] if free_candidate(c)} | own == reaching, idx
            assert {t[0] for t in tile.links if free_candidate(t[0])} | own == reaching, idx


# --- entries per tile, coloured by candidate (2026-11-14) -------------------------------

ENTRIES_DIR = os.path.join(SUPER_DIR, "entries")


def test_entries_pages(monkeypatch):
    """Ivo, 2026-11-14: "The current display is for checking correctness. But
    as I said the result we are interested in as the entries for each tile
    from (possibly far-away) candidates. make a new subfolder in
    Superlattice and new htlms. There, you give each placement tile a
    primary color, and each candidate therein a hue of that primary color.
    Then show id_ids from candiatate as dots of that color. If an id_in is
    reachable from several candidates just shift the dots a bit. Nothing
    else." One page per superlattice map (links_html.render_entries_html)."""
    os.makedirs(ENTRIES_DIR, exist_ok=True)
    note = ("Where each candidate's chain enters a tile, after one pass: a cell of a tile that the "
            "candidate forces - through a single link from outside the tile, or as an n-ary fact - "
            "or the candidate itself. One colour per placement tile, one shade per candidate; "
            "several candidates entering the same cell are shifted apart. Hover or tap a candidate "
            "in the legend to see only its dots.")
    maps = [("frozen_area", "Frozen area: entries per tile", state_only(frozen_area_map()),
             superlattice_tiles(3, 3, (0, 0)), 2)]
    for seed in (1, 2):
        raw, _filled = completable_swept_map(7, 3, seed)
        maps.append((f"swept_seed{seed}", f"Swept map seed {seed}: entries per tile", raw,
                     superlattice_tiles(7, 7, (1, 1)), 0))
    for name, title, raw, tiles, origin in maps:
        mem, _entries, _c = _run(raw, tiles, 3, origin, monkeypatch)
        entries = candidate_entries(mem)
        for c, cells in entries.items():
            assert c in cells                                     # its own tile
            assert cells <= Base.test.global_closure(mem, c) | {c}            # only cells it forces
        render_entries_html(mem, os.path.join(ENTRIES_DIR, name + ".html"), title, note)
