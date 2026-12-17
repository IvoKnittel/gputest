"""The entries pass (Pyramid.entries_pass, 2026-12-05): for every base tile,
the candidates whose chain of single links enters it and the ids it enters
through, from .sources limited to candidates, .transit and .sinks.

Reference (map-global): for every free candidate c, every cell x its chain
reaches (c included) that has a single link into a tile T other than x's
own is an entry (c, x) of T; c's own tile also holds (c, c).

Blocked pairs (removed from the simultaneous choices): two candidates of
different placement tiles whose chains reach two diagonal neighbours; a
tile's .blocked_pairs are those whose both candidates are its entries."""
import numpy as np
import pytest

from algo.cores import Base, Pyramid, DeviceMemory
from algo.map_of_squares import SquareItem, StateEnum as S, PlacementStatus
from algo.conditions import update_forces
import test_block_explicit_pass as T
from test_nary_superlattice import superlattice_tiles
from originalMaps import state_only


def mem_for(states, shape, tiles, size=3, origin=0):
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = states[idx]
    Pyramid.set_placement_tiles(tiles, size, origin)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3, clip=True)
    Base.init_map(mem)
    return mem


def reference(mem):
    m = mem.map
    size, origin = mem.tile_size, mem.origin
    succ = Base._single_forcers(m)

    def tile_of(x):
        return ((x[0] - origin) // size, (x[1] - origin) // size)

    out = {}
    for c in np.ndindex(m.shape):
        if m[c].state != S.free or not Pyramid.is_candidate(c):
            continue
        out.setdefault(tile_of(c), {}).setdefault(c, set()).add(c)
        seen, stack = {c}, [c]
        while stack:
            x = stack.pop()
            for y in succ.get(x, ()):
                if tile_of(y) != tile_of(x):
                    out.setdefault(tile_of(y), {}).setdefault(c, set()).add(x)
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
    return out


def reference_pairs(mem):
    """{base tile: {(c1, c2)}} - map-global."""
    m = mem.map
    succ = Base._single_forcers(m)
    reach = {}
    for c in np.ndindex(m.shape):
        if m[c].state != S.free or not Pyramid.is_candidate(c):
            continue
        seen, stack = {c}, [c]
        while stack:
            for y in succ.get(stack.pop(), ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        reach[c] = seen
    diag = {c: {(a + da, b + db) for a, b in r for da in (-1, 1) for db in (-1, 1)} for c, r in reach.items()}
    blocked = {(c1, c2) for c1 in reach for c2 in reach
               if c1 < c2 and Pyramid.placement_tile_of(c1) != Pyramid.placement_tile_of(c2)
               and diag[c1] & reach[c2]}
    out = {}
    for t, es in reference(mem).items():
        ps = {p for p in blocked if p[0] in es and p[1] in es}
        if ps:
            out[t] = ps
    return out


def boards():
    for name, raw, tiles, size, origin in T.MAPS:
        if origin != 0:
            continue
        m = state_only(raw)
        st = {i: m[i].state for i in np.ndindex(m.shape)}
        _f, rounds = T.fairy_reference(st, raw.shape)
        for r, b in enumerate([b for b, _r, _s in rounds] or [st], 1):
            for shift in ((0, 0), (1, 1), (2, 0)):
                lattice = superlattice_tiles(raw.shape[0] // size, raw.shape[1] // size, shift)
                yield pytest.param(b, raw.shape, lattice, id=f"{name}-r{r}-shift{shift[0]}{shift[1]}")


BOARDS = list(boards())


@pytest.mark.parametrize("states,shape,tiles", BOARDS)
def test_entries_equal_reference(states, shape, tiles):
    mem = mem_for(states, shape, tiles)
    found = {idx: es for idx, es in Pyramid.entries_pass(mem).items() if es}
    assert found == reference(mem)


@pytest.mark.parametrize("states,shape,tiles", BOARDS)
def test_blocked_pairs_equal_reference(states, shape, tiles):
    mem = mem_for(states, shape, tiles)
    Pyramid.entries_pass(mem)
    found = {idx: t.blocked_pairs for idx, t in np.ndenumerate(mem.pyramid[0]) if t.blocked_pairs}
    assert found == reference_pairs(mem)


@pytest.mark.parametrize("states,shape,tiles", BOARDS[:3])
def test_simultaneous_groups_by_placement_tile(states, shape, tiles):
    mem = mem_for(states, shape, tiles)
    Pyramid.entries_pass(mem)
    for tile in mem.pyramid[0].flat:
        flat = {c: ids for group in tile.simultaneous.values() for c, ids in group.items()}
        assert flat == {c: frozenset(ids) for c, ids in tile.entries.items()}
        for pt, group in tile.simultaneous.items():
            assert all(Pyramid.placement_tile_of(c) == pt for c in group)


# --- hand-built single-link maps, 9x9 (base tiles 3x3, one level up) ----------

def run(links, candidates):
    free = {c for link in links for c in link} | set(candidates)
    m = np.empty((9, 9), dtype=object)
    for idx in np.ndindex(m.shape):
        m[idx] = SquareItem()
        m[idx].state = S.free if idx in free else S.blocked
    for a, b in links:
        m[b].forced_by.add(frozenset({(a, PlacementStatus.unknown)}))
    update_forces(m)
    # every candidate gets its own 1x1 placement tile
    Pyramid.set_placement_tiles(set(candidates), 1, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3)
    return mem, Pyramid.entries_pass(mem)


def test_chain_through_a_tile_and_on():
    """c = (1,1) in tile (0,0): (1,1) -> (1,2) -> (1,3) -> (1,5) -> (1,6).
    Tile (0,1) is entered through (1,2), tile (0,2) through (1,5); c's own
    tile holds (c, c)."""
    links = [((1, 1), (1, 2)), ((1, 2), (1, 3)), ((1, 3), (1, 5)), ((1, 5), (1, 6))]
    mem, e = run(links, [(1, 1)])
    assert e[(0, 0)] == {(1, 1): {(1, 1)}}
    assert e[(0, 1)] == {(1, 1): {(1, 2)}}
    assert e[(0, 2)] == {(1, 1): {(1, 5)}}
    assert mem.pyramid[0][0, 2].simultaneous == {(1, 1): {(1, 1): frozenset({(1, 5)})}}


def test_two_candidates_meet_and_leave_and_reenter():
    """a = (1,1) enters tile (1,1) at (4,3) from (4,2); b = (7,7) enters it at
    (5,5) from (6,5). a's chain also leaves tile (1,1) and comes back:
    (4,4) -> (4,6) -> (5,6) -> (5,4) - two entries, (4,2) and (5,6)."""
    links = [((1, 1), (2, 2)), ((2, 2), (4, 2)), ((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 6)),
             ((4, 6), (5, 6)), ((5, 6), (5, 4)),
             ((7, 7), (6, 6)), ((6, 6), (6, 5)), ((6, 5), (5, 5))]
    mem, e = run(links, [(1, 1), (7, 7)])
    assert e[(1, 1)] == {(1, 1): {(4, 2), (5, 6)}, (7, 7): {(6, 5)}}
    assert mem.pyramid[0][1, 1].simultaneous == {(1, 1): {(1, 1): frozenset({(4, 2), (5, 6)})},
                                                 (7, 7): {(7, 7): frozenset({(6, 5)})}}


def test_blocked_pair_far_away_removed_here():
    """a = (1,1) and b = (1,7) both enter T11 - a through (1,4)->(3,4), b
    through (3,7)->(3,5) - and no cells of their chains block each other
    there. Further on, a reaches (7,2) and b (6,1), diagonal neighbours in
    T20. The pair is found only in T20, goes up, and comes down to T11, where
    both enter: removed from T11's simultaneous choices too."""
    a_links = [((1, 1), (1, 4)), ((1, 4), (3, 4)), ((3, 4), (5, 4)), ((5, 4), (7, 4)), ((7, 4), (7, 2))]
    b_links = [((1, 7), (3, 7)), ((3, 7), (3, 5)), ((3, 5), (5, 5)), ((5, 5), (5, 1)), ((5, 1), (6, 1))]
    mem, e = run(a_links + b_links, [(1, 1), (1, 7)])
    pair = ((1, 1), (1, 7))
    found_in = {idx for idx, t in np.ndenumerate(mem.pyramid[0]) if t.pairs}
    assert found_in == {(2, 0)}
    assert e[(1, 1)] == {(1, 1): {(1, 4)}, (1, 7): {(3, 7)}}
    got = {idx: t.blocked_pairs for idx, t in np.ndenumerate(mem.pyramid[0]) if t.blocked_pairs}
    assert got == {(1, 1): {pair}, (2, 0): {pair}}
    assert got == reference_pairs(mem)
