"""CoreItem.sources / .transit / .sinks at base level (Base.skeleton_terms,
2026-11-30). Hand-built single-link maps (like test_block_explicit_lists.py):
the cells the links name, plus `extra`, are free, every other cell blocked.
A 3x9 map has three base tiles: T0 cols 0-2, T1 cols 3-5, T2 cols 6-8."""
import numpy as np
import pytest

from algo.conditions import update_forces
from algo.cores import Base, Pyramid, DeviceMemory, DUMMY
from algo.map_of_squares import SquareItem, StateEnum as S, PlacementStatus
import test_block_explicit_pass as T
from originalMaps import state_only


def build(shape, links, extra=()):
    free = {c for link in links for c in link} | set(extra)
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = S.free if idx in free else S.blocked
    for a, b in links:
        m[b].forced_by.add(frozenset({(a, PlacementStatus.unknown)}))
    update_forces(m)
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3)
    Base.build_level0(mem)
    Base.skeleton_level(mem)
    return mem


def tiles(mem):
    return [mem.pyramid[0][0, j] for j in range(3)]


def test_chain_through_three_tiles():
    """(0,0) -> ... -> (0,7): a source in T0, transit in T1, a sink in T2."""
    mem = build((3, 9), [((0, i), (0, i + 1)) for i in range(7)])
    t0, t1, t2 = tiles(mem)
    assert t0.sources == {((0, 0), (0, 2), (0, 3))}
    assert t0.transit == set() and t0.sinks == set()
    assert t1.sources == set() and t1.sinks == set()
    assert t1.transit == {((0, 2), (0, 5), (0, 6))}
    assert t2.sources == set() and t2.transit == set()
    assert t2.sinks == {((0, 5), DUMMY, DUMMY)}


def test_source_fans_out_to_two_sinks():
    """Two dead ends, one term: the sinks are not named."""
    mem = build((3, 9), [((1, 0), (1, 1)), ((1, 0), (2, 0))])
    assert tiles(mem)[0].sources == {((1, 0), DUMMY, DUMMY)}


def test_source_with_exit_and_sink():
    """(2,3) forces (1,3) inside T1 and (2,2) in T0: one exit term and one
    sink term; T0 sees (2,2) as a sink of the entering id (2,3)."""
    mem = build((3, 9), [((2, 3), (1, 3)), ((2, 3), (2, 2))])
    t0, t1, _ = tiles(mem)
    assert t1.sources == {((2, 3), (2, 3), (2, 2)), ((2, 3), DUMMY, DUMMY)}
    assert t0.sinks == {((2, 3), DUMMY, DUMMY)}
    assert t0.sources == set() and t0.transit == set()


def test_isolated_free_cell_is_a_dead_end():
    mem = build((3, 9), [], extra=[(1, 5)])
    assert tiles(mem)[1].sources == {((1, 5), DUMMY, DUMMY)}


def test_blocked_cell_is_no_source():
    mem = build((3, 9), [((0, 0), (0, 1))])
    for t in tiles(mem):
        assert all(s[0] == (0, 0) for s in t.sources)


def test_entering_chain_with_exit_and_dead_end():
    """(0,2) enters T1 at (0,3), which forces (0,4) -> exit to (0,6) and
    (1,3), a dead end: one transit term, one sink term."""
    mem = build((3, 9), [((0, 2), (0, 3)), ((0, 3), (0, 4)), ((0, 4), (0, 5)),
                         ((0, 5), (0, 6)), ((0, 3), (1, 3))])
    t1 = tiles(mem)[1]
    assert t1.transit == {((0, 2), (0, 5), (0, 6))}
    assert t1.sinks == {((0, 2), DUMMY, DUMMY)}


@pytest.mark.parametrize("name,raw,tiles_,size,origin", T.MAPS, ids=[m[0] for m in T.MAPS])
def test_real_maps_agree_with_links(name, raw, tiles_, size, origin):
    """On the test maps (conditions from Base.init_map, no candidates):
    .transit is exactly compute_links' terms from entering ids that reach an
    exit; every entering id whose chain dies (DUMMY in compute_links) has a
    sink; every free cell nothing forces is a source with at least one term."""
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(state_only(raw), 3, clip=True)
    Base.init_map(mem)
    Base.build_level0(mem)
    Base.skeleton_level(mem)
    for tile in mem.pyramid[0].flat:
        interior, forward, _exits, _ = Base.edges(tile)
        links = Base.compute_links(tile)
        external = {t for t in links if t[0] not in interior}
        assert tile.transit == {t for t in external if t[1] != DUMMY}
        assert {t[0] for t in external if t[1] == DUMMY} <= {s[0] for s in tile.sinks}
        forced = set().union(*forward.values()) if forward else set()
        unforced_free = {x for x in interior - forced if mem.map[x].state == S.free}
        assert {s[0] for s in tile.sources} == unforced_free


# --- above base: Upstream.skeleton_combine (2026-12-01) ----------------------

from algo.cores import CoreItem, Upstream


def skeleton_pyramid(mem):
    """Base.skeleton_level, then Upstream.build_level + skeleton_level up to
    the top."""
    Base.build_level0(mem)
    Base.skeleton_level(mem)
    while mem.pyramid[-1].shape != (1, 1):
        level = len(mem.pyramid)
        Upstream.build_level(mem, level)
        Upstream.skeleton_level(mem, level)
    return mem.pyramid


def direct(mem, realm):
    """The realm's terms computed directly, as if it were one base tile."""
    (r0, r1), (c0, c1) = realm
    fake = CoreItem(mem.map[r0:r1, c0:c1], margin=None, realm=realm)
    return Base.skeleton_terms(fake)


def test_combine_chain_through_three_tiles():
    mem = build((3, 9), [((0, i), (0, i + 1)) for i in range(7)])
    Upstream.build_level(mem, 1)
    Upstream.skeleton_level(mem, 1)
    top = mem.pyramid[1][0, 0]
    assert top.sources == {((0, 0), DUMMY, DUMMY)}
    assert top.transit == set() and top.sinks == set()
    assert top.internal == {((0, 2), (0, 3)), ((0, 5), (0, 6))}


def test_combine_out_and_back_in_is_joined():
    """T9 one level up: the tile's two transit terms are one chain."""
    links = [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 4), (4, 5)), ((4, 5), (4, 6)),
             ((4, 6), (5, 6)), ((5, 6), (5, 5)), ((5, 5), (5, 4)), ((5, 4), (6, 4))]
    mem = build((9, 9), links)
    Upstream.build_level(mem, 1)
    Upstream.skeleton_level(mem, 1)
    top = mem.pyramid[1][0, 0]
    assert top.sources == {((4, 2), DUMMY, DUMMY)}
    assert top.internal == {((4, 2), (4, 3)), ((4, 5), (4, 6)), ((5, 6), (5, 5)), ((5, 4), (6, 4))}


@pytest.mark.parametrize("name,raw,tiles_,size,origin", T.MAPS, ids=[m[0] for m in T.MAPS])
def test_combine_equals_direct_on_every_level(name, raw, tiles_, size, origin):
    """Every core on every level: the combined terms equal the terms
    computed directly on its realm."""
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(state_only(raw), 3, clip=True)
    Base.init_map(mem)
    for level, arr in enumerate(skeleton_pyramid(mem)):
        for core in arr.flat:
            assert (core.sources, core.transit, core.sinks) == direct(mem, core.realm), (level, core.realm)
