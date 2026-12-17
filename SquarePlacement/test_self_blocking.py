"""Pass 1b, self-blocking (Pyramid.self_blocking_pass), and the ineligible
pass (Pyramid.ineligible_pass) from the sites of 1a and 1b (2026-12-03).

- 1b must find exactly single_link_split's self_origins: the cells whose
  chain reaches a diagonal neighbour.
- The ineligible pass must give exactly the cells whose chain reaches a site,
  for any set of sites (checked with random ones against a brute force), and
  from the sites of 1a and 1b exactly single_link_reference."""
import random

import numpy as np
import pytest

from algo.conditions import update_forces
from algo.cores import Base, Pyramid, DeviceMemory
from algo.map_of_squares import SquareItem, StateEnum as S, PlacementStatus
import test_block_explicit_pass as T


def board_mem(states, shape):
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = states[idx]
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3, clip=True)
    Base.init_map(mem)
    return mem


def boards():
    for name, raw, tiles, size, origin in T.MAPS:
        mem = T._run_pass(raw, tiles, size, origin)
        rounds = [b for b, _r, _s in mem.block_explicit_pass_rounds] or [T._states(mem.map)]
        for r, states in enumerate(rounds, 1):
            yield pytest.param(states, raw.shape, id=f"{name}-r{r}")


BOARDS = list(boards())


def upstream(mem, sites):
    succ = Base._single_forcers(mem.map)
    out = set()
    for x in np.ndindex(mem.map.shape):
        if mem.map[x].state != S.free:
            continue
        seen, stack = {x}, [x]
        while stack:
            for y in succ.get(stack.pop(), ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        if seen & sites:
            out.add(x)
    return out


@pytest.mark.parametrize("states,shape", BOARDS)
def test_self_blocking_equals_reference(states, shape):
    mem = board_mem(states, shape)
    found = Pyramid.self_blocking_pass(mem)
    assert set(found) == T.single_link_split(states, shape)["self_origins"]


@pytest.mark.parametrize("states,shape", BOARDS)
def test_ineligible_pass_random_sites(states, shape):
    mem = board_mem(states, shape)
    free = sorted(x for x, v in states.items() if v == S.free)
    rng = random.Random(len(free))
    for k in (1, 3, 10):
        sites = set(rng.sample(free, k))
        assert Pyramid.ineligible_pass(mem, sites) == upstream(mem, sites), sorted(sites)


@pytest.mark.parametrize("states,shape", BOARDS)
def test_phase1_single_links_equals_reference(states, shape):
    mem = board_mem(states, shape)
    ineligible, _fan, _selfb = Pyramid.single_link_phase1(mem)
    assert ineligible == T.single_link_reference(states, shape)


@pytest.mark.parametrize("states,shape", BOARDS)
def test_phase1_1a_adds_nothing(states, shape):
    """Pass 1a is off in single_link_phase1 (2026-12-05) because on real
    boards it never changes the ineligible set (TODO.md #8). Guard it."""
    mem = board_mem(states, shape)
    assert Pyramid.single_link_phase1(mem)[0] == Pyramid.single_link_phase1(mem, with_1a=True)[0]


# --- hand-built single-link maps, 9x9, middle tile rows 3-5, cols 3-5 --------

def run(links):
    free = {c for link in links for c in link}
    m = np.empty((9, 9), dtype=object)
    for idx in np.ndindex(m.shape):
        m[idx] = SquareItem()
        m[idx].state = S.free if idx in free else S.blocked
    for a, b in links:
        m[b].forced_by.add(frozenset({(a, PlacementStatus.unknown)}))
    update_forces(m)
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    return DeviceMemory(m, 3)


def level_of(mem, a):
    return [lv for lv, arr in enumerate(mem.pyramid) for c in arr.flat if a in c.self_blocked]


def test_self_blocking_inside_tile():
    """a = (3,4) reaches its diagonal neighbour (4,5) through (3,5), all in
    the middle tile: found at base.
    The upstream (3,3) is ineligible, the downstream (3,5) is not."""
    mem = run([((3, 3), (3, 4)), ((3, 4), (3, 5)), ((3, 5), (4, 5))])
    assert Pyramid.self_blocking_pass(mem) == {(3, 4): (4, 5)}
    assert level_of(mem, (3, 4)) == [0]
    assert Pyramid.ineligible_pass(mem, {(3, 4)}) == {(3, 3), (3, 4)}


def test_self_blocking_through_a_neighbour_tile():
    """a = (4,5) leaves the tile east and comes back onto its diagonal
    neighbour (5,4): found one level up. (4,3), upstream of a, and (6,5),
    on the way back, are diagonal neighbours of (5,4) too and reach it:
    self-blocked as well. Everything upstream of a, in two tiles, is
    ineligible."""
    links = [((4, 5), (4, 7)), ((4, 7), (6, 7)), ((6, 7), (6, 5)), ((6, 5), (6, 4)), ((6, 4), (5, 4)),
             ((4, 1), (4, 3)), ((4, 3), (4, 5))]
    mem = run(links)
    assert Pyramid.self_blocking_pass(mem) == {(4, 5): (5, 4), (4, 3): (5, 4), (6, 5): (5, 4)}
    assert level_of(mem, (4, 5)) == [1] and level_of(mem, (4, 3)) == [1] and level_of(mem, (6, 5)) == [1]
    assert Pyramid.ineligible_pass(mem, {(4, 5)}) == {(4, 1), (4, 3), (4, 5)}


def test_fanout_is_a_site_like_a_self_blocked_source():
    """The fan-out of test_fanout_blocking's INSIDE case, with x = (5,1)
    upstream: 1a finds f = (5,3); as a site, x is ineligible too."""
    links = [((5, 3), (3, 3)), ((3, 3), (3, 4)), ((5, 3), (5, 5)), ((5, 5), (4, 5)), ((5, 1), (5, 3))]
    mem = run(links)
    ineligible, fan, selfb = Pyramid.single_link_phase1(mem, with_1a=True)
    assert set(fan) == {(5, 3)} and selfb == {}
    assert ineligible == {(5, 1), (5, 3)}
    # 1a off (the default): this hand-built map, links set directly rather
    # than from geometry, is where 1a matters - nothing is found without it
    assert Pyramid.single_link_phase1(mem)[0] == set()
