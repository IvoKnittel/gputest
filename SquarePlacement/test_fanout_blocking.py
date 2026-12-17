"""Pass 1a, blocking without self-blocking (Pyramid.fanout_blocking_pass,
2026-12-02): fan-outs whose two different branches end on two cells that
block each other, found tile by tile and matched level by level from
.fanouts, .transit and .blocked.

References (map-global, single links only):
- strict_1a: cells f with two different successors s1, s2 such that s1's
  chain reaches a and s2's chain reaches b, for diagonal free cells a, b
  neither of whose chains reaches the other (not self-blocked);
- self_blocking: cells a whose chain reaches a diagonal neighbour (pass 1b);
- T.single_link_reference: every cell whose chain holds a diagonal pair.
The pass must find every strict_1a cell, find nothing outside the
reference, and with self_blocking cover the reference once everything
upstream is added (pass 1c)."""
import numpy as np
import pytest

from algo.conditions import update_forces
from algo.cores import Base, Pyramid, DeviceMemory
from algo.map_of_squares import SquareItem, StateEnum as S, PlacementStatus
from originalMaps import state_only
import test_block_explicit_pass as T

DIAG = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def reach_all(succ, cells):
    out = {}
    for x in cells:
        seen, stack = {x}, [x]
        while stack:
            for y in succ.get(stack.pop(), ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        out[x] = seen
    return out


def references(mem):
    m = mem.map
    free = {x for x in np.ndindex(m.shape) if m[x].state == S.free}
    succ = Base._single_forcers(m)
    reach = reach_all(succ, free | set(succ))
    pairs = {(a, (a[0] + dr, a[1] + dc)) for a in free for dr, dc in DIAG
             if (a[0] + dr, a[1] + dc) in free and a < (a[0] + dr, a[1] + dc)}
    selfb = {(a, b) for a, b in pairs if b in reach[a] or a in reach[b]}
    self_blocking = {x for a, b in selfb for x in (a, b) if (b in reach[x] and x == a) or (a in reach[x] and x == b)}
    strict = set()
    for f in free:
        ss = list(succ.get(f, ()))
        if len(ss) < 2:
            continue
        for a, b in pairs - selfb:
            if any(a in reach[s1] and b in reach[s2] for s1 in ss for s2 in ss if s1 != s2):
                strict.add(f)
                break
    upstream = lambda xs: {x for x in free if reach[x] & xs}
    return strict, self_blocking, upstream


def run_map(raw):
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(state_only(raw), 3, clip=True)
    Base.init_map(mem)
    return mem, Pyramid.fanout_blocking_pass(mem)


def judge(states, shape):
    """Pass 1a on the board `states` against T.single_link_split. Returns
    {kind: cells}: found - what the pass found; exact - found fan-outs;
    missed - fan-outs not found; also_pairwise - found, not a fan-out, but
    pairwise-blocked (upstream of a fan-out); only_self - found, but only
    self-blocked; wrong - found, in no reference (unsound)."""
    split = T.single_link_split(states, shape)
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = states[idx]
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3, clip=True)
    Base.init_map(mem)
    found = set(Pyramid.fanout_blocking_pass(mem))
    fan, pw, sb = split["fanouts"], split["pairwise_blocked"], split["self_blocked"]
    return {"found": found, "exact": found & fan, "missed": fan - found,
            "also_pairwise": (found - fan) & pw, "only_self": found - pw & sb - fan,
            "wrong": found - pw - sb, "split": split}


@pytest.mark.parametrize("name,raw,tiles,size,origin", T.MAPS, ids=[m[0] for m in T.MAPS])
def test_pass_1a_judged_every_round(name, raw, tiles, size, origin):
    """On the board before every round of the block-explicit pass: pass 1a
    misses no fan-out and finds nothing unsound."""
    mem = T._run_pass(raw, tiles, size, origin)
    for before, _refuted, _seats in mem.block_explicit_pass_rounds:
        j = judge(before, raw.shape)
        assert not j["missed"], sorted(j["missed"])
        assert not j["wrong"], sorted(j["wrong"])


@pytest.mark.parametrize("name,raw,tiles,size,origin", T.MAPS, ids=[m[0] for m in T.MAPS])
def test_pass_1a_on_maps(name, raw, tiles, size, origin):
    mem, found = run_map(raw)
    ref = T.single_link_reference(T._states(mem.map), raw.shape)
    strict, self_blocking, upstream = references(mem)
    assert strict <= set(found), sorted(strict - set(found))
    assert set(found) <= ref, sorted(set(found) - ref)
    assert upstream(set(found) | self_blocking) == ref


# --- hand-built single-link maps (as test_block_explicit_lists.py) -----------

def run(shape, links):
    free = {c for link in links for c in link}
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
    return mem, Pyramid.fanout_blocking_pass(mem)


def level_of(mem, f):
    return [lv for lv, arr in enumerate(mem.pyramid) for c in arr.flat if f in c.blocked_explicit]


def pairs_of(links):
    cells = {c for link in links for c in link}
    return {(a, b) for a in cells for b in cells
            if a < b and abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1}


# 9x9 maps, 3x3 base tiles; the tile in the middle is rows 3-5, cols 3-5.
# Links are schematic (up to two cells apart, never diagonal neighbours);
# each case has exactly one blocking pair, a = (3,4) and b = (4,5) unless
# said otherwise.
INSIDE = [((5, 3), (3, 3)), ((3, 3), (3, 4)),          # branch 1 -> a
          ((5, 3), (5, 5)), ((5, 5), (4, 5))]          # branch 2 -> b


def test_fanout_inside_tile():
    """f = (5,3) fans out inside the middle tile, its branches end on a and
    b there: found at base."""
    assert pairs_of(INSIDE) == {((3, 4), (4, 5))}
    mem, found = run((9, 9), INSIDE)
    assert found == {(5, 3): ((3, 4), (4, 5))}
    assert level_of(mem, (5, 3)) == [0]


def test_upstream_of_the_fanout_is_not_1a():
    """x = (5,1) in W forces f: only f is found (x is pass 1c's)."""
    mem, found = run((9, 9), INSIDE + [((5, 1), (5, 3))])
    assert set(found) == {(5, 3)}


def test_split_at_the_handover():
    """f = (4,4) links straight out twice: west to (4,2) -> (4,1) = a, south
    to (6,4) -> (6,2) -> (5,2) = b. a, b in tile W; the branches meet in W
    from two sides: found one level up."""
    links = [((4, 4), (4, 2)), ((4, 2), (4, 1)),
             ((4, 4), (6, 4)), ((6, 4), (6, 2)), ((6, 2), (5, 2))]
    assert pairs_of(links) == {((4, 1), (5, 2))}
    mem, found = run((9, 9), links)
    assert found == {(4, 4): ((4, 1), (5, 2))}
    assert level_of(mem, (4, 4)) == [1]


def test_branch_leaves_and_comes_back():
    """f = (5,3): branch 1 ends on a inside the tile, branch 2 leaves east
    ((5,5) -> (5,7)) and comes back on b ((4,7) -> (4,5)): b's side is
    reached from outside, so the hit on a is kept, and the two meet one
    level up."""
    links = [((5, 3), (3, 3)), ((3, 3), (3, 4)),
             ((5, 3), (5, 5)), ((5, 5), (5, 7)), ((5, 7), (3, 7)), ((3, 7), (4, 7)), ((4, 7), (4, 5))]
    assert pairs_of(links) == {((3, 4), (4, 5))}
    mem, found = run((9, 9), links)
    assert found == {(5, 3): ((3, 4), (4, 5))}
    assert level_of(mem, (5, 3)) == [1]


def test_one_chain_through_both_cells_is_not_1a():
    """(3,3) -> a -> (3,5) -> b: a's chain reaches b - self-blocking (pass
    1b), no fan-out."""
    links = [((3, 3), (3, 4)), ((3, 4), (3, 5)), ((3, 5), (4, 5))]
    assert pairs_of(links) == {((3, 4), (4, 5))}
    assert run((9, 9), links)[1] == {}


def test_one_branch_only_reaches_one_side():
    """f = (5,3) fans out, but only branch 1 ends on a pair cell: nothing."""
    links = [((5, 3), (3, 3)), ((3, 3), (3, 4)), ((5, 3), (5, 5)), ((5, 5), (5, 7))]
    assert run((9, 9), links + [((4, 7), (4, 5))])[1] == {}
