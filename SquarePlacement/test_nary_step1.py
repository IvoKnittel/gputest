"""N-ary link generation, step 1 (2026-12-10): full collapses of single
candidates, repeated to convergence (Pyramid.nary_step1).

Oracle: place one candidate c, apply every condition (single, pair,
triple) layer by layer, stop at the first layer with two cells that block
each other (c contradictory) or when nothing new is forced. After step 1:
- c is ineligible exactly when the oracle finds a contradiction;
- for every other candidate, its aliases after the last up/down pass (map
  single links plus the collapse links kept in the tiles' .collapses)
  equal the oracle's forced set.
"""
import numpy as np
import pytest

from algo.map_of_squares import StateEnum as S
from algo.cores import Pyramid, Base
from test_entries_pass import mem_for
from test_nary_superlattice import superlattice_tiles
from originalMaps import board
from oracle import forced_set

PLACEMENT = superlattice_tiles(7, 7, (1, 1))
KEYS = [1, 2, 4, 11, 12, 23, "23e"]


def _run(key):
    st, shape = board(key)
    mem = mem_for(st, shape, PLACEMENT, 3, 0)
    ineligible, rounds = Pyramid.nary_step1(mem)
    aliases = Base.candidate_aliases(mem)
    Pyramid.set_suspended(())
    return st, shape, mem, ineligible, rounds, aliases


@pytest.mark.parametrize("key", KEYS)
def test_step1_equals_oracle(key):
    st, shape, mem, ineligible, rounds, aliases = _run(key)
    assert rounds[-1] == ([], [])                # converged
    m0 = mem.map                                 # nothing written into the map
    for c in np.ndindex(shape):
        if st[c] != S.free or not Pyramid.in_placement_tile(c):
            continue
        forced = forced_set(m0, [c])
        if forced is None:
            assert c in ineligible, c
        else:
            assert c not in ineligible, c
            assert aliases[c] == forced, c


def test_23e_17_15_collapses_then_ineligible():
    """(17,15), round 1: (13,16), (14,16) -> (14,14) and (12,13), (14,16)
    -> (12,15) collapse (both pairs of cells of its single-link chain);
    round 2's up/down carries them, and (12,15), (13,16) - diagonal
    neighbours - are aliases of (17,15) together: suspended, ineligible.
    The links live in the tiles holding (14,14) and (12,15)."""
    _st, _shape, mem, ineligible, _rounds, _aliases = _run("23e")
    assert mem.collapse_links[((17, 15), (14, 14))] == (frozenset({(13, 16), (14, 16)}), 1)
    assert mem.collapse_links[((17, 15), (12, 15))] == (frozenset({(12, 13), (14, 16)}), 1)
    assert (17, 15) in ineligible
    assert (14, 14) in mem.pyramid[0][4, 4].collapses[(17, 15)]
    assert (12, 15) in mem.pyramid[0][4, 5].collapses[(17, 15)]


def test_neighbour_tiles_needed():
    """Ivo, 2026-12-10: a condition of a cell of tile T names cells of the
    neighbouring tiles, which can be aliases of a candidate too - so a
    candidate collapses terms in T even with a single entry into T, or
    none. Seed 12: (3,5), (4,3), (10,3), (10,5) are contradictory (oracle);
    with only the candidates entering T itself, step 1 misses all four."""
    st, shape = board(12)
    missed = {(3, 5), (4, 3), (10, 3), (10, 5)}
    mem = mem_for(st, shape, PLACEMENT, 3, 0)
    own_only, _ = Pyramid.nary_step1(mem, neighbours=False)
    Pyramid.set_suspended(())
    assert not missed & own_only
    _st, _shape, _mem, ineligible, _rounds, _aliases = _run(12)
    assert missed <= ineligible


# --- step 2: compounds (2026-12-17) -----------------------------------------

def _run2(key):
    from algo import cores
    st, shape = board(key)
    mem = mem_for(st, shape, PLACEMENT, 3, 0)
    ineligible, rounds = Pyramid.nary_step1(mem, compounds=True)
    full = Base.full_aliases(Base.candidate_aliases(mem))
    compounds = dict(cores.COMPOUNDS)
    Pyramid.set_suspended(())
    Pyramid.set_compounds({})
    members_of = {u: compounds.get(u, frozenset({u})) for u in full}

    def predict(selection):
        """What steps 1 and 2 say about choosing `selection` together: None
        (contradictory) or the cells forced - every unit (candidate or
        compound) whose members lie in the selection."""
        sel = frozenset(selection)
        if any(bs <= sel for bs in mem.blocked_compounds):
            return None
        cells = set().union(*(full[u] for u in full if members_of[u] <= sel))
        if any((a[0] + 1, a[1] + d) in cells for a in cells for d in (-1, 1)):
            return None
        return cells
    eligible = [c for c in sorted(st) if st[c] == S.free and Pyramid.in_placement_tile(c) and c not in ineligible]
    return st, shape, mem, rounds, eligible, predict


@pytest.mark.parametrize("key", [1, 12, "23e"])
def test_step2_pairs_equal_oracle(key):
    """After steps 1 and 2 to convergence, every pair of eligible
    candidates of different placement tiles: contradictory exactly when the
    oracle says so, else the forced cells are the oracle's."""
    st, shape, mem, rounds, eligible, predict = _run2(key)
    assert rounds[-1] == ([], [])
    m0 = mem.map
    for a in eligible:
        for b in eligible:
            if a < b and Pyramid.placement_tile_of(a) != Pyramid.placement_tile_of(b):
                assert predict((a, b)) == forced_set(m0, (a, b)), (a, b)


def test_step2_finds_the_23e_selection_contradiction():
    """Selection 3 of nary_step1_23e.html failed on (11,16) + (17,9): neither
    alone, but together {(9,16), (10,13)} -> (9,15) and {(11,16), (12,13)}
    -> (13,15), whose chains block each other. (13,15) lies in a tile
    neither candidate enters - the neighbour compounds find it."""
    _st, _shape, mem, _rounds, eligible, predict = _run2("23e")
    assert (11, 16) in eligible and (17, 9) in eligible
    assert predict(((11, 16), (17, 9))) is None
