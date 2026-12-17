"""An n x n free block inside the solid margin (originalMaps.
build_margin_free_map: outermost ring chosen, the ring inside it blocked by
it), rewritten for the new algorithm (2026-12-17; the old version, run
through closure.do_closure with displays, is in oldAlgo/test_margins.py).

n = 2 and n = 4 cannot be tiled: the initial closure (new_closure.close)
rejects them. n = 3 and n = 5: the initial closure chooses the four corner
seats, then random still-free cells are placed (new_closure.close with the
cell as pos) until the real-space map - without the 2-ring margin - is
covered.
"""
import random

import pytest

from algo import new_closure as N
from algo.map_of_squares import StateEnum as S, InvalidTilingError
from originalMaps import build_margin_free_map
from display import is_realmap_cover_complete, map_from_states

MAX_RANDOM_PLACEMENTS = 8


def _covered(st, shape):
    return is_realmap_cover_complete(map_from_states(st, shape), margin=2)


def _fill_randomly(n, corners, seed=0):
    m = build_margin_free_map(n)
    shape = m.shape
    st = N.states_of(m)
    before = N.chosen(st)
    st = N.close(st, shape)
    assert N.chosen(st) - before == corners
    rng = random.Random(seed)
    for _k in range(MAX_RANDOM_PLACEMENTS):
        free = sorted(x for x, s in st.items() if s == S.free)
        if not free:
            break
        st = N.close(st, shape, rng.choice(free))
        if _covered(st, shape):
            return st
    raise AssertionError(f"{n}x{n} core not covered after {MAX_RANDOM_PLACEMENTS} placements")


@pytest.mark.parametrize("n", [2, 4])
def test_margin_free_odd_realmap_is_rejected(n):
    """3x3 and 5x5 real maps (n = 2, 4): the initial closure is rejected."""
    m = build_margin_free_map(n)
    with pytest.raises(InvalidTilingError):
        N.close(N.states_of(m), m.shape)


def test_margin_free_4x4realmap():
    _fill_randomly(3, {(2, 2), (2, 4), (4, 2), (4, 4)})


def test_margin_free_6x6realmap():
    _fill_randomly(5, {(2, 2), (2, 6), (6, 2), (6, 6)})
