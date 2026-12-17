"""Forbidden shapes - are they prevented, and how - rewritten for the new
algorithm (2026-12-17; the old version, run through closure.do_closure with
displays, is in oldAlgo/test_impossible.py). new_closure.close raises
InvalidTilingError where do_closure did. The expected cells per placement
are those the old pipeline produced.
"""
import pytest

from algo import new_closure as N
from algo.map_of_squares import InvalidTilingError
from representation import build_map_of_squares


def _empty(rows, cols):
    return N.states_of(build_map_of_squares(rows, cols)), (rows, cols)


def _run(st, shape, steps):
    """Place each (pos, expected newly chosen cells) in turn."""
    for pos, expected in steps:
        before = N.chosen(st)
        st = N.close(st, shape, pos)
        assert N.chosen(st) - before == set(expected), pos
    return st


def test_pinwheel():
    """The pinwheel around a single centre - (3,3), (4,5), (6,4), (5,2) - is
    prevented: the third placement already forces (4, 3), which blocks
    (5, 2), so the fourth is rejected."""
    st, shape = _empty(9, 9)
    st = _run(st, shape, [((3, 3), [(3, 3)]), ((4, 5), [(4, 5)]), ((6, 4), [(4, 3), (6, 4)])])
    with pytest.raises(InvalidTilingError):
        N.close(st, shape, (5, 2))


def test_show_other_full_2x2():
    """A fully blocked 2x2 block that is not a pinwheel: (3,3), (4,3),
    (5,6), (6,6) placed without closure leave the block at (4,4) with all
    four corners blocked - the closure rejects the map."""
    st, shape = _empty(9, 9)
    st = N.place(st, shape, [(3, 3), (4, 3), (5, 6), (6, 6)])
    with pytest.raises(InvalidTilingError):
        N.close(st, shape)


def test_corner_and_interior_dominoes():
    """A domino at the board's corner, (0,0)/(1,0), and an interior one,
    (5,4)/(5,5): the closure places nothing; it only blocks (2, 3), which
    forces two cells blocking each other (block-explicit pass) - the same
    map the old pipeline produced."""
    st, shape = _empty(9, 9)
    st = N.place(st, shape, [(0, 0), (1, 0), (5, 4), (5, 5)])
    refuted = set()
    after = N.close(st, shape, refuted=refuted)
    assert N.chosen(after) == N.chosen(st)
    assert refuted == {(2, 3)}
    assert {x for x in after if after[x] != st[x]} == {(2, 3)}


def test_try_3x3_hole1():
    st, shape = _empty(12, 12)
    _run(st, shape, [((5, 2), [(5, 2)]), ((6, 2), [(6, 2)]), ((5, 8), [(5, 8)]), ((6, 8), [(6, 8)]),
                     ((3, 4), [(3, 4)]), ((3, 5), [(3, 5), (5, 4), (5, 6)])])


def test_try_3x3_hole2():
    st, shape = _empty(12, 12)
    _run(st, shape, [((5, 2), [(5, 2)]), ((6, 2), [(6, 2)]), ((5, 8), [(5, 8)]), ((6, 8), [(6, 8)]),
                     ((8, 6), [(8, 6)]), ((2, 4), [(2, 4)]), ((8, 5), [(6, 4), (6, 6), (8, 5)])])


def test_try_3x3_hole3():
    st, shape = _empty(12, 12)
    _run(st, shape, [((3, 5), [(3, 5)]), ((6, 2), [(6, 2)]), ((5, 8), [(5, 8)]), ((9, 5), [(9, 5)]),
                     ((5, 2), [(5, 2), (5, 4)]), ((3, 6), [(3, 6)]), ((9, 4), [(7, 4), (9, 4)]),
                     ((6, 8), [(5, 6), (6, 8), (7, 6)])])
