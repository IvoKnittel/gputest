"""Seats that "suddenly appear" - forced by a combination the old pipeline
first missed - rewritten for the new algorithm (2026-12-17; the old version,
asserting on .forced_by1, is in oldAlgo/test_sudden_appearance.py).
"""
from algo import new_closure as N
from algo.map_of_squares import StateEnum as S
from originalMaps import build_margin_free_map


def test_seat_from_two_alert_blocked():
    """(5, 1) and (8, 3) chosen on a 12x12 board: choosing (5, 4) forces
    (7, 3), and together with the block at (7, 4) that completes the seat
    (7, 5) - so (5, 4) forces (7, 5) too, and placing it chooses all three."""
    shape = (12, 12)
    st = N.close(N.from_grid([(5, 1), (8, 3)], shape), shape)
    assert N.forced(st, shape, (5, 4)) == {(5, 4), (7, 3), (7, 5)}
    after = N.close(st, shape, (5, 4))
    assert after[(7, 5)] == S.chosen
    assert N.chosen(after) - N.chosen(st) == {(5, 4), (7, 3), (7, 5)}


def test_frozen_area():
    """The frozen area: build_margin_free_map(9), (5, 5) and (6, 5) placed.
    (9, 8) is forced by the pair {(7, 8), (7, 9)} - and by each of them
    alone, since each forces the other's part - so placing (7, 8) in round 3
    chooses (9, 8)."""
    m = build_margin_free_map(9)
    st, shape = N.states_of(m), m.shape
    st = N.close(st, shape, (5, 5))
    st = N.close(st, shape, (6, 5))
    mem = N._mem(st, shape, ())
    pairs = {frozenset(p for p, _s in c) for c in mem.map[9, 8].forced_by if len(c) == 2}
    assert frozenset({(7, 8), (7, 9)}) in pairs
    assert (9, 8) in N.forced(st, shape, (7, 8))
    assert (9, 8) in N.forced(st, shape, (7, 9))
    assert N.close(st, shape, (7, 8))[(9, 8)] == S.chosen
