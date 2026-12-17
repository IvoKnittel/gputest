"""The forcing shapes of the old catalogue - line, fan-out, fan-in, cycle,
line into an eye, eye outwards - rewritten for the new algorithm (2026-12-17;
the old version, which asserted on the old pipeline's .forces1/.forced_by1/
.alert_chosen/.path_id bookkeeping, is in oldAlgo/test_complex_graphs.py).

The same facts, stated with what the new algorithm computes:
new_closure.forced(states, shape, c) is what choosing c forces (the
pyramid, n-ary steps to convergence, c's tile as the placement tile);
new_closure.close is do_closure's counterpart. The expected cells are those
the old pipeline produced.
"""
from algo import new_closure as N
from algo.map_of_squares import StateEnum as S
from representation import build_map_of_squares

LINE = [(6, 1), (9, 4), (4, 3), (7, 6), (2, 5), (5, 8)]
FAN_OUT = [(1, 4), (4, 1), (4, 7), (7, 4)]
FAN_IN = [(1, 3), (1, 4), (5, 7), (6, 7), (7, 7), (8, 7)]


def _settled(cells, shape):
    st = N.close(N.from_grid(cells, shape), shape)
    return st, shape


def test_line():
    """A simple chain, no branching: the six placed squares' blocked
    diagonal neighbours pair into three mutual "2x2 minus one" quadrants,
    and (9, 1) starts the cascade. Choosing a cell forces the rest of the
    chain below it: (9, 1) -> (7, 3) -> (5, 5) -> (3, 7). Nothing forces
    (9, 1) itself, so the closure places nothing."""
    shape = (11, 10)
    st0 = N.place(N.states_of(build_map_of_squares(*shape)), shape, LINE)
    st = N.close(st0, shape)
    assert st == st0
    assert N.forced(st, shape, (9, 1)) == {(9, 1), (7, 3), (5, 5), (3, 7)}
    assert N.forced(st, shape, (7, 3)) == {(7, 3), (5, 5), (3, 7)}
    assert N.forced(st, shape, (5, 5)) == {(5, 5), (3, 7)}
    assert N.chosen(N.close(st, shape, (9, 1))) - N.chosen(st) == {(9, 1), (7, 3), (5, 5), (3, 7)}


def test_tree_fan_out():
    """One cell forces several at once: the four squares each block one of
    (4, 4)'s diagonal neighbours via a separate corner, so choosing (4, 4)
    forces all four corners (2, 2), (2, 6), (6, 2), (6, 6) - while nothing
    forces (4, 4) itself (it stays free after the closure)."""
    st, shape = _settled(FAN_OUT, (10, 10))
    assert st[(4, 4)] == S.free
    assert N.forced(st, shape, (4, 4)) == {(4, 4), (2, 2), (2, 6), (6, 2), (6, 6)}
    assert N.chosen(N.close(st, shape, (4, 4))) - N.chosen(st) == {(4, 4), (2, 2), (2, 6), (6, 2), (6, 6)}


def test_tree_fan_in():
    """Several cells force one: (3, 3) is forced by each of (2, 1), (4, 1),
    (4, 3), (4, 5) alone, and forces nothing further itself. Placing (6, 4)
    forces it two hops away (via (4, 5)); placing (2, 1) forces it directly."""
    st, shape = _settled(FAN_IN, (10, 10))
    for c in [(2, 1), (4, 1), (4, 3), (4, 5)]:
        assert (3, 3) in N.forced(st, shape, c), c
    assert N.forced(st, shape, (3, 3)) == {(3, 3)}
    via_64 = N.close(st, shape, (6, 4))
    assert N.chosen(via_64) - N.chosen(st) == {(3, 3), (3, 5), (4, 3), (4, 5), (6, 4), (6, 5), (8, 5)}
    via_21 = N.close(st, shape, (2, 1))
    assert N.chosen(via_21) - N.chosen(st) == {(2, 1), (3, 3)}


def test_cycle_unidirectional_bidirectional():
    """A free cell with four directly adjacent blocked neighbours, built by
    four placements on an empty 12x12 board - each placement forces nothing
    beyond itself."""
    shape = (12, 12)
    st = N.states_of(build_map_of_squares(*shape))
    for pos in [(2, 2), (3, 5), (5, 1), (6, 4)]:
        before = N.chosen(st)
        st = N.close(st, shape, pos)
        assert N.chosen(st) - before == {pos}


def test_line_into_eye():
    """(1, 4) forces (1, 6); (1, 6) and (1, 8) are a mutual pair - each
    forces the other - the 2-cycle "into" which the line feeds. Placing
    (1, 4) chooses exactly those three cells."""
    st, shape = _settled([(0, 6), (3, 7)], (10, 10))
    assert N.forced(st, shape, (1, 4)) == {(1, 4), (1, 6), (1, 8)}
    assert N.forced(st, shape, (1, 6)) == {(1, 6), (1, 8)}
    assert N.forced(st, shape, (1, 8)) == {(1, 6), (1, 8)}
    assert N.chosen(N.close(st, shape, (1, 4))) - N.chosen(st) == {(1, 4), (1, 6), (1, 8)}


def test_eye_outwards():
    """Four squares around an eye; placing (1, 2) forces a line outwards:
    (3, 4), (3, 6), (3, 8)."""
    st, shape = _settled([(1, 5), (1, 7), (4, 2), (4, 6)], (10, 10))
    assert N.chosen(N.close(st, shape, (1, 2))) - N.chosen(st) == {(1, 2), (3, 4), (3, 6), (3, 8)}
