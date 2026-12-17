"""Seats on state maps (moved here 2026-12-17 from test_nary_isolation and
test_nary_superlattice): a seat is a free cell whose 2x2 block has its three
other corners blocked - it must be chosen. Used to make the original maps
consistent (their open seats filled) and by tests as the board simulation.
The seat rule (real_block, is_seat, seat_block, fill_open_seats,
find_holes) lives in SquarePlacement/algo/seats.py since 2026-12-17.
interior: the actual map's cells ((r0, r1), (c0, c1), ends exclusive) of a
map with a margin - only its real blocks need covering.
"""
import numpy as np

from algo.map_of_squares import SquareItem, StateEnum, set_square_chosen
# the seat rule itself is part of the algorithm (algo.seats); re-exported here
from algo.seats import DIAGONALS, real_block, is_seat, seat_block, fill_open_seats, find_holes  # noqa: F401


def state_only(m):
    """A fresh map with nothing set but .state, copied from m."""
    fresh = np.empty(m.shape, dtype=object)
    for idx in np.ndindex(m.shape):
        fresh[idx] = SquareItem()
        fresh[idx].state = m[idx].state
    return fresh


def simulate_forced(states, shape, c, return_states=False, interior=None):
    """What choosing c really forces on the board: mark c chosen (its diagonal
    neighbours blocked), then choose every seat - a free cell with the three
    other corners of one of its 2x2 blocks blocked - until none is left.
    return_states: also return the final states (forced, states).
    interior: the actual map's cells (2026-11-15) - then only eligible
    cells are seats, and only for blocks of the real map (is_seat)."""
    st = dict(states)
    rows, cols = shape

    def choose(x):
        st[x] = StateEnum.chosen
        for a, b in DIAGONALS:
            y = (x[0] + a, x[1] + b)
            if 0 <= y[0] < rows and 0 <= y[1] < cols and st[y] == StateEnum.free:
                st[y] = StateEnum.blocked

    def on_board_blocked(r, k):
        return 0 <= r < rows and 0 <= k < cols and st[(r, k)] == StateEnum.blocked

    choose(c)
    forced = set()
    while True:
        seats = [x for x in st if is_seat(st, shape, x, interior)]
        if not seats:
            return (forced, st) if return_states else forced
        for x in seats:
            if st[x] == StateEnum.free:
                forced.add(x)
                choose(x)


def place_square(m, position):
    """Choose position in the map m in place (map_of_squares.set_square_chosen)
    and block its free diagonal neighbours - what closure.place_square did
    (copied here 2026-12-17, when closure.py moved to oldAlgo/). No seat
    filling: see fill_open_seats."""
    set_square_chosen(m, position)
    rows, cols = m.shape
    for a, b in DIAGONALS:
        y = (position[0] + a, position[1] + b)
        if 0 <= y[0] < rows and 0 <= y[1] < cols and m[y].state == StateEnum.free:
            m[y].state = StateEnum.blocked
