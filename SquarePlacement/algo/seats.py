"""The seat rule on state maps (moved here 2026-12-17 from
originalMaps.seats, Ivo: "in SquarePlacement create an "algo" folder and
ensure everything needed for the new algo is in there"): a seat is a free
cell whose 2x2 block has its three other corners blocked - it must be
chosen. The placement loop (algo.placement) fills them after each
placement; originalMaps uses them to make the original maps consistent.
interior: the actual map's cells ((r0, r1), (c0, c1), ends exclusive) of a
map with a margin - only its real blocks need covering.
"""
import numpy as np

from algo.cores import Base
from algo.map_of_squares import StateEnum


DIAGONALS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def real_block(shape, interior, p, q):
    """True if the 2x2 block with upper-left (p, q) lies on the board and
    needs covering: always without a margin (interior None), else only if
    its pixel (p+1, q+1) is in the real map (cores.Base.restrict_to_real_map)."""
    rows, cols = shape
    if not (0 <= p < rows - 1 and 0 <= q < cols - 1):
        return False
    if interior is None:
        return True
    (r0, r1), (c0, c1) = interior
    return r0 - 1 <= p <= r1 - 1 and c0 - 1 <= q <= c1 - 1


def is_seat(st, shape, x, interior=None):
    """x is free (and eligible), and the three other corners of one of its
    real 2x2 blocks are blocked: x must be chosen."""
    if st[x] != StateEnum.free or (interior is not None and not Base.covers_real_map(interior, x)):
        return False
    for a, b in DIAGONALS:
        corners = ((x[0] + a, x[1]), (x[0], x[1] + b), (x[0] + a, x[1] + b))
        if real_block(shape, interior, min(x[0], x[0] + a), min(x[1], x[1] + b)) and \
                all(st[k] == StateEnum.blocked for k in corners):
            return True
    return False


def seat_block(m, x, interior=None):
    """The three other corners of a (real, see real_block) 2x2 block of x
    that are all blocked in the state-only map m (x is a seat), or None."""
    if interior is not None and not Base.covers_real_map(interior, x):
        return None
    for a, b in DIAGONALS:
        corners = ((x[0] + a, x[1]), (x[0], x[1] + b), (x[0] + a, x[1] + b))
        if real_block(m.shape, interior, min(x[0], x[0] + a), min(x[1], x[1] + b)) and \
                all(m[k].state == StateEnum.blocked for k in corners):
            return corners
    return None


def fill_open_seats(m, log=None, interior=None):
    """Fill every seat of the state-only map m in place - a free cell with
    the three other corners of one of its 2x2 blocks blocked - by choosing
    it (its free diagonal neighbours blocked), to a fixed point. Returns the
    cells filled. log: optional list; gets one dict per round - the seats
    found (with the blocked corners that make each a seat), and per seat
    either the cells its choice blocked or, if an earlier seat of the same
    round blocked it first, which one (2026-11-13, for the open-seats page)."""
    rows, cols = m.shape
    filled = []
    while True:
        seats = [(x, seat_block(m, x, interior)) for x in np.ndindex(m.shape) if m[x].state == StateEnum.free]
        seats = [(x, corners) for x, corners in seats if corners]
        if not seats:
            return filled
        round_log = []
        blocked_by = {}
        for x, corners in seats:
            if m[x].state != StateEnum.free:
                round_log.append({"seat": x, "corners": corners, "lost_to": blocked_by.get(x)})
                continue
            m[x].state = StateEnum.chosen
            filled.append(x)
            newly = []
            for a, b in DIAGONALS:
                y = (x[0] + a, x[1] + b)
                if 0 <= y[0] < rows and 0 <= y[1] < cols and m[y].state == StateEnum.free:
                    m[y].state = StateEnum.blocked
                    blocked_by[y] = x
                    newly.append(y)
            round_log.append({"seat": x, "corners": corners, "blocks": newly})
        if log is not None:
            log.append(round_log)


def find_holes(states, shape, interior=None):
    """Upper-left corners of the (real, see real_block) 2x2 blocks with no
    free or chosen cell - nothing can ever cover them."""
    rows, cols = shape
    return [(r, k) for r in range(rows - 1) for k in range(cols - 1)
            if real_block(shape, interior, r, k)
            and all(states[(r + a, k + b)] == StateEnum.blocked for a in (0, 1) for b in (0, 1))]
