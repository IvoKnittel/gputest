"""The new algorithm in the shape of the old closure.do_closure (2026-12-17,
Ivo: "move the old algo files and tests to a new folder oldAlgo. Copy the
tests and rewrite them to run with the new algo").

close(states, shape, pos=None) does what do_closure(m, pos) did - place a
square and everything it obligates, then settle the map - with the pyramid:
1. pos (optional) must be free and eligible: Pyramid.nary_step1 with pos's
   base tile as the only placement tile (n-ary steps to convergence). An
   ineligible pos - one whose forced cells block each other - is rejected
   (InvalidTilingError), as do_closure rejected it. Otherwise pos and its
   aliases (every cell it forces) are chosen, their free diagonal
   neighbours blocked.
2. The seat rule (Pyramid.fill_seats).
3. The block-explicit pass (Pyramid.block_explicit_pass): every free cell
   that forces two cells blocking each other is blocked, the seats that
   makes are filled, until a round refutes nothing - what the old pipeline's
   get_blocked_links / dissolve_blocked_paths did.
A real 2x2 block with all four corners blocked (cores.Uncompletable) is an
InvalidTilingError too. States are plain {cell: StateEnum} dicts; nothing
is kept between calls.
"""
import numpy as np

from algo.cores import DeviceMemory, Pyramid, Base, Uncompletable
from algo.map_of_squares import SquareItem, StateEnum, InvalidTilingError

TILE = 3
_DIAGONALS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def states_of(m):
    """{cell: state} of a map of SquareItem."""
    return {idx: m[idx].state for idx in np.ndindex(m.shape)}


def _mem(states, shape, tiles):
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = states[idx]
    Pyramid.set_placement_tiles(tiles, TILE, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, TILE, clip=True)
    Base.init_map(mem)
    return mem


def forced(states, shape, pos):
    """The cells choosing pos forces (pos included), from the pyramid, or
    None if pos is ineligible (its forced cells block each other)."""
    from algo import cores
    tiles = {(pos[0] // TILE, pos[1] // TILE)}
    mem = _mem(states, shape, tiles)
    try:
        ineligible, _rounds = Pyramid.nary_step1(mem)
        if pos in ineligible:
            return None
        return set(Base.candidate_aliases(mem)[pos]) | {pos}
    finally:
        Pyramid.set_suspended(())
        Pyramid.set_compounds({})
        cores.COMPOUNDS.clear()


def _choose(st, shape, cells):
    """Choose cells in st in place, their free diagonal neighbours blocked."""
    rows, cols = shape
    for x in cells:
        st[x] = StateEnum.chosen
    for x in cells:
        for a, b in _DIAGONALS:
            y = (x[0] + a, x[1] + b)
            if 0 <= y[0] < rows and 0 <= y[1] < cols and st[y] == StateEnum.free:
                st[y] = StateEnum.blocked


def close(states, shape, pos=None, refuted=None):
    """The settled states after placing pos (if given): see the module
    docstring. Returns a new dict; raises InvalidTilingError. refuted:
    optional set - gets the cells the block-explicit pass blocked."""
    st = dict(states)
    if pos is not None:
        if st[pos] != StateEnum.free:
            raise InvalidTilingError(f"{pos} is not free")
        cells = forced(st, shape, pos)
        if cells is None:
            raise InvalidTilingError(f"{pos} forces two cells that block each other")
        _choose(st, shape, cells)
    mem = _mem(st, shape, ())
    try:
        Pyramid.fill_seats(mem)
        settled = Pyramid.block_explicit_pass(mem)
        if refuted is not None:
            for _before, cells, _placed in mem.block_explicit_pass_rounds:
                refuted |= set(cells)
    except Uncompletable as e:
        raise InvalidTilingError(str(e)) from e
    finally:
        Pyramid.set_suspended(())
    out = states_of(settled)
    rows, cols = shape
    for x, s in out.items():
        if s == StateEnum.chosen and any(out.get((x[0] + a, x[1] + b)) == StateEnum.chosen for a, b in _DIAGONALS):
            raise InvalidTilingError(f"{x} and a diagonal neighbour are both chosen")
    return out


def close_sequential(states, shape, pos=None):
    """The old maps' sequential placement (2026-12-17, Ivo: "Keep the
    sequential placement by leaving placement tiles empty"): pos (optional)
    is chosen directly - no eligibility check, no placement tiles - then the
    seat rule and the block-explicit pass settle the map, as in close. What
    pos forces comes from the seats its blocked diagonals make.

    Returns the stages [(label, states, pos_or_None)]: the map after pos and
    its seats, then one per block-explicit round. A stage is listed only if
    it changed .state. Raises InvalidTilingError like close; the error's
    .states holds the map as far as it got."""
    st = dict(states)
    stages = []
    if pos is not None:
        if st[pos] != StateEnum.free:
            raise InvalidTilingError(f"{pos} is not free")
        _choose(st, shape, [pos])
    mem = _mem(st, shape, ())
    try:
        try:
            Pyramid.fill_seats(mem)
        except Uncompletable as e:
            err = InvalidTilingError(str(e))
            err.states = states_of(mem.map)
            raise err from e
        st = states_of(mem.map)
        seats = list(mem.seats_filled)
        label = (f"{pos} placed" if pos is not None else "seats")
        if seats:
            label += "; seats filled " + ", ".join(map(str, seats))
        if st != states:
            stages.append((label, dict(st), pos))
        try:
            settled = Pyramid.block_explicit_pass(mem)
        except Uncompletable as e:
            err = InvalidTilingError(str(e))
            err.states = st
            raise err from e
        for _before, cells, placed in mem.block_explicit_pass_rounds:
            for c in cells:
                if st[c] == StateEnum.free:
                    st[c] = StateEnum.blocked
            for x in placed:
                _choose(st, shape, [x])
            label = "block-explicit: blocked " + ", ".join(map(str, sorted(cells)))
            if placed:
                label += "; seats filled " + ", ".join(map(str, placed))
            stages.append((label, dict(st), None))
    finally:
        Pyramid.set_suspended(())
    assert st == states_of(settled), "stage replay differs from the settled map"
    for x, s in st.items():
        if s == StateEnum.chosen and any(st.get((x[0] + a, x[1] + b)) == StateEnum.chosen for a, b in _DIAGONALS):
            err = InvalidTilingError(f"{x} and a diagonal neighbour are both chosen")
            err.states = st
            raise err
    return stages


def chosen(states):
    return {x for x, s in states.items() if s == StateEnum.chosen}


def blocked(states):
    return {x for x, s in states.items() if s == StateEnum.blocked}


def from_grid(cells, shape):
    """States of a shape-sized board with `cells` chosen and their diagonal
    neighbours blocked (representation.map_of_squares_from_array's rule)."""
    st = {idx: StateEnum.free for idx in np.ndindex(shape)}
    _choose(st, shape, cells)
    return st


def place(states, shape, cells):
    """cells chosen one by one without any closure (old closure.place_square
    in a loop); returns a new dict."""
    st = dict(states)
    for c in cells:
        _choose(st, shape, [c])
    return st
