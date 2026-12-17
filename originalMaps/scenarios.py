"""Hand-made original maps (moved here 2026-12-17 from test_nary_isolation):
the frozen area (solid margin) and the frozen area with a zipper margin.
"""
import numpy as np

from originalMaps.boundaries import build_margin_free_map, build_zipper_margin_map
from originalMaps.seats import state_only, simulate_forced, place_square, fill_open_seats


def frozen_area_map():
    """test_sudden_appearance.test_frozen_area's map after round 2: a 13x13
    board whose outermost ring is chosen (originalMaps.build_margin_free_map),
    so the ring just inside it is blocked BY those chosen cells, around a
    free 9x9 core at (2,2)..(10,10); (5,5) and (6,5) placed (each followed by
    filling its seats - the same states the old closure pipeline produced) - the moment (9,8) is forced by the PAIR {(7,8), (7,9)}.

    Until 2026-11-14 the board was 11x11 with its border ring set blocked
    directly - no chosen cell behind it (Ivo: "there are blocked cells whose
    origin is unexplained. Change this"). Same states, one ring further
    out: every cell coordinate is the old one + 1, the tiles start at
    origin 2 instead of 1, tile indices are unchanged."""
    m = build_margin_free_map(9)
    for cell in ((5, 5), (6, 5)):     # each placed, then its seats filled (was closure.do_closure)
        place_square(m, cell)
        fill_open_seats(m)
    return m


# the actual map's cells on the 13x13 zipper board: the 9x9 core (ends exclusive)
ZIPPER_INTERIOR = ((2, 11), (2, 11))


# the tile lattice over the whole board (Ivo: "extend the lattice of tiles to
# contain the margin cells too. however keep the placement tiles at their old
# position"): origin -1, the edge tiles cut to the board (DeviceMemory clip);
# a tile that was (ci, cj) at origin 2 is (ci+1, cj+1) now, same cells
ZIPPER_ORIGIN = -1


def zipper_area_map(extra=()):
    """The frozen-area scenario with a soft margin (Ivo, 2026-11-15: "A margin
    as a solid wall of chosen cells has an annoying property: Just a few more
    placements can 'freeze' large areas, that is, cells can no longer be
    chosen independently. ... In the line defining the margin, leave out
    every second placement"): originalMaps.build_zipper_margin_map(9) -
    13x13, every second cell of the outer ring chosen, every second cell of
    the ring inside it blocked by them - then (5,5) and (6,5) placed by the
    old closure pipeline, as in frozen_area_map. No seat to fill.

    The actual map is the 9x9 core (ZIPPER_INTERIOR); the free cells of the
    ring around it that share an edge with the core are half-cells - their
    square has a 1x2 / 2x1 inside the actual map - and may be chosen too.
    extra: further cells to choose, each followed by filling the seats it
    makes (on the actual map)."""
    m = build_zipper_margin_map(9)
    for cell in ((5, 5), (6, 5)):     # each placed, then its seats filled (was closure.do_closure)
        place_square(m, cell)
        fill_open_seats(m)
    m = state_only(m)
    for x in extra:
        states = {idx: m[idx].state for idx in np.ndindex(m.shape)}
        _forced, final = simulate_forced(states, m.shape, x, return_states=True, interior=ZIPPER_INTERIOR)
        for idx, st in final.items():
            m[idx].state = st
    return m
