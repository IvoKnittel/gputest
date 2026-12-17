"""The swept maps (moved here 2026-12-17 from test_context_tiles,
test_nary_superlattice, test_nary_isolation and test_zipper_maps): the framed
board, placement cores marked, placed by the 5-phase sweep without checks;
completable_swept_map fills its open seats and discards a board left with a
2x2 block nothing can cover; zipper_swept_map the same with the zipper
frame and the actual map as interior.
"""
import random

import numpy as np

from algo.conditions import retag_forced_by, compute_conditions
from algo.cores import Pyramid
from algo.map_of_squares import StateEnum, PlacementStatus
from originalMaps.boundaries import build_framed_map
from originalMaps.seats import state_only, fill_open_seats, find_holes, place_square


SWEPT_SEEDS = (0, 1, 2)


def placement_core_indices(n):
    """Core-indices (ci, cj) of the fixed "placement" cores within an n x n
    core grid: (1, 1), (1+4I, 1+4J) for I, J = 0, 1, ... Every other core is
    a "transit" core - we are no longer free to choose a cell anywhere on
    the board; only a placement core's own interior is ever a candidate to
    have one of its cells actually chosen, a transit core exists only to
    connect ins to outs. For n=7 this is {1, 5}x{1, 5} - 4 cores, not the
    {1,3,5}x{1,3,5}/9-core (1+2I,1+2J) spacing used earlier (corrected
    2026-10-22 - 1+4I, not 1+2I)."""
    return {(ci, cj) for ci in range(1, n, 4) for cj in range(1, n, 4)}


def mark_placement_cores(m, n, M, s=0):
    """Set .placement_status on every cell of the board: PlacementStatus.
    candidate for every cell inside one of the fixed placement cores (see
    placement_core_indices), PlacementStatus.unknown for every other cell -
    every transit core's own cells, including the frame (which is not part
    of any placement core at this n/M). Independent of .state; meant to be
    run once on the "original state" (right after build_framed_map, before
    any further placement) to set up the renamed .placement_status field
    (SquareItem.eligible before 2026-10-22) for the fixed placement/transit
    core split. Returns the set of placement-core indices used, for the
    caller to assert against.

    Also sets the global layout in cores (Pyramid.set_placement_tiles, 2026-11-07),
    so Pyramid.is_candidate answers the same for any id, on or off this map.
    """
    rows, cols = m.shape
    placement_cores = placement_core_indices(n)
    Pyramid.set_placement_tiles(placement_cores, M, s)
    for i in range(rows):
        for j in range(cols):
            m[i, j].placement_status = PlacementStatus.unknown
    for ci, cj in placement_cores:
        r0, c0 = s + ci * M, s + cj * M
        for di in range(M):
            for dj in range(M):
                m[r0 + di, c0 + dj].placement_status = PlacementStatus.candidate
    return placement_cores


def place_chessboard_cores(m, n, M, s, rng, origin_bound=None, white=False):
    """One random cell in every core of the n x n core grid (each core's own
    board-relative origin is (s + ci*M, s + cj*M)) whose own core-indices
    ci, cj fall on the "black" chessboard colour - the one (1, 1) and (0, 0)
    share, ci == cj (mod 2) - or, if white=True, the opposite colour,
    ci != cj (mod 2) (e.g. (0,1), (1,0), (1,2)...). Black is exactly "the
    mod(j,2) rule from before": i = 2*I + (J mod 2), j = J, confirmed earlier
    to enumerate exactly the 25 same-parity cores of a 7x7 core grid -
    restated here directly as the ci==cj(mod 2) condition it's equivalent
    to, rather than re-deriving the I/J formula. White is everything black
    leaves out - the remaining 24 cores of a 7x7 grid.

    origin_bound, if given, additionally restricts to cores whose own origin
    (in both row and column) is <= origin_bound - a board-coordinate bound,
    not a core-index one. With the core grid's own origin now s=0 (see
    build_framed_map - core origins are plain ci*M/cj*M), origin_bound=M
    picks out exactly core-indices {0, 1} for any M: origins are 0, M, 2M,
    ... and M itself sits exactly on the boundary between the first two and
    the third.

    Places via place_square, not a raw .state assignment, so each placement
    actually diagonally-blocks its own free neighbours too, same as a real
    placement would - a raw assignment was the earlier behaviour throughout
    this whole session's bare-board experiments, confirmed as a real gap
    once place_square was in use elsewhere in this same file (the frame,
    build_framed_map's own corner-seat fill), not a deliberate choice.

    A core's own M*M cells aren't always all free by the time this reaches
    it - e.g. a core right against the frame can have most of its cells
    already blocked by the frame's own diagonal reach (confirmed: core (0,0)
    on the n=7/M=3 map has only 2 of 9 cells still free) - so this picks
    uniformly among whichever of a core's own cells are still free, not a
    raw random offset into the full M*M block; a core left with no free
    cells at all is skipped and reported separately, not an error.
    """
    placed = []
    cores_with_no_free_cell = []
    for ci in range(n):
        for cj in range(n):
            if (ci % 2 == cj % 2) == white:
                continue
            r0, c0 = s + ci * M, s + cj * M
            if origin_bound is not None and (r0 > origin_bound or c0 > origin_bound):
                continue
            free_cells = [(r0 + di, c0 + dj) for di in range(M) for dj in range(M)
                          if m[r0 + di, c0 + dj].state == StateEnum.free]
            if not free_cells:
                cores_with_no_free_cell.append((ci, cj))
                continue
            cell = rng.choice(free_cells)
            place_square(m, cell)
            placed.append(cell)
    return placed, cores_with_no_free_cell


def build_swept_map(n, M, s=0, seed=0, zipper=False):
    """The scenario used throughout this file's own CoreItem.forced_by/
    .placement_reach/.links exploration (2026-10-23..25): the framed map,
    placement cores marked and tagged, then placed via the original 5-phase
    sweep from way back in this same file's own history (odd-odd initial 9
    cores, then the 4 even-even quadrant shift sub-phases i=4I+shift/
    j=4J+shift), compute_conditions run after every phase (so .forced_by
    actually reduces triple->pair->single as cells get chosen - a real bug
    in this file's own early verification scripts was forgetting this step
    and getting all-zero results everywhere). No same-tile pruning
    (bruteforce.prune_same_core_candidates) since 2026-11-13 - Ivo: one cell
    per placement tile is the placement DECISION; seats it fills may share
    the tile, so such conditions can hold.

    Consolidates what was, before this function existed, retyped by hand in
    essentially every ad hoc verification script across several turns of
    this session - see squareplacement_superlattice_refactor memory note,
    2026-10-25 entries, for the exploratory history this formalizes.

    zipper: the frame as a soft ("zipper") margin - every second frame cell
    chosen (build_framed_map), 2026-11-15.

    Returns (m, N).
    """
    m, N, _, _ = build_framed_map(n, M, zipper=zipper)
    mark_placement_cores(m, n, M, s=s)
    retag_forced_by(m)
    rng = random.Random(seed)
    # range(n) is generous for every I/J here (always enough to cover an
    # n x n core grid regardless of n) - the out-of-range candidates it
    # produces are discarded by the 0<=ci<n filter below anyway, same as
    # the original range(3)/(0,1) bounds (sized for exactly n=7) already
    # relied on that filter to do the real trimming. Widened 2026-10-25 so
    # this generalizes to other n instead of silently under-covering a
    # bigger board (caught when n=9 produced almost no activity at all).
    phases = [
        [(2 * I + 1, 2 * J + 1) for I in range(n) for J in range(n)],
        [(4 * I, 4 * J) for I in range(n) for J in range(n)],
        [(2 + 4 * I, 2 + 4 * J) for I in range(n) for J in range(n)],
        [(2 + 4 * I, 4 * J) for I in range(n) for J in range(n)],
        [(4 * I, 2 + 4 * J) for I in range(n) for J in range(n)],
    ]
    for idx in phases:
        idx = [(ci, cj) for ci, cj in idx if 0 <= ci < n and 0 <= cj < n]
        for ci, cj in idx:
            r0, c0 = s + ci * M, s + cj * M
            free_cells = [(r0 + di, c0 + dj) for di in range(M) for dj in range(M)
                          if m[r0 + di, c0 + dj].state == StateEnum.free]
            if free_cells:
                place_square(m, rng.choice(free_cells))
        compute_conditions(m)
    return m, N


def completable_swept_map(n, M, seed):
    """build_swept_map's board, reduced to .state, its open seats filled -
    or None if that leaves a 2x2 block nothing can cover: the sweep places
    without checking, and such a board has no valid completion, so it is
    discarded (2026-11-13). Returns (raw, filled seats) or None."""
    m, N = build_swept_map(n, M, seed=seed)
    raw = state_only(m)
    filled = fill_open_seats(raw)
    if find_holes({idx: raw[idx].state for idx in np.ndindex(raw.shape)}, raw.shape):
        return None
    return raw, filled


def swept_interior(N):
    """The actual map of an N x N swept board: rows/cols 1..N-2 (ends
    exclusive below); the frame row/column is the half-cell row."""
    return ((1, N - 1), (1, N - 1))


def zipper_swept_map(seed):
    """build_swept_map(7, 3, seed, zipper=True), reduced to .state, its open
    seats filled (on the actual map); None if that leaves a real 2x2 block
    nothing can cover. Returns (raw, filled, interior) or None."""
    m, N = build_swept_map(7, 3, seed=seed, zipper=True)
    raw = state_only(m)
    interior = swept_interior(N)
    filled = fill_open_seats(raw, interior=interior)
    if find_holes({idx: raw[idx].state for idx in np.ndindex(raw.shape)}, raw.shape, interior):
        return None
    return raw, filled, interior
