"""Boundaries of the original maps: the margin rings and the frame
(moved here 2026-12-17 from representation, closure and test_context_tiles;
Ivo: "Move all creation and definition of original maps to a "originalMaps"
folder and import from there. Also the boundary creation functions").
- margin_ring_positions / build_margin_free_map / add_margin_ring: the solid
  margin (outermost ring chosen, the ring inside it blocked by them);
- build_zipper_margin_map: the soft ("zipper") margin, every second ring
  cell chosen;
- build_framed_map: the n x n grid of M x M cores with a chosen frame (solid
  or zipper) - the board the swept maps start from.
"""
import numpy as np

from algo.conditions import initial_map
from algo.map_of_squares import StateEnum
from representation import map_of_squares_from_array
from originalMaps.seats import place_square


def margin_ring_positions(rows, cols):
    """Every (row, col) position build_margin_free_map's outermost margin
    ring chooses, for a rows x cols board - factored out of
    build_margin_free_map so a caller that needs this same margin convention
    applied to an existing map (e.g. originalMaps.add_margin_ring), rather than a
    fresh one built from scratch, can reuse the exact same ring shape.

    The ring is NOT a full closed rectangular outline - that would be
    self-contradictory: turning a corner with unit-wide chosen cells always
    puts two chosen cells (the row-arm's and column-arm's immediate corner
    neighbours, e.g. (0, 1) and (1, 0)) diagonal to each other, which is
    itself an invalid diagonal-chosen conflict (see real_space_map), baked
    into the board before any placement even starts. Both full top/bottom
    rows are included, but each side column only for its own interior rows
    (2 .. rows-3) - skipping exactly the one row next to each corner (row 1
    and row rows-2) that would otherwise conflict with the corner's own
    row-arm cell. Nothing is lost by the skip: that ring position (e.g.
    (1, 1)) still ends up blocked anyway, via the corner cell itself (e.g.
    (0, 0), diagonal to (1, 1) regardless of what column 0 does at row 1).
    """
    positions = [(0, j) for j in range(cols)] + [(rows - 1, j) for j in range(cols)]
    positions += [(i, 0) for i in range(2, rows - 2)] + [(i, cols - 1) for i in range(2, rows - 2)]
    return positions


def build_margin_free_map(n):
    """(n+4) x (n+4) map, built by choosing its outermost 1-cell ring
    (margin_ring_positions) rather than blocking anything directly:
    map_of_squares_from_array's own diagonal-blocking side effect then
    blocks the ring just inside that chosen one, leaving an n x n free core
    untouched at (2, 2) .. (n+1, n+1).

    The region anyone actually wants to look at - that blocked ring plus the
    free core, matching what this function used to build directly as a plain
    (n+2) x (n+2) field - is (1, 1) .. (n+2, n+2); the outermost chosen ring
    itself is a construction detail, not part of the board. See
    display_closure_step's roi_margin argument for cropping it back off
    before display. See margin_ring_positions' own docstring for why the
    ring is shaped the way it is (the corner-adjacent skip).
    """
    size = n + 4
    grid = np.zeros((size, size), dtype=int)
    for i, j in margin_ring_positions(size, size):
        grid[i, j] = 1
    return map_of_squares_from_array(grid)


def build_zipper_margin_map(n, phase=0):
    """(n+4) x (n+4) map with a "soft" or "zipper" margin (2026-11-15, Ivo:
    "A margin as a solid wall of chosen cells has an annoying property: Just
    a few more placements can 'freeze' large areas ... In the line defining
    the margin, leave out every second placement"): of the outermost ring,
    only every second cell is chosen - the cells (i, j) with i + j even, so
    no two of them are diagonal neighbours, corners included, and no
    corner-adjacent skip is needed (compare build_margin_free_map). Their
    diagonal blocking blocks every second cell of the ring just inside (the
    zipper); the other cells of both rings stay free, and so does the n x n
    core at (2, 2) .. (n+1, n+1).

    phase=1: the other half of the ring, i + j odd - the corners stay free,
    and so do the ring-1 corners next to the core's corners (quarter-cells:
    1x1 of their square inside the actual map)."""
    size = n + 4
    grid = np.zeros((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if (i in (0, size - 1) or j in (0, size - 1)) and (i + j) % 2 == phase:
                grid[i, j] = 1
    return map_of_squares_from_array(grid)


def add_margin_ring(map_of_squares):
    """Apply build_margin_free_map's own margin convention
    (originalMaps.margin_ring_positions) to an existing map, in place,
    instead of building a fresh one - so whatever's already on it (e.g.
    .quality, from Quality.image_to_squares.build_quality_map) survives,
    unlike building a fresh map would. Chooses the same ring positions
    margin_ring_positions computes for this map's own shape, one at a time
    via place_square, so each one's diagonal-blocking side effect lands
    exactly as build_margin_free_map's own construction would (the ring's
    own corner-adjacent skip - see margin_ring_positions' docstring - means
    no two ring positions are ever diagonal neighbours of each other, so
    placement order among them doesn't matter).

    Inputs: reads .state of every ring position's diagonal neighbours (via
    place_square).

    Outputs: writes .state (free->chosen on the ring, free->blocked on each
    ring cell's still-free diagonal neighbours); returns map_of_squares, for
    convenience chaining the same way the outdated add_blocked_margin (see
    Quality/test_image_to_squares.py) it replaces did.

    Scope: local - each ring position's own effect is confined to its own
    fixed 1-hop diagonal neighbourhood, the same as place_square itself.
    """
    rows, cols = map_of_squares.shape
    for pos in margin_ring_positions(rows, cols):
        place_square(map_of_squares, pos)
    return map_of_squares


def build_framed_map(n, M, zipper=False):
    """An n x n grid of M x M cores, with a chosen frame forming the
    outermost ring of the WHOLE board (row/col 0 and row/col N-1) - N = M*n
    exactly, no margin or frame-only cells beyond the core grid at all; the
    frame overlaps the core grid's own outermost ring rather than sitting
    outside it (confirmed deliberate - core (0,0) spans board rows/cols
    0..M-1 directly, so its own row 0 and column 0 ARE the frame's row 0 and
    column 0; its free interior shrinks to rows/cols 1..M-1,
    (M-1)x(M-1) cells, once the frame places - same for every other
    edge/corner core).

    The four sides' own frame positions aren't all independently placeable:
    near each corner, one side's chosen cell diagonally blocks the adjacent
    side's own frame position before it's placed there (now at the true
    corner itself, e.g. (0,1) blocks (1,0), one cell further out than the
    (1,2)/(2,1) collision this had before the frame moved to N=M*n) -
    confirmed, not assumed. Handled the same way as before: skip a frame
    position if it's no longer free by the time this reaches it - that
    position ends up part of the blocked ring on its own, without ever
    needing to be chosen itself.

    That same corner-collision handling can leave a cell with a
    fully-satisfied condition (a "seat") before any further placement at
    all. Rather than leave that as an artifact of the frame construction,
    it's filled the same way any other forced cell would be: actually
    chosen, via place_square, same as everything else here. Iterated to a
    fixed point (filling one seat's diagonal-blocking side effect could in
    principle complete another).

    Returns (m, N, skipped, filled_seats) - skipped is the list of frame
    positions that were already non-free by the time they were reached
    (includes each corner's own duplicate row/column reference, which is
    never placed twice); filled_seats is the list of positions chosen this
    way.
    """
    N = M * n
    m = initial_map((N, N))
    frame_positions = list(dict.fromkeys(
        [(0, c) for c in range(N)] + [(N - 1, c) for c in range(N)]
        + [(r, 0) for r in range(N)] + [(r, N - 1) for r in range(N)]
    ))
    if zipper:
        # soft ("zipper") margin (2026-11-15, Ivo): only every second frame
        # cell - those with r + c even, no two diagonal - is chosen
        frame_positions = [(r, c) for r, c in frame_positions if (r + c) % 2 == 0]
    skipped = []
    for pos in frame_positions:
        if m[pos].state == StateEnum.free:
            place_square(m, pos)
        else:
            skipped.append(pos)

    filled_seats = []
    while True:
        seats = [(i, j) for i in range(N) for j in range(N)
                  if m[i, j].state == StateEnum.free
                  and any(all(m[p].state == StateEnum.chosen for p, _status in cond)
                          for cond in m[i, j].forced_by)]
        if not seats:
            break
        for pos in seats:
            if m[pos].state == StateEnum.free:
                place_square(m, pos)
                filled_seats.append(pos)

    return m, N, skipped, filled_seats
