"""Map construction for the condition-based closure redesign:
vacuum_condition_offsets, initial_map - the vacuum state the algorithm
runs on, plus the helpers that build it - and the condition bookkeeping on a
map (init_vacuum, update_forces, retag_forced_by, compute_conditions; moved
here from bruteforce.py on 2026-12-17, when the rest of bruteforce.py was
deleted). See cores.py for the algorithm itself.

The base-level map is an array of real map_of_squares.SquareItem - see its
own .forced_by field docstring - not a separate prototype class; this
mechanism is independent of (reads/writes none of) SquareItem's existing
alert/forces1/forced_by1/path_id fields, so the two can share one object
safely.

A condition is a frozenset of three patch ids: if all three are placed
(chosen), the cell must be placed too. Each one describes a "seat" - a 2x2
block whose three other corners are all blocked while the cell itself is
still free - and the three ids are the placements that produce those three
blocked corners (a corner is blocked by a chosen diagonal neighbour).
"""
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from algo.map_of_squares import SquareItem, PlacementStatus, StateEnum

_DIAGONALS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_SEAT_CORNERS = ((-1, -1), (-1, 0), (0, -1))


def _is_diagonal(a, b):
    return abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1


def _rotate(offset):
    return (offset[1], -offset[0])


@lru_cache(maxsize=None)
def vacuum_condition_offsets():
    """Every distinct set of three placement offsets, relative to a cell x at
    (0, 0), that leaves x free but blocks all three other corners of one of
    its four surrounding 2x2 blocks (76 in total).

    Built for the seat with corners (-1,-1), (-1,0), (0,-1): each corner is
    blocked by a chosen diagonal neighbour of it, excluding cells that can't be
    chosen (x, the seat's own corners, and x's own diagonal neighbours, which
    would block x). One blocker per corner, and no two of them diagonal to each
    other (a diagonal-chosen pair is invalid). The other three seats are the
    90-degree rotations of that one; triples that serve two seats coincide.

    Cached (lru_cache, no arguments so effectively computed once) - this is
    called once per cell by init_vacuum, so an uncached board
    build recomputes the same 76-triple set thousands of times over. Safe to
    cache and hand back the same object every time: every caller only ever
    iterates this set, nothing mutates it.
    """
    forbidden = set(_SEAT_CORNERS) | {(0, 0)} | {(-1, 1), (1, -1), (1, 1)}
    per_corner = [[(c[0] + d[0], c[1] + d[1]) for d in _DIAGONALS
                   if (c[0] + d[0], c[1] + d[1]) not in forbidden]
                  for c in _SEAT_CORNERS]
    seat = set()
    for blockers in product(*per_corner):
        if any(_is_diagonal(a, b) for a, b in combinations(blockers, 2)):
            continue
        seat.add(frozenset(blockers))

    offsets = set()
    for _ in range(4):
        offsets |= seat
        seat = {frozenset(_rotate(p) for p in triple) for triple in seat}
    return offsets


def initial_map(shape):
    """The vacuum state on a (rows, cols) board: an object array of
    map_of_squares.SquareItem, all free (every other field at its own
    default), each with .forced_by = the vacuum triples whose three
    placements all lie on the board, and .forces = the reverse index built
    from that same data - see SquareItem.forces's own docstring. A triple's
    three members are (id, placement_status) pairs, not plain ids - id is a
    (row, col) index as before, placement_status is a snapshot of that id's
    own m[id].placement_status at the moment this function tags it (see
    SquareItem.placement_status's own docstring). Every cell starts at this
    function's own default PlacementStatus.unknown (nothing has called
    originalMaps.mark_placement_cores or compute_eligibility yet at
    board-build time), so every tag here is unknown - the tags only become
    informative once something sets real .placement_status values and then
    calls retag_forced_by(m) to refresh them; this function does
    not do that refreshing itself, only the initial (uniformly unknown) tag.

    Built from init_vacuum(id_), which computes both fields for
    one id in isolation but knows nothing about board edges (see its own
    docstring) - this function supplies the one thing init_vacuum can't: for
    every (row, col) id, keep only the on-board positions, then bounds-filter
    what init_vacuum returns around that id.

    A triple with an off-board placement can never be completed, so it is
    left out entirely - not shrunk - since an off-board blocker candidate is
    just one of several alternative combinations for that corner (see
    vacuum_condition_offsets - each corner has up to 3 candidate blockers,
    each giving its own triple); the corner can still be blocked via a
    different, on-board combination, already present as a separate triple.
    Dropping only the off-board member rather than the whole triple was tried
    and is wrong - it manufactures a forced cell out of a combination that
    was never really available, and does not match how off-board is treated
    anywhere else in this codebase (find_secondary_links's _OFFBOARD sentinel
    is inert - neither free nor blocked - not a stand-in for blocked). Cells
    near the edge simply have fewer conditions than an interior cell's 76.

    .forces is bounds-filtered the same way, one level deeper: a (B,
    conditions) pair from init_vacuum is kept only if B itself is on-board,
    and even then only with conditions narrowed to the ones that are
    themselves fully on-board (same triple rule as above) - a pair whose
    every condition gets filtered away this way is dropped entirely, there's
    nothing left for it to mean. Confirmed equivalent to the older, two-pass
    construction (build every on-board .forced_by directly, then invert the
    whole board via update_forces) on the same board - identical
    per-cell .forced_by and .forces, verified over an 11x11 board.

    Fast path: init_vacuum((i, j)) never reaches further than 2 cells from
    (i, j) for .forced_by's own members or for a .forces entry's own B - and
    never further than 3 for the members *inside* a .forces entry's own
    conditions (one more hop, through B's own triple) - both confirmed
    empirically, not assumed. So for a cell at least 2 cells from every edge,
    .forced_by and every .forces entry's B are already guaranteed on-board -
    no filtering needed there; only the nested conditions inside .forces
    still need checking, unless the cell is at least 3 cells from every edge,
    in which case nothing needs checking at all. Using margin 2 for the
    nested check too would be wrong - a cell exactly 2 cells from an edge can
    have a nested member one cell past it. Re-verified byte-for-byte against
    the unoptimized version (every branch below gives the same .forced_by/
    .forces as filtering everything unconditionally) over a 15x15 board.
    """
    rows, cols = shape
    FORCED_BY_REACH = 2
    FORCES_CONDITION_REACH = 3

    def on_board(id_):
        r, c = id_
        return 0 <= r < rows and 0 <= c < cols

    def clear_of_every_edge(i, j, margin):
        return margin <= i < rows - margin and margin <= j < cols - margin

    m = np.empty(shape, dtype=object)
    for i in range(rows):
        for j in range(cols):
            m[i, j] = SquareItem()

    def tag_condition(condition):
        return frozenset((member, m[member].placement_status) for member in condition)

    for i in range(rows):
        for j in range(cols):
            forced_by, forces = init_vacuum((i, j))
            b_reach_clear = clear_of_every_edge(i, j, FORCED_BY_REACH)
            nested_reach_clear = clear_of_every_edge(i, j, FORCES_CONDITION_REACH)

            if b_reach_clear:
                m[i, j].forced_by = {tag_condition(condition) for condition in forced_by}
            else:
                m[i, j].forced_by = {tag_condition(condition) for condition in forced_by
                                      if all(on_board(member) for member in condition)}

            if nested_reach_clear:
                m[i, j].forces = {(b, frozenset(tag_condition(condition) for condition in conditions))
                                   for b, conditions in forces}
            else:
                kept_forces = set()
                for b, conditions in forces:
                    if not b_reach_clear and not on_board(b):
                        continue
                    kept_conditions = frozenset(tag_condition(condition) for condition in conditions
                                                 if all(on_board(member) for member in condition))
                    if kept_conditions:
                        kept_forces.add((b, kept_conditions))
                m[i, j].forces = kept_forces

    return m


def forced_by_on_realm(realm, shape):
    """conditions.initial_map's own .forced_by construction (see its own
    docstring for FORCED_BY_REACH/off-board filtering), scoped to just the
    cells inside `realm` - the "compute on the superlattice" counterpart
    (Ivo, 2026-10-31): correct without ever building, or needing, the rest
    of the `shape`-sized board. This works because FORCED_BY_REACH (2,
    confirmed empirically in initial_map's own docstring) bounds how far
    any real triple member can be from its own cell - a core's own margin
    of width 2 is always enough for .forced_by alone, independent of
    where the core sits inside the larger board.

    .forces is deliberately left out here (Ivo, 2026-10-31: "only switch
    .forced_by to per-core computation now") - its own nested conditions
    need reach 3, not 2 (see initial_map's own docstring on why using
    margin 2 for that check would be wrong: a cell exactly 2 cells from
    an edge can have a nested member one cell past it). .forces is still
    built the old way, over the whole board, via conditions.initial_map/
    update_forces.

    No cross-cell data is read: at this construction stage every member's
    embedded placement_status is PlacementStatus.unknown regardless of
    position (SquareItem's own default, matching what initial_map's
    tag_condition would read off a freshly built, not-yet-retagged board)
    - so this needs only `realm` and `shape`, never an existing map.

    Returns an (rows, cols)-shaped object array of SquareItem, one per
    cell inside realm (local-indexed, (0, 0) is realm's own (row_start,
    col_start)), each with .forced_by populated and every other field at
    its own default - the same per-cell .forced_by conditions.initial_map
    would give for these exact cells on a real `shape`-sized board,
    confirmed byte-for-byte (see test_context_tiles.py).
    """
    (row_start, row_end), (col_start, col_end) = realm
    rows, cols = shape
    FORCED_BY_REACH = 2

    def on_board(id_):
        r, c = id_
        return 0 <= r < rows and 0 <= c < cols

    def clear_of_every_edge(i, j, margin):
        return margin <= i < rows - margin and margin <= j < cols - margin

    def tag_condition(condition):
        return frozenset((member, PlacementStatus.unknown) for member in condition)

    out = np.empty((row_end - row_start, col_end - col_start), dtype=object)
    for i in range(row_start, row_end):
        for j in range(col_start, col_end):
            item = SquareItem()
            forced_by, _forces = init_vacuum((i, j))
            if clear_of_every_edge(i, j, FORCED_BY_REACH):
                item.forced_by = {tag_condition(condition) for condition in forced_by}
            else:
                item.forced_by = {tag_condition(condition) for condition in forced_by
                                   if all(on_board(member) for member in condition)}
            out[i - row_start, j - col_start] = item
    return out


# --- condition bookkeeping (moved here from bruteforce.py, 2026-12-17) ---

@lru_cache(maxsize=None)
def _forces_offsets():
    """The grouping half of init_vacuum's own forces(id_) computation,
    worked out once at the origin (0, 0) rather than once per id_ - see
    init_vacuum's own docstring for the underlying (T, c) -> B = -c logic;
    this is exactly that, with id_ fixed at (0, 0), so every B and every
    condition member here are themselves still plain offsets, not absolute
    positions yet.

    Translation-invariant, same reasoning as vacuum_condition_offsets' own
    caching: this grouping (which b_offsets exist, and which condition
    offsets belong to each) never depends on id_, only the final translation
    step does - so the expensive part (building the by-B groups from 228 raw
    (T, c) pairs) happens once, cached, and init_vacuum's own per-id_ work
    reduces to translating the already-grouped result, not rebuilding the
    grouping from scratch every time.

    Returns a set of (b_offset, condition_offsets) pairs, condition_offsets
    itself a frozenset of frozensets of (di, dj) offsets - the same shape
    forces(id_) has, just not yet translated by id_.
    """
    offsets = vacuum_condition_offsets()
    by_b_offset = {}
    for triple in offsets:
        for di, dj in triple:
            b_offset = (-di, -dj)
            condition_offset = frozenset((b_offset[0] + d2i, b_offset[1] + d2j)
                                          for d2i, d2j in triple)
            by_b_offset.setdefault(b_offset, set()).add(condition_offset)
    return {(b_offset, frozenset(condition_offsets))
            for b_offset, condition_offsets in by_b_offset.items()}


def init_vacuum(id_):
    """Compute (forced_by, forces) for id_ straight from the universal vacuum
    offset structure - id_'s own position is the only input, no other cell
    and no board shape involved.

    In the vacuum, every term is of the form (id_+c1, id_+c2, id_+c3) for one
    of conditions.vacuum_condition_offsets' own constant offset triples
    (c1, c2, c3) - forced_by(id_) is just that translation applied to every
    one of the 76 triples. forces(id_) is the same structure read backwards:
    id_ is a member of some other cell B's own forced_by triple T exactly
    when id_ = B + c for one of T's own offsets c, i.e. B = id_ - c - so
    every (T, c) pair contributes one (B, condition) entry, grouped by B
    (merged into one set when more than one (T, c) pair lands on the same B).
    That grouping is translation-invariant, so it's done once, at the origin,
    by _forces_offsets (cached) - forces(id_) here is just that cached result
    translated by id_, not rebuilt from the raw 228 (T, c) pairs every call.
    Confirmed against the full-board, cross-cell computation (initial_map +
    update_forces) for an interior id, and against the pre-caching version of
    this same function - identical sets every way.

    This is the unbounded, infinite-board version - it knows nothing about a
    real board's edges. A caller assembling an actual finite board (see
    conditions.initial_map) still has to filter out any term that would need
    an off-board id - same rule as before, drop the whole triple rather than
    just the off-board member (see initial_map's own docstring for why that
    matters) - init_vacuum does not do this filtering itself.

    Returns (forced_by, forces) as plain data - nothing here writes to any
    map; the caller decides whether and where to store them.
    """
    offsets = vacuum_condition_offsets()

    forced_by = {frozenset((id_[0] + di, id_[1] + dj) for di, dj in triple)
                 for triple in offsets}

    forces = set()
    for b_offset, condition_offsets in _forces_offsets():
        b = (id_[0] + b_offset[0], id_[1] + b_offset[1])
        conditions = frozenset(
            frozenset((id_[0] + di, id_[1] + dj) for di, dj in condition_offset)
            for condition_offset in condition_offsets)
        forces.add((b, conditions))

    return forced_by, forces


def update_forces(m):
    """Recompute every cell's .forces from the current .forced_by, in place -
    the reverse-index refresh SquareItem.forces's own docstring says nothing
    keeps automatic. Call this after anything that mutates .forced_by
    (compute_conditions, compute_eligibility both do, and both call this
    themselves at the end - see their own docstrings) if .forces needs to
    stay consistent with it.

    Full recompute, not incremental: every cell's .forces is cleared first,
    then rebuilt exactly as conditions.initial_map's own first build does -
    for every b and every one of its current .forced_by conditions, every
    member id a of that condition gets (b, conditions) added to a.forces
    (indexed by the plain id, not the (id, placement_status) pair - see
    SquareItem.forced_by's own docstring; the condition itself, tags and
    all, is what gets stored, unchanged), merging b's qualifying conditions
    together into one set when the same b reaches a via more than one of its
    own triples.
    """
    rows, cols = m.shape
    for i in range(rows):
        for j in range(cols):
            m[i, j].forces = set()

    by_cell = {}
    for i in range(rows):
        for j in range(cols):
            b = (i, j)
            for condition in m[b].forced_by:
                for a, _a_status in condition:
                    by_cell.setdefault(a, {}).setdefault(b, set()).add(condition)
    for a, forcing in by_cell.items():
        m[a].forces = {(b, frozenset(conditions)) for b, conditions in forcing.items()}


def retag_forced_by(m):
    """Refresh every .forced_by triple member's embedded placement_status to
    match that id's CURRENT m[id].placement_status, in place - same
    discipline as update_forces keeping .forces in sync with .forced_by (see
    its own docstring): nothing does this automatically when
    .placement_status changes elsewhere (e.g. test_context_tiles.
    mark_placement_cores, or compute_eligibility's own realm-relative
    overwrite), so call this explicitly afterward if the embedded tags need
    to reflect it. The ids themselves and the triple structure are
    untouched, only the status half of each (id, placement_status) pair is
    replaced. Calls update_forces(m) at the end, since .forces' own nested
    conditions are the same objects as .forced_by's - rebuilding .forced_by
    here makes them stale otherwise.
    """
    rows, cols = m.shape
    for i in range(rows):
        for j in range(cols):
            m[i, j].forced_by = {
                frozenset((member_id, m[member_id].placement_status)
                          for member_id, _old_status in condition)
                for condition in m[i, j].forced_by
            }
    update_forces(m)


def compute_conditions(m):
    """Drop or shrink every condition whose outcome has partly or fully
    settled, in place - the generalization, to n-ary conditions, of the old
    pipeline's own alert_chosen/alert_blocked reductions (reapplied here
    2026-10-22: "apply the old reductions").

    An element id is looked up as a cell index: m[id].state. A condition is
    false, and dropped entirely, if any of its elements is blocked - that
    placement can never happen. Otherwise, every element that is already
    chosen is removed from the condition (its own requirement is already
    satisfied, so it no longer needs tracking) - what remains is a smaller
    condition recording only what's still needed: a triple with one chosen
    element reduces to a pair, with two chosen elements reduces to a single.
    A single-element condition is exactly the old pipeline's own binary link
    (.forced_by1) as a special case - "we end up with something like our
    alerts, forces, forced_by, but more general" (the original design note
    this confirms). If every element was already chosen, the reduced
    condition is empty - the cell itself is forced, same as before, and the
    condition is dropped (not kept as an empty set). A condition with no
    blocked element and at least one element still free is kept, reduced to
    just its still-free elements.

    A cell that is already chosen or blocked has nothing left to be forced
    into, so all of its conditions are cleared.

    Mutates .forced_by, so update_forces(m) is called at the end to keep
    .forces consistent with it - see that function's own docstring.

    Returns the list of (row, col) positions of free cells that had a
    condition become fully true; placing them is left to the caller.
    """
    forced = []
    rows, cols = m.shape
    for i in range(rows):
        for j in range(cols):
            item = m[i, j]
            if item.state != StateEnum.free:
                item.forced_by.clear()
                continue
            became_true = False
            kept = set()
            for condition in item.forced_by:
                if any(m[pos].state == StateEnum.blocked for pos, _status in condition):
                    continue
                remaining = frozenset((pos, status) for pos, status in condition
                                       if m[pos].state != StateEnum.chosen)
                if not remaining:
                    became_true = True
                    continue
                kept.add(remaining)
            item.forced_by = kept
            if became_true:
                forced.append((i, j))
    update_forces(m)
    return forced
