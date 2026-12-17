"""The 2x2 blocks that need covering, and the dead-block check
(2026-12-17)."""
from algo.map_of_squares import StateEnum as S
from oracle.forcing import ConditionIndex


def real_blocks(shape, interior=None):
    """Upper-left corners of the 2x2 blocks that need covering: all blocks,
    or with interior ((r0, r1), (c0, c1)) (the actual map's cells, ends
    exclusive) those on the actual map's pixels (Base.restrict_to_real_map)."""
    rows, cols = shape
    if interior is None:
        return [(r, c) for r in range(rows - 1) for c in range(cols - 1)]
    (r0, r1), (c0, c1) = interior
    return [(r, c) for r in range(max(0, r0 - 1), min(rows - 1, r1)) for c in range(max(0, c0 - 1), min(cols - 1, c1))]


def open_real_blocks(st, shape, interior=None):
    """The real blocks with no chosen corner."""
    return [(r, c) for r, c in real_blocks(shape, interior)
            if not any(st[(r + a, c + b)] == S.chosen for a in (0, 1) for b in (0, 1))]


def dead_block_checker(m, st, shape, interior=None):
    """Dead-block check (Ivo, 2026-12-17): dead(selection) -> the open blocks
    (no chosen corner in the map or among the cells the selection forces)
    none of whose corners is eligible given the selection - a free corner
    is eligible if adding it to the selection forces no two cells blocking
    each other (the closure over all conditions of the map m; every free
    cell, not only candidates). "contradiction" if the selection itself is
    contradictory. A one-level case split: the block needs one of its
    corners, each corner is tried. Not always enough (zipper map z5)."""
    index = ConditionIndex(m, st)
    open_blocks = [[(r + a, c + b) for a in (0, 1) for b in (0, 1)] for r, c in open_real_blocks(st, shape, interior)]

    def dead(selection):
        forced = index.closure(selection)
        if forced is None:
            return "contradiction"
        alive = {}
        out = []
        for cs in open_blocks:
            if any(x in forced for x in cs):
                continue
            ok = False
            for x in cs:
                if st[x] != S.free:
                    continue
                if x not in alive:
                    alive[x] = index.closure([x], forced) is not None
                if alive[x]:
                    ok = True
                    break
            if not ok:
                out.append(cs[0])
        return out
    return dead
