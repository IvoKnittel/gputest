"""Hand-edited variants of the swept maps and one loader for every board key
(moved here 2026-12-17 from make_original_map_page; board/load replace
make_nary_step1_page.board, test_nary_step1._board and
make_random_tiling_page.load).
"""
import numpy as np

from algo.map_of_squares import StateEnum as S
from originalMaps.swept import completable_swept_map, zipper_swept_map


def apply_edits(raw, edits):
    """Hand edits of a map (Ivo, 2026-12-10): {cell: "free" | "chosen"};
    then every non-chosen cell is blocked iff a diagonal neighbour is chosen
    (the invariant the swept maps satisfy)."""
    for x, s in edits.items():
        raw[x].state = S.chosen if s == "chosen" else S.free
    R, C = raw.shape
    for x in np.ndindex(raw.shape):
        if raw[x].state == S.chosen:
            continue
        hit = any(raw[x[0] + a, x[1] + b].state == S.chosen
                  for a in (-1, 1) for b in (-1, 1) if 0 <= x[0] + a < R and 0 <= x[1] + b < C)
        raw[x].state = S.blocked if hit else S.free


# variant pages: key -> (seed, hand edits)
VARIANTS = {"23e": (23, {(7, 6): "free", (7, 4): "chosen", (7, 8): "chosen"})}


def board(key):
    """(states, shape) of a swept map: a seed (completable_swept_map(7, 3,
    seed)) or a variant key (VARIANTS)."""
    seed, edits = VARIANTS.get(key, (key, None))
    raw = completable_swept_map(7, 3, seed)[0]
    if edits:
        apply_edits(raw, edits)
    return {i: raw[i].state for i in np.ndindex(raw.shape)}, raw.shape


def load(key):
    """(states, shape, interior or None) of any board key: a swept map seed
    or variant (board), or "z<seed>" - the zipper swept map with its actual
    map as interior."""
    if isinstance(key, str) and key.startswith("z"):
        raw, _filled, interior = zipper_swept_map(int(key[1:]))
        return {i: raw[i].state for i in np.ndindex(raw.shape)}, raw.shape, interior
    st, shape = board(key)
    return st, shape, None
