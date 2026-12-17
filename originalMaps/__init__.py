"""The original maps - every board the algorithm starts from - and the
boundaries (margins, frames) they are built with (2026-12-17, Ivo: "Move
all creation and definition of original maps to a "originalMaps" folder
and import from there. Also the boundary creation functions").

- boundaries: margin rings (solid, zipper) and the framed board;
- seats: seats on state maps - filling open seats, holes, the board
  simulation of one placement;
- swept: the swept maps (solid and zipper frame), their placement cores;
- scenarios: the frozen area, solid and zipper margin;
- variants: hand-edited swept maps, board(key) / load(key).
"""
from originalMaps.boundaries import (margin_ring_positions, build_margin_free_map, build_zipper_margin_map, add_margin_ring, build_framed_map)
from originalMaps.seats import (DIAGONALS, state_only, real_block, is_seat, simulate_forced, seat_block, fill_open_seats, find_holes, place_square)
from originalMaps.swept import (SWEPT_SEEDS, placement_core_indices, mark_placement_cores, place_chessboard_cores, build_swept_map, completable_swept_map, swept_interior, zipper_swept_map)
from originalMaps.scenarios import (frozen_area_map, ZIPPER_INTERIOR, ZIPPER_ORIGIN, zipper_area_map)
from originalMaps.variants import (apply_edits, VARIANTS, board, load)

__all__ = [
    "margin_ring_positions",
    "build_margin_free_map",
    "build_zipper_margin_map",
    "add_margin_ring",
    "build_framed_map",
    "DIAGONALS",
    "state_only",
    "real_block",
    "is_seat",
    "simulate_forced",
    "seat_block",
    "fill_open_seats",
    "find_holes",
    "place_square",
    "SWEPT_SEEDS",
    "placement_core_indices",
    "mark_placement_cores",
    "place_chessboard_cores",
    "build_swept_map",
    "completable_swept_map",
    "swept_interior",
    "zipper_swept_map",
    "frozen_area_map",
    "ZIPPER_INTERIOR",
    "ZIPPER_ORIGIN",
    "zipper_area_map",
    "apply_edits",
    "VARIANTS",
    "board",
    "load",
]
