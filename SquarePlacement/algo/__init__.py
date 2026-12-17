"""The new algorithm (collected here 2026-12-17, Ivo: "in SquarePlacement
create an "algo" folder and ensure everything needed for the new algo is in
there").

- map_of_squares: the cell (SquareItem), StateEnum, InvalidTilingError.
- conditions: the conditions of a map (.forced_by: single, pair, triple),
  computed from .state.
- cores: the pyramid - DeviceMemory, Base / Upstream / Downstream steps,
  Pyramid (the CPU main): n-ary steps 1 + 2 (nary_step1), the seat rule
  (fill_seats), the block-explicit pass.
- seats: the seat rule on state maps (fill_open_seats, find_holes, ...).
- placement: the placement loop - superlattice phases, converge / select /
  place, run until the tiling is complete.
- new_closure: the algorithm in the shape of the old do_closure (close,
  close_sequential) for the old test maps.

Outside: oracle/ (repo root) - placement's dead-block check
(oracle.dead_block_checker, the lookahead) comes from there; originalMaps/
builds the input maps, display/ draws them.
Import as algo.<module> (SquarePlacement on the path).
"""
