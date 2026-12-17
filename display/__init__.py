"""The display for the new algorithm (2026-12-17, Ivo: "Copy the old display
functions and move them into a "display" folder. There remove everything not
needed for the new algo"). Copied from SquarePlacement/representation.py,
which stays as it is for oldAlgo/.

- maps: the map of squares panel and the real-space panel of one map
  (display_closure_step, state only), real_space_map,
  is_realmap_cover_complete, RealSpaceMargin, the colours.

Dropped from the old display: the alert overlay (.alert_blocked /
.alert_chosen colours), the .forced_by1 link arrows (show_links), the
.rectangle (domino) colour pairing - none of these exist in the new
algorithm - and the map builders (build_map_of_squares,
map_of_squares_from_array, place_blocked_squares), which are no display.
"""
from display.maps import (FREE_COLOR, CHOSEN_COLOR, BLOCKED_COLOR, MARGIN_COLOR,
                          RealSpaceMargin, real_space_map, is_realmap_cover_complete,
                          map_from_states, display_closure_step)

__all__ = ["FREE_COLOR", "CHOSEN_COLOR", "BLOCKED_COLOR", "MARGIN_COLOR",
           "RealSpaceMargin", "real_space_map", "is_realmap_cover_complete",
           "map_from_states", "display_closure_step"]
