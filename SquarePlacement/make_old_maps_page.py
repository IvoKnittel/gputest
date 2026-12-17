"""The maps of the old test suite (oldAlgo/) run with the new algorithm,
shown with the old display (2026-12-17, Ivo: "Now run the maps of the old
test suite with the new also. Use the old display showing only .state. Keep
the sequential placement by leaving placement tiles empty. Skip tiles with
no placement. Don't show empty tests. Keep asserts concerning .state").

Every do_closure(m, pos) of an old test becomes
new_closure.close_sequential(states, shape, pos): pos chosen directly (no
placement tiles), then the seat rule and the block-explicit pass. Each stage
that changed .state is one panel of display.display_closure_step (the old
display, .state only) - free/chosen/blocked, pos framed red, the cells the
stage changed framed yellow. Stages that change nothing are skipped, and a
test with no panel at all is left out. The old tests' asserts on .state (and
on rejections) are checked; asserts on links/alerts/path ids are dropped.

Writes old_maps_new_algo.html into OUT_DIR (html_out/blocking); the asserts
also run under pytest, without rendering (test_old_maps_new_algo.py).
"""
import base64
import io
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algo.map_of_squares import StateEnum, InvalidTilingError
from representation import build_map_of_squares, map_of_squares_from_array
from display import display_closure_step, is_realmap_cover_complete, RealSpaceMargin, map_from_states
from originalMaps import build_margin_free_map, margin_ring_positions, place_square
from algo.new_closure import states_of, close_sequential, chosen
from make_nary_step1_page import OUT_DIR

# test_utils.ROI_MARGIN / MARGIN of the old suite: crop the outer chosen ring
# of build_margin_free_map, colour the margin in real space
ROI_MARGIN = 1
MARGIN = RealSpaceMargin(width=2)


class Run:
    """One old test: its map, its panels, its checked asserts."""

    def __init__(self, name, source, m, margin=None, roi_margin=0, show_real=True):
        self.name, self.source = name, source
        self.shape = m.shape
        self.st = states_of(m)
        self.margin, self.roi_margin, self.show_real = margin, roi_margin, show_real
        self.panels = []        # (title, png base64)
        self.asserts = []       # text of each assert that held

    render = True       # False: record the titles only (test_old_maps_new_algo)

    def panel(self, title, st, pos=None, before=None, title_color=None):
        if not Run.render:
            self.panels.append((title, None))
            return
        m = map_from_states(st, self.shape)
        newly_chosen = newly_blocked = None
        if before is not None:
            newly_chosen = [x for x in st if st[x] == StateEnum.chosen and before[x] != StateEnum.chosen]
            newly_blocked = [x for x in st if st[x] == StateEnum.blocked and before[x] != StateEnum.blocked]
        shown = []
        plt.show = lambda *a, **k: shown.append(plt.gcf())
        display_closure_step(m, pos=pos, title=title, show_real=self.show_real,
                             colormap=np.zeros((*self.shape, 3)), margin=self.margin,
                             roi_margin=self.roi_margin, newly_blocked=newly_blocked,
                             newly_chosen=newly_chosen, title_color=title_color)
        fig = shown[-1] if shown else plt.gcf()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=70, bbox_inches="tight")
        plt.close("all")
        self.panels.append((title, base64.b64encode(buf.getvalue()).decode()))

    def initial(self, title="initial map"):
        self.panel(title, self.st)

    def close(self, pos=None, title=""):
        """do_closure(m, pos, title): one panel per stage that changed .state."""
        head = f"{title}: " if title else ""
        stages = close_sequential(self.st, self.shape, pos)
        for label, st, p in stages:
            self.panel(head + label, st, pos=p, before=self.st)
            self.st = st

    def rejected(self, pos=None, title=""):
        """do_closure expected to raise InvalidTilingError: shown in red."""
        try:
            self.close(pos, title)
        except InvalidTilingError as e:
            st = getattr(e, "states", self.st)
            self.panel(f"{title + ': ' if title else ''}{'' if pos is None else f'{pos} '}rejected - {e}",
                       st, pos=pos, before=self.st, title_color="red")
            return e
        return None

    def check(self, cond, text):
        assert cond, f"{self.name}: {text}"
        self.asserts.append(text)


def grid_map(grid):
    return map_of_squares_from_array(np.array(grid))


def placed(m, cells):
    for c in cells:
        place_square(m, c)
    return m


FAN_IN = [[0] * 10, [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]] + [[0] * 10] * 3 \
    + [[0, 0, 0, 0, 0, 0, 0, 1, 0, 0]] * 4 + [[0] * 10]
SEAT_FROM_TWO = [[0] * 12 for _ in range(12)]
SEAT_FROM_TWO[5][1] = SEAT_FROM_TWO[8][3] = 1


def runs():
    out = []

    # --- test_simple_situations ---------------------------------------------
    g = np.zeros((7, 7), dtype=int)
    g[1, 4] = g[4, 4] = 1
    r = Run("test_rectangle", "test_simple_situations", map_of_squares_from_array(g))
    r.close()
    out.append(r)

    # --- test_complex_graphs ------------------------------------------------
    r = Run("test_line", "test_complex_graphs",
            placed(build_map_of_squares(11, 10), [(6, 1), (9, 4), (4, 3), (7, 6), (2, 5), (5, 8)]))
    r.close()
    out.append(r)

    g = np.zeros((10, 10), dtype=int)
    for c in [(1, 4), (4, 1), (4, 7), (7, 4)]:
        g[c] = 1
    r = Run("test_tree_fan_out", "test_complex_graphs", map_of_squares_from_array(g))
    r.close()
    out.append(r)

    r = Run("test_tree_fan_in", "test_complex_graphs", grid_map(FAN_IN))
    r.close()
    start = dict(r.st)
    r.close((6, 4), "fan-in forced via (6, 4)")
    r.check(r.st[(3, 3)] == StateEnum.chosen, "via (6, 4): (3, 3).state == chosen")
    r.st = start
    r.close((2, 1), "fan-in forced via (2, 1) (fresh copy)")
    r.check(r.st[(3, 3)] == StateEnum.chosen, "via (2, 1): (3, 3).state == chosen")
    out.append(r)

    r = Run("test_cycle_unidirectional_bidirectional", "test_complex_graphs", build_map_of_squares(12, 12))
    for k, p in enumerate([(2, 2), (3, 5), (5, 1), (6, 4)], 1):
        r.close(p, f"round {k}")
    out.append(r)

    g = np.zeros((10, 10), dtype=int)
    g[0, 6] = g[3, 7] = 1
    r = Run("test_line_into_eye", "test_complex_graphs", map_of_squares_from_array(g))
    r.close()
    before = chosen(r.st)
    r.close((1, 4), "line into cycle")
    r.check(chosen(r.st) - before == {(1, 4), (1, 6), (1, 8)},
            "placing (1, 4) chooses exactly {(1, 4), (1, 6), (1, 8)}")
    out.append(r)

    g = np.zeros((10, 10), dtype=int)
    for c in [(1, 5), (1, 7), (4, 2), (4, 6)]:
        g[c] = 1
    r = Run("test_eye_outwards", "test_complex_graphs", map_of_squares_from_array(g))
    r.close()
    r.close((1, 2), "cycle line outwards")
    out.append(r)

    # --- test_impossible ----------------------------------------------------
    r = Run("test_pinwheel", "test_impossible", build_map_of_squares(9, 9))
    for k, p in enumerate([(3, 3), (4, 5), (6, 4)], 1):
        r.close(p, f"round {k}")
    r.check(r.rejected((5, 2), "round 4") is not None, "(5, 2) is rejected outright")
    out.append(r)

    for name, cells in [("test_show_other_full_2x2", [(3, 3), (4, 3), (5, 6), (6, 6)]),
                        ("test_corner_and_interior_dominoes", [(0, 0), (1, 0), (5, 4), (5, 5)])]:
        r = Run(name, "test_impossible", placed(build_map_of_squares(9, 9), cells))
        r.initial()
        r.rejected(None, "closure")
        out.append(r)

    for name, seq in [("test_try_3x3_hole1", [(5, 2), (6, 2), (5, 8), (6, 8), (3, 4), (3, 5)]),
                      ("test_try_3x3_hole2", [(5, 2), (6, 2), (5, 8), (6, 8), (8, 6), (2, 4), (8, 5)]),
                      ("test_try_3x3_hole3", [(3, 5), (6, 2), (5, 8), (9, 5), (5, 2), (3, 6), (9, 4),
                                              (6, 8), (7, 5)])]:
        r = Run(name, "test_impossible", build_map_of_squares(12, 12))
        for k, p in enumerate(seq, 1):
            if r.st[p] != StateEnum.free:
                r.panel(f"round {k}: {p} is no longer free - skipped", r.st, pos=p, title_color="red")
                continue
            if r.rejected(p, f"round {k}") is not None:
                break
        out.append(r)

    # --- test_margins -------------------------------------------------------
    for n, name in [(2, "test_margin_free_3x3realmap"), (3, "test_margin_free_4x4realmap"),
                    (4, "test_margin_free_5x5realmap"), (5, "test_margin_free_6x6realmap")]:
        r = Run(name, "test_margins", build_margin_free_map(n), margin=MARGIN, roi_margin=ROI_MARGIN)
        if n % 2 == 0:
            r.check(r.rejected(None, f"margin {n}x{n}: initial closure") is not None,
                    "initial closure is rejected outright")
        else:
            r.close(None, f"margin {n}x{n}: initial closure")
            rng = random.Random(0)
            success = False
            for k in range(8):
                free = sorted(x for x, s in r.st.items() if s == StateEnum.free)
                if not free:
                    break
                r.close(rng.choice(free), f"margin {n}x{n}: random placement {k + 1}")
                if is_realmap_cover_complete(map_from_states(r.st, r.shape), margin=2):
                    success = True
                    break
            r.check(success, "the real map is covered within 8 random placements (random.Random(0))")
        out.append(r)

    # --- test_complex_blocked_links -----------------------------------------
    r = Run("test_two_forced_cells_block_each_other (= test_get_and_set_blocked_links_marks_blocked_tmp)",
            "test_complex_blocked_links",
            placed(build_margin_free_map(10), [(5, 8), (6, 8), (9, 4), (9, 5)]),
            margin=MARGIN, roi_margin=ROI_MARGIN)
    r.initial()
    r.close()
    ring = set(margin_ring_positions(*r.shape))
    r.check(chosen(r.st) - ring == {(5, 8), (6, 8), (9, 4), (9, 5), (2, 2), (2, 11), (7, 6), (11, 2), (11, 11)},
            "chosen minus margin == the 4 placed + seats (2,2), (2,11), (7,6), (11,2), (11,11)")
    r.check(all(r.st[c] == StateEnum.blocked for c in [(3, 3), (3, 10), (6, 3), (6, 5), (8, 7), (10, 10)]),
            "(3,3), (3,10), (6,3), (6,5), (8,7), (10,10) all blocked")
    again = close_sequential(r.st, r.shape)
    r.check(not again, "closure redone changes nothing")
    out.append(r)

    # --- test_sudden_appearance ---------------------------------------------
    r = Run("test_seat_from_two_alert_blocked", "test_sudden_appearance", grid_map(SEAT_FROM_TWO))
    r.close(None, "initial")
    r.close((5, 4), "round 1")
    r.check(r.st[(7, 5)] == StateEnum.chosen, "(7, 5).state == chosen")
    out.append(r)

    r = Run("test_frozen_area", "test_sudden_appearance", build_margin_free_map(9))
    r.close((5, 5), "round 1")
    r.close((6, 5), "round 2")
    r.close((7, 8), "round 3")
    r.check(r.st[(9, 8)] == StateEnum.chosen, "(9, 8).state == chosen")
    out.append(r)

    # --- test_closure_refactor (maps only; its asserts are all on links) ----
    g = np.zeros((10, 8), dtype=int)
    g[5, 1] = g[8, 1] = 1
    r = Run("test_window_radius_must_be_3_not_2", "test_closure_refactor", map_of_squares_from_array(g))
    r.close()
    out.append(r)
    return out


def main():
    rs = runs()
    shown = [r for r in rs if r.panels and not (len(r.panels) == 1 and r.panels[0][0] == "initial map")]
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>Old test maps, new algorithm</title>",
             "<style>body{font-family:sans-serif;margin:2em;max-width:1400px}"
             "h2{margin-top:2em;border-top:1px solid #ccc;padding-top:.5em}"
             ".src{color:#666;font-size:90%}.ok{color:#080}"
             "figure{display:inline-block;margin:.4em;vertical-align:top}"
             "figcaption{font-size:80%;max-width:640px}</style></head><body>",
             "<h1>Old test maps, new algorithm</h1>",
             "<p>Each <code>do_closure(m, pos)</code> of the old suite (oldAlgo/) is "
             "<code>new_closure.close_sequential</code>: pos chosen directly - placement tiles empty - "
             "then the seat rule and the block-explicit pass. One panel per stage that changed "
             ".state (old display, .state only: red frame = pos, yellow = cells the stage changed). "
             "Stages without change are skipped; tests without any panel are left out: "
             + ", ".join(r.name for r in rs if r not in shown) + ". "
             "The old asserts on .state are checked (green); asserts on links/alerts are dropped. "
             "tests_generated.py is not shown - it repeats the other old tests.</p>"]
    for r in shown:
        parts.append(f"<h2>{r.name}</h2><div class='src'>oldAlgo/{r.source}.py</div>")
        for a in r.asserts:
            parts.append(f"<div class='ok'>&#10003; {a}</div>")
        for title, png in r.panels:
            parts.append(f"<figure><img src='data:image/png;base64,{png}'><figcaption>{title}</figcaption></figure>")
    parts.append("</body></html>")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "old_maps_new_algo.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    print(path)
    for r in rs:
        print(f"{r.name}: {len(r.panels)} panels, {len(r.asserts)} asserts held")


if __name__ == "__main__":
    main()
