"""The maps of the old test suite run with the new algorithm, sequential
placement (make_old_maps_page.runs): the old asserts on .state and on
rejections, without rendering the panels."""
import make_old_maps_page as page


def test_old_maps_new_algo():
    page.Run.render = False
    try:
        runs = page.runs()
    finally:
        page.Run.render = True
    empty = {r.name for r in runs if not r.panels}
    assert empty == {"test_rectangle", "test_line", "test_tree_fan_out",
                     "test_window_radius_must_be_3_not_2"}
    assert sum(len(r.asserts) for r in runs) == 13
