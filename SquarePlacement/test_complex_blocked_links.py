"""Two forced cells that block each other, inside the solid margin -
rewritten for the new algorithm (2026-12-17; the old version, which looked
at the old pipeline's get_blocked_links / dissolve_blocked_paths and
path_ids, is in oldAlgo/test_complex_blocked_links.py).

A 10x10 free core in originalMaps.build_margin_free_map(10), with the
dominoes (5,8)/(6,8) and (9,4)/(9,5) placed. The old pipeline blocked six
self-contradicting cells - (3,3), (3,10), (6,3), (6,5), (8,7), (10,10) -
and filled five seats. The new algorithm reaches the same map: the seat
rule fills the four corner seats first (blocking (3,3), (3,10), (10,10)),
then the block-explicit pass refutes (6,3), (6,5), (8,7) - cells that
force two cells blocking each other - and the seat (7,6) follows.
"""
from algo import new_closure as N
from algo.map_of_squares import StateEnum as S
from originalMaps import build_margin_free_map, margin_ring_positions

DOMINOES = [(5, 8), (6, 8), (9, 4), (9, 5)]
SIX = [(3, 3), (3, 10), (6, 3), (6, 5), (8, 7), (10, 10)]


def _board():
    m = build_margin_free_map(10)
    return N.place(N.states_of(m), m.shape, DOMINOES), m.shape


def test_two_forced_cells_block_each_other():
    """The settled board: the dominoes plus five seats chosen (the margin
    ring excluded); closing it again changes nothing."""
    st0, shape = _board()
    st = N.close(st0, shape)
    margin = set(margin_ring_positions(*shape))
    assert N.chosen(st) - margin == {(5, 8), (6, 8), (9, 4), (9, 5),
                                     (2, 2), (2, 11), (7, 6), (11, 2), (11, 11)}
    assert N.close(st, shape) == st


def test_get_and_set_blocked_links_marks_blocked_tmp():
    """The six cells the old pipeline blocked as self-contradicting are
    blocked; (6, 3) - the one no new seat borders, which only the
    contradiction check could catch - is refuted by the block-explicit
    pass, together with (6, 5) and (8, 7)."""
    st0, shape = _board()
    refuted = set()
    st = N.close(st0, shape, refuted=refuted)
    assert all(st[c] == S.blocked for c in SIX)
    assert refuted == {(6, 3), (6, 5), (8, 7)}
