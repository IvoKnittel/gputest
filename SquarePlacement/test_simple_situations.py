"""Minimal single-scenario situation, rewritten for the new algorithm
(2026-12-17; the old version, run through closure.do_closure, is in
oldAlgo/test_simple_situations.py). new_closure.close is the new algorithm in
do_closure's shape: pyramid forcing, seat rule, block-explicit pass.
"""
from algo import new_closure as N


def test_rectangle():
    """Two chosen cells, (1, 4) and (4, 4), block the vertically stacked pair
    (2, 3) / (3, 3) - the minimal input that gets a seat started (see
    docs/rose_cascades_and_holes/README.md, "Where a seat comes from"). The
    closure places nothing more and the map stays valid - what the old
    pipeline produced too."""
    shape = (7, 7)
    st = N.from_grid([(1, 4), (4, 4)], shape)
    after = N.close(st, shape)
    assert after == st
