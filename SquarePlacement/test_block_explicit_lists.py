"""The fan-out list and the matching of the block-explicit pass, case by case
(2026-11-29): one test per case of html_out/blocking/block_explicit_fanout.html
(FA*, FB*) and html_out/blocking/block_explicit_matching.html (MA*, MB*, MC*).

Each case is a hand-built map whose only conditions are single links
(forcer -> forced, like test_upstream_forced_by.build_map): the cells the
links name are free, every other cell is blocked - so the only blocking
pairs are the ones a case means (each test asserts them). The schematics are
realised on 3x3 base tiles:
- 9x9: one supertile, the whole map (C is the top). Its children: NW rows
  0-2 cols 0-2, N cols 3-5, NE cols 6-8; W, Ctr, E rows 3-5; SW, S, SE rows
  6-8.
- 9x18: two supertiles side by side, C1 (cols 0-8) and C2 (cols 9-17), under
  a top at level 2 - for the cases that need a realm below the top.
Pyramid.block_explicit_analysis runs one round on these conditions (no
init_map: that would derive the conditions from the states).
"""
import numpy as np

from algo.conditions import update_forces
from algo.cores import Pyramid, DeviceMemory, Upstream
from algo.map_of_squares import SquareItem, StateEnum as S, PlacementStatus


def run(shape, links):
    """One analysis round on a map with only `links` ((forcer, forced)
    pairs) as conditions. Returns (mem, refuted)."""
    free = {c for link in links for c in link}
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = S.free if idx in free else S.blocked
    for a, b in links:
        m[b].forced_by.add(frozenset({(a, PlacementStatus.unknown)}))
    update_forces(m)
    Pyramid.set_placement_tiles((), 3, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, 3)
    return mem, Pyramid.block_explicit_analysis(mem)


def diagonal_pairs(links):
    cells = {c for link in links for c in link}
    return {(a, b) for a in cells for b in cells
            if a < b and abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1}


def tile(mem, cell):
    return mem.pyramid[0][cell[0] // 3, cell[1] // 3]


def core(mem, level, cell):
    """The CoreItem of `level` whose realm holds `cell`."""
    k = 3 ** (level + 1)
    return mem.pyramid[level][cell[0] // k, cell[1] // k]


def top(mem):
    return mem.pyramid[-1][0, 0]


# --- the fan-out list: base (block_explicit_fanout.html, F-A) --------------------

def test_fanout_inside_tile():
    """FA1: x's chain stays inside Ctr - its ids are the cells it reaches;
    no exit, so it is not carried above Ctr."""
    x, s1, s2 = (3, 3), (3, 5), (5, 5)
    links = [(x, s1), (s1, s2)]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 18), links)
    assert tile(mem, x).explicit_fanout[x] == {x, s1, s2}
    assert x not in core(mem, 1, x).explicit_fanout


def test_fanout_one_exit():
    """FA2: w is the last cell of Ctr on x's chain and links out: an exit
    cell of Ctr, and one of x's ids."""
    x, s1, w, y = (4, 3), (4, 4), (4, 5), (4, 6)
    links = [(x, s1), (s1, w), (w, y)]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 9), links)
    assert tile(mem, x).explicit_fanout[x] == {x, s1, w}
    assert tile(mem, x).explicit_exits == {w: {y}}


def test_fanout_split_in_tile():
    """FA3: x's chain splits at s into two exits w1 (to N) and w2 (to E)."""
    x, s, w1, w2 = (5, 3), (3, 3), (3, 5), (5, 5)
    links = [(x, s), (s, w1), (w1, (2, 5)), (s, w2), (w2, (5, 6))]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 9), links)
    t = tile(mem, x)
    assert t.explicit_fanout[x] == {x, s, w1, w2}
    assert t.explicit_fanout[s] == {s, w1, w2}
    assert set(t.explicit_exits) == {w1, w2}


def test_fanout_split_at_handover():
    """FA4: w, x's one exit cell, links into E and into S - one id, two exit
    links; the split shows one level up, where both tiles have a branch from w."""
    x, w, e, s = (3, 3), (5, 5), (4, 7), (7, 4)
    links = [(x, w), (w, e), (w, s)]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 9), links)
    assert tile(mem, x).explicit_fanout[x] == {x, w}
    assert tile(mem, x).explicit_exits[w] == {e, s}
    assert w in {a for a, _b, _c in tile(mem, e).links}
    assert w in {a for a, _b, _c in tile(mem, s).links}


def test_fanout_rejoin():
    """FA5: two branches of x meet again at m; the ids are a set."""
    x, s1, s2, m = (3, 3), (3, 5), (5, 3), (5, 5)
    links = [(x, s1), (x, s2), (s1, m), (s2, m), (m, (5, 6))]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 9), links)
    assert tile(mem, x).explicit_fanout[x] == {x, s1, s2, m}


def test_fanout_forces_nothing():
    """FA6: a free cell that forces nothing has itself as its only id."""
    x, y = (4, 4), (0, 0)                 # y -> x only makes both cells free
    mem, refuted = run((9, 9), [(y, x)])
    assert tile(mem, x).explicit_fanout[x] == {x}
    assert x not in refuted


def test_fanout_on_origin_branch():
    """FA7: x lies on u's branch; it is listed with its own ids."""
    from algo.cores import Base
    u, c1, x, s, y = (4, 2), (4, 3), (4, 4), (4, 5), (4, 6)
    links = [(u, c1), (c1, x), (x, s), (s, y)]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 9), links)
    assert tile(mem, x).explicit_fanout[x] == {x, s}
    assert Base.branch_reach(tile(mem, x))[u] == {c1, x, s}


# --- the fan-out list: up (F-B) -------------------------------------------------

def test_fanout_walk_through_sibling():
    """FB1: x's ids end at w1 in Ctr of C1; the walk goes on through E to
    w2, the last cell of C1 on the chain: C1 keeps w2."""
    x, w1, e1, w2, y = (4, 4), (4, 5), (4, 6), (4, 8), (4, 9)
    links = [(x, w1), (w1, e1), (e1, w2), (w2, y)]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 18), links)
    assert tile(mem, x).explicit_fanout[x] >= {x, w1}
    assert core(mem, 1, x).explicit_fanout[x] == {w2}


def test_fanout_dropped_inside_C():
    """FB2: x's chain ends inside C1: after C1's matching x is dropped."""
    x, w1 = (4, 4), (4, 5)
    links = [(x, w1), (w1, (4, 6)), ((4, 6), (4, 7))]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 18), links)
    assert x in tile(mem, x).explicit_fanout
    assert x not in core(mem, 1, x).explicit_fanout


def test_fanout_leave_and_return():
    """FB3: x's chain leaves C1 at w, runs through C2 and comes back at e.
    C1 keeps w; one level up the walk from w reaches e."""
    x, w, r, e, back = (4, 4), (4, 8), (4, 9), (6, 10), (7, 8)
    links = [(x, (4, 5)), ((4, 5), (4, 6)), ((4, 6), w), (w, r), (r, e), (e, back)]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 18), links)
    c1 = core(mem, 1, x)
    assert c1.explicit_fanout[x] == {w}
    assert {w, e} <= Upstream.fanout_visits(top(mem), {x: c1.explicit_fanout[x]})[x]


def test_fanout_two_exits_of_C():
    """FB4: x's chain leaves C1 twice: both exit cells are carried."""
    x = (4, 4)
    links = [(x, (3, 6)), ((3, 6), (3, 8)), ((3, 8), (3, 9)),
             (x, (5, 6)), ((5, 6), (5, 8)), ((5, 8), (5, 9))]
    assert diagonal_pairs(links) == set()
    mem, _ = run((9, 18), links)
    assert core(mem, 1, x).explicit_fanout[x] == {(3, 8), (5, 8)}


# --- matching: what refutes (block_explicit_matching.html, M-A) ----------------

def test_match_two_branches():
    """MA1: x's chain forks at f into a and b: x and f are refuted at base;
    a and b each reach one side only."""
    x, f, a, b = (5, 3), (5, 5), (3, 4), (4, 5)
    links = [(x, f), (f, a), (f, b)]
    assert diagonal_pairs(links) == {(a, b)}
    mem, refuted = run((9, 9), links)
    assert set(refuted) == {x, f}
    assert {x, f} <= set(tile(mem, x).explicit_refuted)          # found at base
    assert tile(mem, x).explicit_blocked[(a, b)] == ({a}, {b})


def test_match_chain_through_both():
    """MA2: no fork - a's own chain goes on to b. a and everything upstream
    of it are refuted; c and b, downstream of a, are not."""
    x, s, a, c, b = (5, 3), (5, 5), (3, 4), (3, 3), (4, 5)
    links = [(x, s), (s, a), (a, c), (c, b)]
    assert diagonal_pairs(links) == {(a, b)}
    _mem, refuted = run((9, 9), links)
    assert set(refuted) == {x, s, a}


def test_match_alias_both_sides():
    """MA3: w links into N (to a) and into W (to b), a and b diagonal across
    the corner: w is the origin of both branches - on both sides once the
    halves join, refuted; x by its walk from w."""
    x, w, a, b = (5, 5), (3, 3), (2, 3), (3, 2)
    links = [(x, w), (w, a), (w, b)]
    assert diagonal_pairs(links) == {(a, b)}
    mem, refuted = run((9, 9), links)
    assert tile(mem, a).explicit_blocked[(a, b)] == ({a, w}, None)
    assert tile(mem, b).explicit_blocked[(a, b)] == (None, {b, w})
    assert set(refuted) == {w, x}


def test_match_origin_after_lift():
    """MA4: o (in C1) is C2's origin; its chain forks in C2 at f into a and b
    in N of C2. t and f are matched inside C2, o after lifting - and relayed
    to its own tile in C1."""
    o, t, f, a, b = (4, 8), (4, 10), (4, 13), (1, 12), (2, 13)
    links = [(o, t), (t, f), (f, a), (f, b)]
    assert diagonal_pairs(links) == {(a, b)}
    mem, refuted = run((9, 18), links)
    assert set(refuted) == {o, t, f}
    assert {o, t, f} <= set(core(mem, 1, f).explicit_refuted)
    assert o in tile(mem, o).block_explicit                     # relayed to C1


def test_match_after_join():
    """MA5: a lies in NW of C2, b in N of C2: no child holds the entry. C2
    joins the halves, then f (on both sides) and o (after lifting) match."""
    o, f, a, b = (4, 8), (4, 10), (1, 11), (2, 12)
    links = [(o, f), (f, a), (f, b)]
    assert diagonal_pairs(links) == {(a, b)}
    mem, refuted = run((9, 18), links)
    assert tile(mem, a).explicit_blocked[(a, b)][1] is None
    assert tile(mem, b).explicit_blocked[(a, b)][0] is None
    assert set(refuted) == {o, f}


# --- matching: what does not refute (M-B) --------------------------------------

def test_no_match_one_side_from_outside():
    """MB1: o (outside C2) forces a, x (inside C2) forces b: nothing forces
    both. x stays eligible; after lifting b's side is empty: dropped."""
    o, a, x, b = (4, 8), (1, 12), (4, 13), (2, 13)
    links = [(o, a), (x, b)]
    assert diagonal_pairs(links) == {(a, b)}
    mem, refuted = run((9, 18), links)
    assert refuted == {}
    assert (a, b) not in core(mem, 1, a).explicit_blocked


def test_no_match_two_cells():
    """MB2: x1 forces a, x2 forces b - each alone is fine."""
    x1, x2, a, b = (4, 3), (5, 5), (1, 4), (2, 5)
    links = [(x1, a), (x2, b)]
    assert diagonal_pairs(links) == {(a, b)}
    _mem, refuted = run((9, 9), links)
    assert refuted == {}


# --- matching: where the match happens (M-C) -----------------------------------

def test_match_waits_for_half():
    """MC1: a in W, b in Ctr. In W b's side is None: no match at base. The
    parent joins the halves: x and f match there."""
    x, f, a, y, b = (5, 0), (4, 0), (3, 2), (5, 5), (4, 3)
    links = [(x, f), (f, a), (f, y), (y, b)]
    assert diagonal_pairs(links) == {(a, b)}
    mem, refuted = run((9, 9), links)
    assert tile(mem, a).explicit_blocked[(a, b)] == ({a}, None)
    assert tile(mem, a).explicit_refuted == {}
    assert tile(mem, b).explicit_blocked[(a, b)] == (None, {b, f})
    assert set(refuted) == {x, f}


def test_match_inside_C():
    """MC2: x's chain crosses from Ctr of C1 into N twice: matched in C1,
    before lifting - not at base."""
    x, p1, p2, a, b = (5, 4), (3, 5), (3, 3), (0, 5), (1, 4)
    links = [(x, p1), (p1, a), (x, p2), (p2, b)]
    assert diagonal_pairs(links) == {(a, b)}
    mem, refuted = run((9, 18), links)
    assert set(refuted) == {x}
    assert x not in tile(mem, x).explicit_refuted
    assert x in core(mem, 1, x).explicit_refuted


def test_match_one_level_up():
    """MC3: f forks: one arm to a, one leaves C1 and comes back at r to b.
    Inside C1 f's walk reaches a's side only; C1 carries f on a's side; one
    level up f's walk reaches r: matched there."""
    f, a, q, r, b = (4, 4), (1, 1), (4, 8), (4, 10), (2, 2)
    links = [(f, a), (f, q), (q, r), (r, b)]
    assert diagonal_pairs(links) == {(a, b)}
    mem, refuted = run((9, 18), links)
    c1 = core(mem, 1, f)
    assert f not in c1.explicit_refuted
    assert c1.explicit_blocked[(a, b)] == ({f}, {r})
    assert set(refuted) == {f}
    assert f in tile(mem, f).block_explicit


def test_match_at_top():
    """MC4: x's two branches end on both sides of the C1|C2 border. No origin
    of C1 reaches a - x and f, which leave C1 through f, keep a's side. Only
    the top holds both halves: x and f are refuted there."""
    x, f, a, b = (3, 6), (5, 6), (4, 8), (5, 9)
    links = [(x, f), (f, a), (f, b)]
    assert diagonal_pairs(links) == {(a, b)}
    mem, refuted = run((9, 18), links)
    c1, c2 = core(mem, 1, a), core(mem, 1, b)
    assert c1.explicit_blocked[(a, b)] == ({x, f}, None)
    assert c1.explicit_fanout[x] == {f}
    assert c2.explicit_blocked[(a, b)] == (None, {f})
    assert not ({x, f} & set(c1.explicit_refuted))
    assert set(refuted) == {x, f}
    assert {x, f} <= set(tile(mem, x).block_explicit)
