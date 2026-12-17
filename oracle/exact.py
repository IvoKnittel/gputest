"""Exact completability of a state map (2026-12-17, used to find out why
random placement runs got stuck): every real 2x2 block needs a chosen
corner, no two chosen cells are diagonal neighbours. A small DPLL - unit
propagation over the cover clauses, branching on the open block with the
fewest free corners. Works on the states only, not on the conditions."""
import sys

from algo.map_of_squares import StateEnum as S
from oracle.blocks import real_blocks


def solve(st, shape, interior=None, allowed=None):
    """A completion {cell: chosen?} of the free cells, or None if there is
    none. allowed: optional predicate - free cells it rejects may not be
    chosen. May take long on large uncompletable regions."""
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    free = {x for x, s in st.items() if s == S.free and (allowed is None or allowed(x))}
    covers = []
    for r, c in real_blocks(shape, interior):
        cs = [(r + a, c + b) for a in (0, 1) for b in (0, 1)]
        if any(st[x] == S.chosen for x in cs):
            continue
        covers.append([x for x in cs if x in free])
    if any(not cl for cl in covers):
        return None
    diag = {x: [(x[0] + a, x[1] + b) for a in (-1, 1) for b in (-1, 1) if (x[0] + a, x[1] + b) in free]
            for x in free}

    def dpll(val):
        while True:
            changed = False
            for cl in covers:
                if any(val.get(x) is True for x in cl):
                    continue
                open_ = [x for x in cl if x not in val]
                if not open_:
                    return None
                if len(open_) == 1:
                    x = open_[0]
                    val[x] = True
                    for y in diag[x]:
                        if val.get(y) is True:
                            return None
                        val[y] = False
                    changed = True
            if not changed:
                break
        best = None
        for cl in covers:
            if any(val.get(x) is True for x in cl):
                continue
            open_ = [x for x in cl if x not in val]
            if best is None or len(open_) < len(best):
                best = open_
        if best is None:
            return val
        for x in best:
            if not any(val.get(y) is True for y in diag[x]):
                v = dict(val)
                v[x] = True
                for y in diag[x]:
                    v[y] = False
                res = dpll(v)
                if res is not None:
                    return res
            val = dict(val)
            val[x] = False
        return None

    return dpll({})
