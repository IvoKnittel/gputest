"""Forcing over all conditions of a map (the oracle of n-ary steps 1 and 2,
2026-12-10/17). m: the map after Base.init_map - m[y].forced_by holds y's
conditions, frozensets of (cell, placement_status); y is forced once every
member of one of them is chosen."""
import numpy as np

from algo.map_of_squares import StateEnum as S


def _first_pair(cells):
    return next(((a, (a[0] + 1, a[1] + d)) for a in sorted(cells) for d in (-1, 1)
                 if (a[0] + 1, a[1] + d) in cells), None)


def forced_closure(m, chosen):
    """Every cell forced with `chosen` all chosen, layer by layer, and the
    first pair of cells blocking each other (or None). At a contradiction
    the set includes the layer that produced it, and the closure stops
    there."""
    ch = set(chosen)
    while True:
        new = {y for y in np.ndindex(m.shape) if y not in ch and m[y].state == S.free
               and any(all(p in ch for p, _s in cond) for cond in m[y].forced_by)}
        both = ch | new
        bad = _first_pair(both)
        if bad or not new:
            return both, bad
        ch = both


def forced_set(m, chosen):
    """The forced set with all of `chosen` chosen, or None at a
    contradiction."""
    cells, bad = forced_closure(m, chosen)
    return None if bad else cells


class ConditionIndex:
    """The same closure as a worklist over an index of the conditions by
    member - for many calls on one map (the dead-block check). st: the
    states the map was built from; only free cells' conditions count."""

    def __init__(self, m, st):
        self.by_member = {}
        for y in np.ndindex(m.shape):
            if st[y] != S.free:
                continue
            for cond in m[y].forced_by:
                cells = frozenset(p for p, _s in cond)
                for p in cells:
                    self.by_member.setdefault(p, []).append((cells, y))

    def closure(self, seed, base=frozenset()):
        """base (already forced, consistent) plus everything seed forces
        with it, or None as soon as two cells block each other."""
        got, work = set(base), list(seed)
        while work:
            x = work.pop()
            if x in got:
                continue
            if any((x[0] + a, x[1] + b) in got for a in (-1, 1) for b in (-1, 1)):
                return None
            got.add(x)
            for cells, y in self.by_member.get(x, ()):
                if y not in got and cells <= got:
                    work.append(y)
        return got
