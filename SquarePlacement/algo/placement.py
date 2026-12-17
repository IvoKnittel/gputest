"""The placement loop of the new algorithm (moved here 2026-12-17 from
make_random_tiling_page.py, Ivo: "in SquarePlacement create an "algo" folder
and ensure everything needed for the new algo is in there"): random
placements until the tiling is complete.

One placement step = one superlattice phase as placement tiles:
  1. converge: the current states into a DeviceMemory (Base.init_map),
     Pyramid.nary_step1 with compounds (steps 1 + 2) to convergence;
  2. select: the phase's placement tiles in random order, per tile its
     eligible candidates in random order, the first one taken for which
     steps 1+2 predict no contradiction together with the ones taken before
     and - with the dead-block check - leaves no open real block without a
     possible corner (oracle.dead_block_checker, the lookahead);
  3. place: the selection chosen, their diagonal neighbours blocked, then
     every open seat filled to a fixed point (algo.seats.fill_open_seats).
Checked per step: no 2x2 block left that nothing can cover (find_holes).
Phases in the order PHASES, repeated; a phase with no free cell in its
tiles is skipped. Ends when nothing is left to cover (complete) or when a
full cycle of phases places nothing (stuck).
interior: the actual map of a map with a margin (zipper maps) - then only
real blocks need covering and only interior cells are selected.
"""
import random
import time

import numpy as np

from algo import cores
from algo.cores import Pyramid, Base, DeviceMemory
from algo.map_of_squares import SquareItem, StateEnum as S
from algo.seats import fill_open_seats, find_holes
from oracle import dead_block_checker, open_real_blocks

TILE = 3
PHASES = ((1, 1), (0, 0), (0, 1), (1, 0))


def superlattice_tiles(n_rows, n_cols, phase):
    """Tile indices of one superlattice shift phase: (phase[0] + 2I,
    phase[1] + 2J) within an n_rows x n_cols tile grid."""
    return {(ci, cj) for ci in range(phase[0], n_rows, 2) for cj in range(phase[1], n_cols, 2)}


class _Cells:
    def __init__(self, st, shape):
        self.st, self.shape = st, shape


def _raw(st, shape):
    m = np.empty(shape, dtype=object)
    for x in np.ndindex(shape):
        m[x] = _Cells(None, None)
        m[x].state = st[x]
    return m


def _mem(st, shape, tiles, interior):
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = st[idx]
    Pyramid.set_placement_tiles(tiles, TILE, 0)
    Pyramid.set_suspended(())
    mem = DeviceMemory(m, TILE, clip=True, interior=interior)
    Base.init_map(mem)
    return mem


def converge(st, shape, tiles, interior=None):
    """Steps 1+2 on the states st with tiles as placement tiles: (eligible
    candidates, predict, stats, dead-block check)."""
    t0 = time.time()
    mem = _mem(st, shape, tiles, interior)
    ineligible, rounds = Pyramid.nary_step1(mem, compounds=True)
    aliases = Base.candidate_aliases(mem)
    full = Base.full_aliases(aliases)
    comps = dict(cores.COMPOUNDS)
    Pyramid.set_suspended(())
    Pyramid.set_compounds({})
    members_of = {u: comps.get(u, frozenset({u})) for u in full}
    blocked_compounds = list(mem.blocked_compounds)

    def predict(selection):
        sel = frozenset(selection)
        if any(bs <= sel for bs in blocked_compounds):
            return None
        cells = set(sel).union(*(full[u] for u in full if members_of[u] <= sel))
        if any((a[0] + 1, a[1] + d) in cells for a in cells for d in (-1, 1)):
            return None
        return cells

    cands = [x for x in sorted(st) if st[x] == S.free and Pyramid.in_placement_tile(x)
             and (interior is None or (interior[0][0] <= x[0] < interior[0][1] and interior[1][0] <= x[1] < interior[1][1]))]
    eligible = [c for c in cands if c not in ineligible]
    stats = {"candidates": len(cands), "eligible": len(eligible), "rounds": len(rounds),
             "compounds": len(comps), "blocked_compounds": len(blocked_compounds),
             "seconds": time.time() - t0}
    return eligible, predict, stats, dead_block_checker(mem.map, st, shape, interior)


def select(eligible, predict, rng, dead=None, rejected=None):
    """One eligible candidate per placement tile, tiles in random order, the
    first for which steps 1+2 predict no contradiction with the ones taken
    before and - with dead - no dead block (oracle.blocks.dead_block_checker); the ones
    turned down by the dead-block check alone go to rejected {c: blocks}."""
    groups = {}
    for c in eligible:
        groups.setdefault(Pyramid.placement_tile_of(c), []).append(c)
    picked = []
    for g in rng.sample(sorted(groups), len(groups)):
        for c in rng.sample(groups[g], len(groups[g])):
            if predict(picked + [c]) is None:
                continue
            if dead is not None:
                d = dead(picked + [c])
                if d:
                    if rejected is not None:
                        rejected[c] = d
                    continue
            picked.append(c)
            break
    return sorted(picked)


def place(st, shape, picked, interior=None):
    """Write the selection into the states: chosen, diagonals blocked, open
    seats filled. Returns (new states, cells chosen, holes)."""
    m = _raw(st, shape)
    rows, cols = shape
    for x in picked:
        m[x].state = S.chosen
    for x in picked:
        for a in (-1, 1):
            for b in (-1, 1):
                y = (x[0] + a, x[1] + b)
                if 0 <= y[0] < rows and 0 <= y[1] < cols and m[y].state == S.free:
                    m[y].state = S.blocked
    filled = fill_open_seats(m, interior=interior)
    new = {x: m[x].state for x in np.ndindex(shape)}
    return new, set(picked) | set(filled), find_holes(new, shape, interior)


def run(st, shape, interior=None, seed=0, check_dead=True):
    """Random placements on the states st until the tiling is complete or a
    full cycle of phases places nothing (see the module docstring).
    Returns (final states, shape, steps, complete)."""
    rng = random.Random(seed)
    steps, idle, k = [], 0, 0
    tiles_n = (shape[0] // TILE, shape[1] // TILE)

    def unfinished(st):
        if interior is None:
            return any(s == S.free for s in st.values())
        return bool(open_real_blocks(st, shape, interior))
    while unfinished(st) and idle < len(PHASES):
        phase = PHASES[k % len(PHASES)]
        k += 1
        tiles = superlattice_tiles(*tiles_n, phase)
        Pyramid.set_placement_tiles(tiles, TILE, 0)
        if not any(s == S.free and Pyramid.in_placement_tile(x) for x, s in st.items()):
            idle += 1
            continue
        eligible, predict, stats, dead = converge(st, shape, tiles, interior)
        rejected = {}
        picked = select(eligible, predict, rng, dead if check_dead else None, rejected)
        stats["rejected"] = rejected
        if not picked:
            idle += 1
            steps.append({"phase": phase, "picked": [], **stats, "before": st, "chosen": set(),
                          "predicted": set(), "holes": [], "free_left": sum(s == S.free for s in st.values())})
            continue
        idle = 0
        predicted = predict(picked)
        new, chosen, holes = place(st, shape, picked, interior)
        steps.append({"phase": phase, "picked": picked, **stats, "before": st, "chosen": chosen,
                      "predicted": predicted, "holes": holes,
                      "free_left": sum(s == S.free for s in new.values())})
        st = new
        if holes:
            break
    complete = not unfinished(st) and not (steps and steps[-1]["holes"])
    return st, shape, steps, complete
