"""Hierarchical pyramid over the base lattice, for the fixed-superlattice
closure refactor (see do_closure_old's own docstring for the problems
motivating it).

A patch id is a cell's own (row, col) index in the base lattice.

Structure (2026-11-08, Ivo: "rewrite the new class structure towards later
CPU / GPU implementation ... move the map, the map_after and the .pyramid
list out of the classes ... to a new class DeviceMemory. The "main" of the
algo would be on CPU. Base, Upstream and Downstream function will later
become kernel calls ... each step uses only data from one level"):

- DeviceMemory: all data between steps - .map (the cells), .pyramid (a list
  of object arrays of CoreItems, index = level, 0 = base tiles), .inbox
  (the down pass's messages, laid out like .pyramid), .map_after (the base
  level after the down pass), and the tiling constants tile_size, origin.
- CoreItem: one node of the pyramid, data only - an array of elements
  (SquareItem for a base tile, CoreItems above that), a margin of read-only
  references around them, the rectangular realm ((row_start, row_end),
  (col_start, col_end)) of base-lattice ids it owns, and .links.
- Base, Upstream, Downstream: no state of their own. Each has steps that
  read one level from DeviceMemory and write the next level there (kernel
  calls later), plus the per-item functions the steps apply (a kernel's
  per-item work):
    Base.init_map(mem)            .map (.state)   -> .map (conditions)
    Base.suspend_contradictory(mem) .map          -> .suspended
    Base.build_level0(mem)        .map            -> .pyramid[0]
    Upstream.build_level(mem, k)  .pyramid[k-1]   -> .pyramid[k]
    Downstream.down_level(mem, k) .pyramid[k], .inbox[k]
                                  -> .pyramid[k-1] (.links updated), .inbox[k-1]
                                     (and .map_after when k == 1)
- Pyramid: the CPU main (onepass), which only sequences those steps, and
  the functions the steps share (static).

Flow (Pyramid.onepass; Ivo, 2026-11-08: "The main (CPU) sets only
map.state and moves map to DeviceMemory (of GPU). Then Base calls some init
function setting .condition etc (kernel call). Then main calls another Base
function converting .map to .pyramid[0] (next kernel call) Then Upstream
functions are called by main etc. until map_after is done"):

    mem = DeviceMemory(map_with_only_state, tile_size, origin)   # CPU
    Base.init_map(mem)             # .state -> .forced_by, .forces, .placement_status
    Base.suspend_contradictory(mem)  # .map -> .suspended (candidates set aside for this pass)
    Base.build_level0(mem)         # .map -> .pyramid[0]
    Upstream.build_level(mem, k)   # .pyramid[k-1] -> .pyramid[k], k = 1, 2, ... to the top
    Downstream.down_level(mem, k)  # k = top .. 1; k == 1 writes .map_after

All map preprocessing happens in Base.init_map; the CPU sets nothing but
.state (and the global placement-tile layout, a constant).

Functions that used to branch on "elements are SquareItem / CoreItem" are
two functions, one in Base and one in Upstream/Downstream; the caller picks
by level (level 0 = base tiles).

.links (named .forced_by until 2026-11-07; .forced also exists but is
still unused): a set of (id_in, id_out, id_exit) triples - a chain of
single links enters the tile from id_in, or starts at candidate id_in
inside it ("for the placement tiles we also add to the list paths that
originate inside the tile", 2026-10-23); id_out is the LAST cell INSIDE
the tile with a link pointing out ("last cell inside", 2026-11-07), and
id_exit the cell outside the tile that link points to - one triple per
exit link, so an id_out linking out in two places gives two triples. A
chain that forces a cell inside but reaches no exit is (id_in, DUMMY,
DUMMY). (Until 2026-11-07 the exit links were a separate .exits field; the
third item replaces it.)

History of the field: first (2026-10-22) a candidate-filtered set of
(cell_id, condition) n-ary pairs, superseded the same day after Ivo
clarified the real goal was pure single-link cross-tile reach, not n-ary
conditions; then (id_in, first cell outside) pairs; then (id_in, last cell
inside) pairs plus .exits. Removed on 2026-11-07: CoreItem.forces (never
filled), .placement_reach (always the candidate-started part - see
Pyramid.test.candidate_links), .exits (now the third item), the old .links field
(direct (forced_id, forcer_id) links from size-1 conditions; nothing read
it), and .dependencies, .blocked and .conflicts with their update_* methods
(Ivo: "for simplicity. This is entirely for another day"). SquareItem's own
.forced_by / .forces, the per-cell conditions, are unaffected.

A candidate is whatever Pyramid.is_candidate says (the global
placement-tile layout - every cell of a placement tile).
"""
import numpy as np
from itertools import combinations, product

from algo.map_of_squares import StateEnum
from algo.conditions import update_forces, retag_forced_by, compute_conditions


# id_out and id_exit of a .links triple whose chain dies inside the tile
# (added 2026-11-07, Ivo: "ins that die within P need to be in P's
# .forced_by ... Put them on the list as (id, dummy)"; .forced_by is now
# .links, and the dummy fills both places). (id_in, DUMMY, DUMMY) means: a
# chain enters from id_in (or starts at candidate id_in), forces at least
# one cell inside the tile, and reaches no exit. Such an in can still
# matter further up - identified there with a candidate shared with another
# path, it can form new links through n-ary conditions back at base level.
# How DUMMY is processed further is still open. DUMMY is not a cell: never
# pass it to in_realm / is_candidate / owning_child.
DUMMY = "dummy"


# Which base tiles are placement tiles (added 2026-11-07). Base tile (ci, cj)
# covers rows PLACEMENT_ORIGIN + ci*PLACEMENT_TILE_SIZE .. +PLACEMENT_TILE_SIZE
# and the same for columns - the (s + ci*M, s + cj*M) convention of
# originalMaps.build_framed_map / mark_placement_cores and
# bruteforce.core_index. Every cell of a placement tile is a candidate (the
# placement/transit split: only a placement tile's own cells can ever be
# chosen by a placement decision); every other tile is a transit tile.
# Set it with Pyramid.set_placement_tiles (test_context_tiles.
# mark_placement_cores does so), read it with Pyramid.is_candidate.
PLACEMENT_TILES = frozenset()
PLACEMENT_TILE_SIZE = 3
PLACEMENT_ORIGIN = 0

# Candidates suspended for the current pass (2026-11-12) - cells of a
# placement tile that Pyramid.is_candidate must not count as candidates,
# because their own chain forces two cells that block each other (see
# Base.suspend_contradictory). Mirrors DeviceMemory.suspended for the pass, so
# is_candidate needs no DeviceMemory argument (like the layout above).
SUSPENDED = frozenset()
# The compounds of the n-ary step 2 (2026-12-17): {compound id: frozenset of
# candidates}. A compound is a candidate (is_candidate) while all its members
# are and it is not suspended itself; it has no cell and no placement tile.
COMPOUNDS = {}



def get_or_create_compound(compounds, members):
    """The compound id for a member set (2026-11-01; moved here from
    bruteforce.py 2026-12-17). `compounds` is a registry dict
    `{members_frozenset: compound_id}` (DeviceMemory.compound_ids), built up
    incrementally: a compound id is minted on first use. Ids are tagged
    `("compound", n)`, never colliding with a real (row, col) cell id - the
    counter is just `len(compounds)`, safe because entries are only ever
    added, never removed.

    Returns the existing compound id for `members` if already registered
    (mutates nothing), otherwise creates, registers, and returns a fresh
    one.
    """
    members = frozenset(members)
    if members not in compounds:
        compounds[members] = ("compound", len(compounds))
    return compounds[members]


class CoreItem:
    """elements: object array (base-level SquareItem or CoreItem, never
    mixed; 3x3 except at the far edge of the board, see Upstream.build).
    margin: the read-only items around them. realm: the rectangle of
    base-lattice ids this core owns. links: see the module docstring.
    """
    def __init__(self, elements, margin, realm):
        self.elements = elements
        self.margin = margin
        self.realm = realm
        self.forced = set()
        self.links = set()
        # (id1, id2) pairs, low id first, of candidates that can never both be
        # chosen; (c, c): c is self-blocking (2026-11-14, see Base.update_blocked)
        self.blocked = set()
        # The block-explicit pass's data (Pyramid.block_explicit_pass; the
        # main pass never reads these). No candidates: the only origins are
        # ids entering a realm from outside. Ivo, 2026-11-29: "blocking pair
        # --- two blocking branches [aliases, fan-in, fan-out] ---- (blocking
        # list of branch id pairs) --- two branches on the blocking list
        # fanning-in --> block-explicit".
        # explicit_blocked: the blocking list - {(a, b): (aliases_a,
        #   aliases_b)}. Key: two cells that block each other (diagonal
        #   neighbours, a < b), at least one of them in this realm.
        #   aliases_*: the ids of THIS level that force that cell - base:
        #   the cell itself and the id_ins whose branch reaches it; above:
        #   this core's origins whose walk reaches one of the children's
        #   aliases, plus the listed cells of this realm whose walk reaches
        #   one and that still have an exit of the realm (they may reach the
        #   other side higher up - block_explicit_matching.html, MC4). None
        #   while no tile seen so far holds the cell (a pair across a tile
        #   edge). An entry is dropped once a side has no aliases left
        #   (nothing outside this realm, and no cell inside that leaves it,
        #   can force that cell).
        # explicit_fanout: the fan-out list - {f: ids}: every free cell f of
        #   this realm (2026-11-29: every one, so that every cell upstream
        #   of a contradiction is matched directly, as in the reference),
        #   with the ids of THIS level f forces - base: the cells of
        #   blocking pairs and the tile's id_outs f's chain reaches; above:
        #   this core's id_outs f's walk reaches. When f's ids meet both
        #   sides of an entry, f fans out into branches that end on both cells: f is refuted.
        # explicit_refuted: {x: (a, b)} - cells found in this subtree to
        #   force both a and b (Pyramid.match_fanout). Up. x may lie outside
        #   the realm (an origin on both sides).
        # block_explicit: {x: (a, b)} - the refuted cells of THIS realm,
        #   relayed down from the top (Downstream.relay_refuted_level). The
        #   base tiles' are what the CPU blocks.
        # explicit_exits: {x: cells outside this realm x links to} - the exit
        #   cells of the realm, from the single links that leave it (base:
        #   Base.edges' exit edges). Not read off .links: a cell whose chain
        #   leaves its tile while nothing enters the tile is in no triple.
        self.explicit_blocked = {}
        self.explicit_exits = {}
        self.explicit_fanout = {}
        self.explicit_refuted = {}
        self.block_explicit = {}
        # The single-link skeleton of a realm, split by where a chain starts
        # and ends (Ivo, 2026-11-30; base level: Base.skeleton_terms). Only
        # single links count (size-1 conditions); terms follow the "last
        # cell inside" convention of .links.
        # Dead ends inside the realm are not named (Ivo, 2026-12-01: "we
        # don't state the tile's interior dead-end nodes. They are DUMMY" -
        # at base they are easily recomputed, higher up they are not needed).
        # sources: (id_intern, id_out, id_exit) - id_intern a free cell of
        #   the realm that nothing forces; one term per exit link its chain
        #   reaches, and (id_intern, DUMMY, DUMMY) if its chain reaches a
        #   cell that forces nothing (an isolated free cell included) - so
        #   every source has at least one term.
        # transit: (id_in, id_out, id_exit) - id_in outside the realm, its
        #   chain enters, and id_out is the last cell inside before exit
        #   link id_exit. No DUMMY terms: dead ends are in .sinks.
        # sinks: (id_in, DUMMY, DUMMY) - id_in outside the realm, and its
        #   chain reaches a cell of the realm that forces nothing.
        # internal (above base, Upstream.skeleton_combine): (id_out, id_exit)
        #   - the single links handing a chain over from one child to
        #   another inside this realm: id_out the last cell of one child's
        #   term, id_exit the cell it forces in the other child. (Under the
        #   "last cell inside" convention the receiving child's id_in is
        #   id_out itself, so the pair names the receiving side by id_exit.)
        self.sources = set()
        self.transit = set()
        self.sinks = set()
        self.internal = set()
        # Blocking without self-blocking (pass 1a; Ivo, 2026-12-02; see
        # Pyramid.fanout_blocking_pass). In this pass .blocked holds the
        # blocking list in place of the main pass's set of candidate pairs:
        # blocked: {(a, b): (aliases_a, aliases_b)} - a, b free diagonal
        #   neighbours (they block each other), a < b, at least one in the
        #   realm. aliases: the ids outside the realm whose chain reaches
        #   that cell (base: the id_ins of the tile; above: lifted through
        #   the children's .transit); None while the cell lies outside the
        #   realm. Self-blocking removed: at base a pair where one cell's
        #   chain reaches the other inside the tile is no entry (pass 1b).
        # fanouts: {f: (branch, ...)} - f a free cell with at least two
        #   single links out (base); one branch per link, branch = (hits,
        #   exits): hits {((a, b), side)} the sides of .blocked entries the
        #   branch reaches (side 0 = a, 1 = b), exits {(id_out, id_exit)}
        #   where it leaves the realm. Kept while it can still match.
        # blocked_explicit: {f: (a, b)} - fan-outs found in this realm whose
        #   two different branches reach a and b: f is ineligible.
        self.fanouts = {}
        self.blocked_explicit = {}
        # Self-blocking (pass 1b; Ivo, 2026-12-03, see
        # Pyramid.self_blocking_pass): every free cell a with a free diagonal
        # neighbour is the source of a path; the path is self-blocked once it
        # reaches one of those neighbours (they block a).
        # self_sources: {a: (targets, exits)} - the open paths: targets the
        #   diagonal neighbours of a not reached yet that can still be
        #   reached, exits {(id_out, id_exit)} where a's chain leaves the realm.
        # aliases: {z: ids} - for a cell z of the realm, the ids outside the
        #   realm whose chain reaches z (only cells that have such ids).
        # self_blocked: {a: b} - sources found in this realm whose chain
        #   reaches their diagonal neighbour b.
        # The ineligible pass (Pyramid.ineligible_pass): every cell whose
        # chain reaches a site (a self-blocked source or a blocked fan-out).
        # exit_links: {(id_out, id_exit)} - every single link leaving the realm.
        # blocked_ins: ids outside the realm whose chain into it reaches a site
        #   (up).
        # blocked_exits: the exit_links whose chain reaches a site outside the
        #   realm (down, from the parent).
        # ineligible: base only - the free cells of the tile whose chain
        #   reaches a site.
        self.self_sources = {}
        self.aliases = {}
        self.self_blocked = {}
        self.exit_links = set()
        self.blocked_ins = set()
        self.blocked_exits = set()
        self.ineligible = set()
        # The entries pass (Pyramid.entries_pass, 2026-12-05; Phase2:
        # terminal any cell, origin a candidate). In this pass .sources holds
        # only candidates - (c, id_out, id_exit) and (c, DUMMY, DUMMY) for
        # every free candidate c of the realm, forced or not - and .transit,
        # .sinks are the skeleton's.
        # ins: every id outside the realm with a single link into it.
        # entries: {c: ids} - candidates c whose chain enters the realm, ids
        #   the cells outside the realm through which it enters ("last cell
        #   inside" of the sender: the receiver's id_in). Base tiles also
        #   hold their own free candidates as c: {c, ...}.
        # simultaneous: base only - entries grouped by placement tile,
        #   {placement tile: {c: ids}}; any choice of at most one candidate
        #   per group may be chosen simultaneously.
        # Blocked pairs of the entries (Pyramid.entries_pass, second pass):
        # (c1, c2), low id first, candidates of different placement tiles
        # whose chains reach two cells that block each other (diagonal
        # neighbours) - they are never chosen together.
        # pairs: found in the realm (base: a cell of the tile and its
        #   diagonal neighbour, possibly in the next tile), all kept here.
        # pairs_up: those whose both chains also reach outside the realm -
        #   only they can matter elsewhere.
        # pairs_down: pairs + the parent's pairs_down whose both candidates
        #   enter the realm or lie in it.
        # blocked_pairs: base only - the pairs whose both candidates are
        #   in .entries. .simultaneous keeps them; no simultaneous choice -
        #   and no compound - contains both (Ivo, 2026-12-10).
        # compounds_def: base only - {compound id: frozenset of candidates},
        #   the compounds of the tile (Base.compounds_base: at most one
        #   candidate per group of .simultaneous, no pair of .blocked_pairs,
        #   two or more members) that create a link: together they complete
        #   a pair or triple condition no proper subset completes. Kept for
        #   the n-ary step (2026-12-10).
        self.ins = set()
        self.entries = {}
        self.simultaneous = {}
        self.pairs = set()
        self.pairs_up = set()
        self.pairs_down = set()
        self.blocked_pairs = set()
        self.compounds_def = {}
        # collapses: base only - {c: {y: condition cells}}, the links c -> y
        #   of the n-ary step for the cells y of this tile (a full collapse:
        #   every cell of a pair or triple condition of y is an alias of c).
        #   Kept in the pyramid, not written into the map (Ivo, 2026-12-11);
        #   read by the entries pass: c's chain goes on from y inside the
        #   tile (Base.candidate_terms) and y is an entry of c here
        #   (Base.entries_base).
        self.collapses = {}


class DeviceMemory:
    """All data the steps read and write (2026-11-08) - what later lives in
    GPU memory, while the CPU main (Pyramid.onepass) only sequences steps.

    .map: the cells (object array of SquareItem), put here by the CPU. For
      now with their conditions (.forced_by, .forces) already computed -
      see the module docstring.
    .tile_size, .origin: base tiles are tile_size x tile_size cells of .map,
      starting at row/col origin (constants for the Base step).
    .pyramid: list of object arrays of CoreItems, index = level - [0] the
      base tiles (Base.build_level0), [k] the parents of [k-1]
      (Upstream.build_level), the last one 1x1 (the top).
    .inbox: list laid out like .pyramid - .inbox[k][i, j] is the set of
      (candidate, cell) messages the down step of CoreItem
      .pyramid[k][i, j]'s parent left for it (empty for the top). Written
      by Downstream.down_level(mem, k+1), read by down_level(mem, k). Was
      a local variable carried between levels before 2026-11-08; between
      two separate steps it has to live here.
    .suspended: the candidates suspended for this pass (2026-11-12) - see
      Base.suspend_contradictory; empty until that step runs.
    .nary_refuted: candidates refuted through n-ary facts (2026-11-21) -
      {c: (chain, pairs)} as found by Base.contradictory_after_nary or the
      n-ary step (mem.nary_contradictory): the cells c forces up to its
      first contradiction, and the pairs of them that block each other.
      Kept because the rerun drops those facts. Reset by onepass.
    .nary_contradictory: candidates the n-ary step found contradictory
      during the pass (2026-11-16) - {c: (aliases, pairs)}: two of c's
      aliases in one tile block each other. From then on the n-ary step
      derives nothing more for c (Base.nary_links); onepass suspends c and
      reruns the pass.
    .collapsed: where the n-ary step's links come from (2026-11-13) -
      {(c, y): set of frozensets of member ids}: the conditions of y that
      collapsed into the new single link c -> y (Base.nary_links). For
      display: the link holds because these members, all forced by c,
      together force y. Reset by init_map.
    .clip: if True, the tile lattice covers the whole map - origin may be
      negative, and the tiles at the map's edges are cut to it (2026-11-15:
      the margin cells belong to tiles too, placement tiles keep their
      place). Default False: whole tiles only, cells before origin or in a
      partial tile at the far edge belong to no tile.
    .interior: ((r0, r1), (c0, c1)), ends exclusive - the actual map's cells
      (2026-11-15), or None: the whole map is real. See
      Base.restrict_to_real_map: only the interior cells and the half-cells
      bordering them are eligible, and only blocks whose pixel lies in the
      real map need covering.
    .refuted: the pass's report of refuted candidates (2026-11-16, the
      clean split; a set since 2026-11-21) - c forces two cells that block
      each other, so c can never be chosen. Found by the pyramid: the (c, c)
      entries of the base tiles' .blocked (Base.blocked_level), plus the
      n-ary ones (mem.nary_refuted). Why, for display:
      Base.test.refutation. Written at the end of Pyramid.onepass; within
      the pass these candidates are suspended (no candidates), their .state
      untouched. The CPU acts on it in its placement step (Pyramid.block_explicit).
    .seats_filled: the cells the seat rule placed after a block-explicit step
      (Pyramid.fill_seats), in order - CPU placement steps, cumulative.
    .block_explicit_rounds: one entry per Pyramid.block_explicit call, in order -
      (states, refuted, seats): the .state of every cell just before the
      round, the cells it blocked ({c: (chain, pairs)}), the seats it
      filled. Lets a check replay each round on the state it was found on.
    .map_after: the base level after the down pass - the same array as
      .pyramid[0], its CoreItems' .links holding the up-pass triples plus
      everything the down pass added (None until Downstream reaches level
      1; was Base.map_onepass).
    .map_block_explicit: the cells after the block-explicit pass
      (2026-11-27, Pyramid.block_explicit_pass) - a copy of .map in which every
      cell that forces two cells blocking each other is blocked, and the
      seats that makes are filled. The main pass (onepass) then runs on it
      (Pyramid.block_explicit_pass_then_onepass). None until that pass ran.
    .block_explicit_pass_rounds: one entry per round of the block-explicit pass -
      (states, refuted, seats), like .block_explicit_rounds.
    """
    def __init__(self, map_, tile_size=3, origin=0, clip=False, interior=None):
        self.map = map_
        self.tile_size = tile_size
        self.origin = origin
        self.clip = clip
        self.interior = interior
        self.pyramid = []
        self.inbox = []
        self.map_after = None
        self.suspended = set()
        self.nary_refuted = {}
        self.nary_contradictory = {}
        self.collapsed = {}
        # {frozenset of candidates: ("compound", n)} - one id per member set
        # over the whole map (Base.compounds_base, get_or_create_compound)
        self.compound_ids = {}
        # n-ary step 1 (Pyramid.nary_step1): {(c, y): (condition cells, round)}
        # - the links c -> y of a full collapse, kept in the base tiles' .collapses
        self.collapse_links = {}
        # n-ary step 2: the compounds found contradictory (frozensets of
        # candidates never chosen together) - {members: (cells blocking
        # each other, round)}
        self.blocked_compounds = {}
        self.refuted = set()
        self.seats_filled = []
        self.block_explicit_rounds = []
        self.map_block_explicit = None
        self.block_explicit_pass_rounds = []


class Uncompletable(Exception):
    """The map's state cannot be completed to a cover: a real 2x2 block with
    all four corners blocked (a pixel no cell can cover), raised by
    Pyramid.fill_seats."""


class Pyramid:
    """The CPU main (onepass) and the functions the steps share, as static
    methods. Holds no data - everything lives in DeviceMemory."""

    @staticmethod
    def upward(mem, observe=None):
        """CPU main, up half: Base.build_level0, then for level 1, 2, ...
        until a level holds a single CoreItem: Upstream.build_level, followed
        by the round trip from that level (option 2, see round_trip).
        Returns mem.pyramid.

        observe: optional callback, called with a short label after every
        step (2026-11-13, for step-by-step displays); does nothing if None."""
        observe = observe or (lambda label: None)
        Base.build_level0(mem)
        observe("Base.build_level0")
        while mem.pyramid[-1].shape != (1, 1):
            level = len(mem.pyramid)
            Upstream.build_level(mem, level)
            observe(f"Upstream.build_level({level})")
            Pyramid.round_trips(mem, level, Pyramid.empty_inbox(mem.pyramid[level].shape), observe)
        return mem.pyramid

    @staticmethod
    def downward(mem, observe=None):
        """CPU main, down half: an empty inbox for the top, then from the
        top level down to level 1: Downstream.down_level (which updates the
        level below and writes its inbox; at level 1 also mem.map_after),
        followed by the round trip from the level just updated (option 2,
        see round_trip). Returns mem.map_after. observe: as for upward."""
        observe = observe or (lambda label: None)
        top = len(mem.pyramid) - 1
        mem.inbox = [None] * len(mem.pyramid)
        mem.inbox[top] = Pyramid.empty_inbox(mem.pyramid[top].shape)
        for level in range(top, 0, -1):
            Downstream.down_level(mem, level)
            observe(f"Downstream.down_level({level})")
            Pyramid.round_trips(mem, level - 1, mem.inbox[level - 1], observe)
        return mem.map_after

    @staticmethod
    def round_trips(mem, level, inbox, observe=None):
        """Repeat round_trip until it changes nothing (n-ary generation only
        ever adds conditions, so this terminates). Returns the number of
        round trips that changed something. observe: as for upward - called
        after every round trip, including the last one, which changed
        nothing."""
        observe = observe or (lambda label: None)
        changed = 0
        while True:
            productive = Pyramid.round_trip(mem, level, inbox)
            observe(f"round trip {changed + 1} from level {level}" + ("" if productive else " (nothing new)"))
            if not productive:
                Pyramid.update_blocked(mem)
                return changed
            changed += 1

    @staticmethod
    def update_blocked(mem):
        """Keep tab of blocking (2026-11-14, Ivo: "Its time to re-introduce
        keeping tab of blocking and self-blocking but we dont do unblocking
        yet. So each time we touch base and done everything else, fill the
        tile's .blocked list and also update the .blocked list of
        supertiles."): run by round_trips once the round trips of a step
        reached their fixed point - Base.update_blocked for the base tiles,
        then Upstream.update_blocked for every supertile level there is.
        Nothing reads .blocked yet (nothing blocks from it yet)."""
        Base.update_blocked(mem)
        for level in range(1, len(mem.pyramid)):
            Upstream.update_blocked(mem, level)

    @staticmethod
    def round_trip(mem, level, inbox):
        """Option 2 of TODO item 5 (Ivo, 2026-11-08/10: "each time links of a
        supertile are generated, we go down the pyramid to base level,
        generate links by n-ary ..., go up to that level. Downstream, we do
        the same."). Called by the CPU main right after the step that
        generated mem.pyramid[level]'s links - after Upstream.build_level on
        the way up, after Downstream.down_level (which updated this level)
        on the way down.

        inbox: what each CoreItem of the level knows about candidates from
        above, laid out like mem.pyramid[level] - empty sets on the way up
        (nothing from above yet), mem.inbox[level] on the way down.

        1. Down (Downstream.inform_level, level by level to 1): each
           CoreItem tells its children which candidates' chains enter or
           pass through them - the down pass's message walk, but read-only
           (nothing is consumed into .links). At base level every tile then
           has its simultaneous entries.
        2. At base level (Base.nary_level): generate links from n-ary
           conditions out of each tile's simultaneous entries - writes new
           conditions into mem.map, reports which tiles changed. A stub for
           now (Base.nary_links changes nothing).
        3. Up (Base.relink_level, then Upstream.relink_level to `level`):
           recompute the changed tiles and their ancestors, ADDING the
           result to their .links - only additions ever happen in a pass,
           and replacing would erase what the down pass already delivered.

        Returns True if step 2 changed anything (the caller repeats until
        it does not).
        """
        entries = inbox
        for j in range(level, 0, -1):
            entries = Downstream.inform_level(mem, j, entries)
        Base.blocked_level(mem, entries)
        changed = Base.nary_level(mem, entries)
        if not changed.any():
            return False
        Base.relink_level(mem, changed)
        for j in range(1, level + 1):
            changed = Upstream.relink_level(mem, j, changed)
        return True

    @staticmethod
    def onepass(mem, observe=None):
        """The CPU main (2026-11-08): the CPU has put a map with only .state
        set into mem.map; Base.init_map derives the conditions from it, then
        one up pass and one down pass follow - a sequence of steps that each
        read one level of mem and write the next. Returns mem.map_after.

        Analysis only (2026-11-16, Ivo: "This is not a link, but an actual
        placement in a step that is supposed to be analysis-only (of the
        form "if candidate Z is chosen this will happen")"): onepass never
        changes a cell's .state. A refuted candidate - it forces two cells
        that block each other - is suspended for the pass (no candidate:
        Base.suspend_contradictory before the pass from the single links;
        found later in the n-ary step or after the pass,
        Base.contradictory_after_nary, the pass is rerun with it suspended
        from the start), and reported in mem.refuted. Blocking it and
        filling the seats that makes is the CPU's placement step
        (Pyramid.block_explicit), between passes - Pyramid.analyse_and_block_explicit runs
        the two in turn. (2026-11-15 to 11-16 onepass blocked and filled
        seats itself - the "block-explicit without the clean split".)

        (upward/downward alone skip init_map - for a map whose conditions
        are already in place, e.g. hand-built in a test.) observe: optional
        callback, called with a short label after every step (see
        upward)."""
        observe = observe or (lambda label: None)
        late = set()        # refuted in an earlier run of this pass
        mem.nary_refuted = {}
        while True:
            Base.init_map(mem)
            observe("Base.init_map")
            Base.suspend_contradictory(mem, late)
            observe("Base.suspend_contradictory")
            Pyramid.upward(mem, observe)
            after = Pyramid.downward(mem, observe)
            # refuted, found by the pyramid (2026-11-21): (c, c) in the base
            # tiles' .blocked - c's reach holds two cells that block each other
            new = {p[0] for tile in mem.pyramid[0].flat for p in tile.blocked if p[0] == p[1]} - mem.suspended
            # and through n-ary facts (2026-11-13)
            nary = Base.contradictory_after_nary(mem)
            for c, reason in mem.nary_contradictory.items():
                nary.setdefault(c, reason)
            for c, reason in nary.items():
                mem.nary_refuted.setdefault(c, reason)
            new |= set(nary)
            if not new:
                mem.refuted = set(mem.suspended)
                return after
            # suspended from the start of a rerun, so they leave no trace in
            # it. The set only grows, so this ends.
            late |= new
            observe("refuted: " + ", ".join(map(str, sorted(new))) + " - pass rerun")

    @staticmethod
    def analyse_and_block_explicit(mem, observe=None):
        """The CPU main's cycle without decisions (2026-11-16): onepass (the
        analysis), then, if it reported refuted candidates, the placement
        step Pyramid.block_explicit (blocks them, fills the seats) - and again,
        until a pass refutes nothing. Each round blocks at least one free
        cell, so this ends. Returns the number of block-explicit rounds; the
        last onepass's results are in mem."""
        rounds = 0
        while True:
            Pyramid.onepass(mem, observe)
            if not mem.refuted:
                return rounds
            Pyramid.block_explicit(mem, mem.refuted, observe)
            rounds += 1

    @staticmethod
    def block_explicit(mem, refuted, observe=None, rounds=None):
        """The block-explicit rule - named the unblocking rule until
        2026-11-27 (Ivo: "our procedure does not unblock but makes blocking
        explicit"; the quotes below keep the old name) - (2026-11-15, Ivo: "From the foundations
        script I conclude the unblocking rule is indeed just as legitimate
        as the seat rule. Now implement unblocking."; docs/foundation,
        section 9) - a CPU placement step, between passes (2026-11-16, the
        clean split): every refuted candidate c - refuted: {c: (chain,
        pairs)} or a set, onepass's report mem.refuted - gets .state blocked in
        mem.map; `rounds` (default mem.block_explicit_rounds) records the
        round. A refutation stays valid in every later
        state (more placements only shrink and kill conditions), so the
        block is permanent, exactly like one by a chosen diagonal neighbour;
        init_map then drops every condition naming c and gives the blocks
        with c as a corner their blocked_corner_conditions. Blocking c can
        make seats, which the seat rule fills (fill_seats) - both are CPU
        actions on .state, like the placements themselves. Nothing is
        unblocked: c was blocked in every complete cover already, the step
        only makes that explicit in .state (bruteforce.block_explicit_path,
        the earlier version). Returns the seats filled."""
        observe = observe or (lambda label: None)
        m = mem.map
        before = {idx: m[idx].state for idx in np.ndindex(m.shape)}
        for c in sorted(refuted):
            if m[c].state == StateEnum.free:
                m[c].state = StateEnum.blocked
        placed = Pyramid.fill_seats(mem)
        (mem.block_explicit_rounds if rounds is None else rounds).append((before, set(refuted), placed))
        observe("Pyramid.block_explicit: blocked " + ", ".join(map(str, sorted(refuted)))
                + ("; seats filled " + ", ".join(map(str, placed)) if placed else ""))
        return placed

    @staticmethod
    def fill_seats(mem):
        """The seat rule on the CPU (2026-11-15): in mem.map, a real 2x2
        block (Base.real_block) with no chosen corner, three corners blocked
        and one free - the free one is chosen and its free diagonal
        neighbours are blocked - repeated until no seat is left. Raises
        Uncompletable for a real block with all four corners blocked. The
        cells placed are returned and appended to mem.seats_filled."""
        m = mem.map
        rows, cols = m.shape
        placed = []
        while True:
            seats = set()
            for p in range(rows - 1):
                for q in range(cols - 1):
                    if not Base.real_block(mem, p, q):
                        continue
                    corners = ((p, q), (p, q + 1), (p + 1, q), (p + 1, q + 1))
                    if any(m[k].state == StateEnum.chosen for k in corners):
                        continue
                    free = [k for k in corners if m[k].state == StateEnum.free]
                    if not free:
                        raise Uncompletable(f"the 2x2 block at ({p},{q}) has all four corners blocked")
                    if len(free) == 1:
                        seats.add(free[0])
            if not seats:
                mem.seats_filled.extend(placed)
                return placed
            for x in sorted(seats):
                if m[x].state != StateEnum.free:
                    continue        # blocked by an earlier seat of this round: next round sees the hole
                m[x].state = StateEnum.chosen
                placed.append(x)
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    y = (x[0] + dr, x[1] + dc)
                    if 0 <= y[0] < rows and 0 <= y[1] < cols and m[y].state == StateEnum.free:
                        m[y].state = StateEnum.blocked

    # --- block-explicit pass (2026-11-27) ---------------------------------
    # Ivo: "To reduce complexity we give .blocked processing ("fairy" steps)
    # its own pyramid pass. we have the original map in Base.map -- pyramid
    # pass --> Base.map_explicit_block -- existing pyramid pass --->
    # Base.map_after."
    #
    # The pass blocks every free cell that forces two cells blocking each
    # other (the "fairy" rule; checked by hand on the swept maps,
    # html_out/blocking/trial_blocks.html). No candidates (Ivo, 2026-11-28:
    # "in the first pass there are no candidates"): the placement-tile
    # layout is cleared while it runs, so the only origins are ids entering
    # a realm from outside. No n-ary step.
    #   Base.init_map                  .map -> conditions
    #   Base.build_level0              .map -> .pyramid[0] (.links)
    #   Base.explicit_blocked_level    .pyramid[0] -> .explicit_blocked (the
    #                                  blocking list), .explicit_fanout (the
    #                                  fan-out list), .explicit_refuted
    #   Upstream.build_level(k)        .pyramid[k-1] -> .pyramid[k] (.links)
    #   Upstream.lift_blocked_level(k) .pyramid[k-1] -> .pyramid[k]: both
    #                                  lists merged, matched, lifted
    #   Downstream.relay_refuted_level(k)  k = top .. 1: .block_explicit of
    #                                  .pyramid[k-1]
    # Ivo, 2026-11-29: "create on base a list of fan-in pairs of branches
    # and move them up the pyramid. Match them on every level with the
    # blocked list. Downstream you just relay the result back to individual
    # cells." Then the CPU blocks the base tiles' .block_explicit, fills the
    # seats, and repeats until a round refutes nothing.

    @staticmethod
    def block_explicit_pass_then_onepass(mem, observe=None):
        """mem.map -> block_explicit_pass -> mem.map_block_explicit -> onepass ->
        mem.map_after. onepass runs with mem.map pointing at
        mem.map_block_explicit; mem.map is the CPU's map again afterwards.
        Returns mem.map_after."""
        Pyramid.block_explicit_pass(mem, observe)
        original = mem.map
        mem.map = mem.map_block_explicit
        try:
            return Pyramid.onepass(mem, observe)
        finally:
            mem.map = original

    @staticmethod
    def block_explicit_pass(mem, observe=None):
        """CPU main of the block-explicit pass: copies mem.map to
        mem.map_block_explicit, then rounds on the copy - block_explicit_pass_round
        (the analysis), block what it refuted, fill the seats that makes
        (fill_seats) - until a round refutes nothing. mem.map itself is not
        changed. Each round blocks at least one free cell, so this ends.
        The blocking and seat filling is Pyramid.block_explicit, its rounds
        recorded in mem.block_explicit_pass_rounds. No candidates: the
        placement-tile layout is cleared for the pass and restored after it.
        Returns mem.map_block_explicit."""
        import copy
        # seats are filled only after a round that blocked something (Ivo,
        # 2026-11-29: "a good rule. we assert the original map does not
        # contain unfilled seats")
        seats = Pyramid.unfilled_seats(mem)
        assert not seats, f"the map has unfilled seats: {seats}"
        # every cell must lie in a base tile, or a refuted cell could not be
        # relayed down to its tile
        assert (mem.clip and mem.origin <= 0) or (mem.origin == 0 and mem.map.shape[0] % mem.tile_size == 0
                                                  and mem.map.shape[1] % mem.tile_size == 0),             "block_explicit_pass needs every cell in a base tile: clip=True and origin <= 0"
        original = mem.map
        layout = (PLACEMENT_TILES, PLACEMENT_TILE_SIZE, PLACEMENT_ORIGIN)
        mem.map_block_explicit = copy.deepcopy(original)
        mem.map = mem.map_block_explicit        # the Base steps read mem.map
        Pyramid.set_placement_tiles((), mem.tile_size, mem.origin)
        try:
            while True:
                refuted = Pyramid.block_explicit_pass_round(mem, observe)
                if not refuted:
                    return mem.map_block_explicit
                Pyramid.block_explicit(mem, refuted, observe, rounds=mem.block_explicit_pass_rounds)
        finally:
            mem.map = original
            Pyramid.set_placement_tiles(*layout)

    @staticmethod
    def block_explicit_pass_round(mem, observe=None):
        """One round of the block-explicit pass on mem.map: Base.init_map
        (the conditions from .state), then block_explicit_analysis. Returns
        {x: (a, b)}: the free cells found to force both cells of a blocking
        pair."""
        observe = observe or (lambda label: None)
        Pyramid.set_suspended(())
        Base.init_map(mem)
        return Pyramid.block_explicit_analysis(mem, observe)

    @staticmethod
    def block_explicit_analysis(mem, observe=None):
        """The analysis of a round on the conditions mem.map holds now (a
        test may hand-build them): the up pass (Base.explicit_blocked_level,
        then Upstream.build_level and Upstream.lift_blocked_level per level)
        and the down pass (Downstream.relay_refuted_level). Returns the base
        tiles' .block_explicit, united and restricted to free cells."""
        observe = observe or (lambda label: None)
        Base.build_level0(mem)
        Base.explicit_blocked_level(mem)
        observe("Base.explicit_blocked_level")
        while mem.pyramid[-1].shape != (1, 1):
            level = len(mem.pyramid)
            Upstream.build_level(mem, level)
            Upstream.lift_blocked_level(mem, level)
            observe(f"Upstream.lift_blocked_level({level})")
        for level in range(len(mem.pyramid) - 1, 0, -1):
            Downstream.relay_refuted_level(mem, level)
            observe(f"Downstream.relay_refuted_level({level})")
        if len(mem.pyramid) == 1:           # a single base tile is its own top
            for tile in mem.pyramid[0].flat:
                tile.block_explicit = dict(tile.explicit_refuted)
        refuted = {}
        for tile in mem.pyramid[0].flat:
            for x, why in tile.block_explicit.items():
                if mem.map[x].state == StateEnum.free:
                    refuted.setdefault(x, why)
        return refuted

    @staticmethod
    def match_fanout(blocked, fanout):
        """The matching of the block-explicit pass, on every level (base:
        Base.explicit_blocked_level; above: Upstream.lift_blocked_level),
        before lifting. blocked: the blocking list as this level sees it -
        {(a, b): (aliases_a, aliases_b)}, a side None while unknown. fanout:
        {f: the ids f's chain reaches at this level} (at base f's ids, above
        everything f's walk visits). Returns {x: (a, b)}:
        - an id on both sides of an entry (aliases_a & aliases_b): one branch
          from it reaches both cells;
        - a listed cell f that is itself an alias of a side or whose ids meet
          it, for both sides: f fans out into two branches that end on a and on b.
        A side that is None matches nothing. The first pair found (in key
        order) is kept as the reason."""
        index = {}                          # id -> listed cells reaching it
        for f, ids in fanout.items():
            index.setdefault(f, set()).add(f)
            for n in ids:
                index.setdefault(n, set()).add(f)
        out = {}
        for key in sorted(blocked):
            side_a, side_b = blocked[key]
            if side_a is None or side_b is None:
                continue
            for z in sorted(side_a & side_b):
                out.setdefault(z, key)
            reach_a = set().union(*(index.get(n, ()) for n in side_a))
            reach_b = set().union(*(index.get(n, ()) for n in side_b))
            for x in sorted(reach_a & reach_b):
                out.setdefault(x, key)
        return out

    @staticmethod
    def fanout_blocking_pass(mem, observe=None):
        """Pass 1a - blocking without self-blocking (Ivo, 2026-12-02: "On
        base level, take the existing .blocked and remove self-blocking
        terms. So obtain on base level .fanouts, .transits and .blocked. Get
        fanouts that block within a tile, and block-explicit. One level up,
        CoreItem A with the 3x3 array of (.fanouts, .transits, .blocked),
        get matches within the 3x3 array and put them on
        A.blocked_explicit. Then obtain A.fanouts and A.blocked, and
        A.transit"). Up only: Base.fanout_blocking_level, then per level
        Upstream.build_level and Upstream.fanout_blocking_level. Reads the
        conditions mem.map holds now (no candidates). Returns {f: (a, b)},
        the .blocked_explicit of every CoreItem on every level - the
        fan-outs whose two branches end on two cells that block each other.
        Not relayed down yet. Every cell must lie in a base tile (clip,
        origin <= 0)."""
        observe = observe or (lambda label: None)
        Base.build_level0(mem)
        Base.fanout_blocking_level(mem)
        observe("Base.fanout_blocking_level")
        while mem.pyramid[-1].shape != (1, 1):
            level = len(mem.pyramid)
            Upstream.build_level(mem, level)
            Upstream.fanout_blocking_level(mem, level)
            observe(f"Upstream.fanout_blocking_level({level})")
        found = {}
        for arr in mem.pyramid:
            for core in arr.flat:
                for f, p in core.blocked_explicit.items():
                    found.setdefault(f, p)
        return found

    @staticmethod
    def self_blocking_pass(mem, observe=None):
        """Pass 1b - self-blocking (Ivo, 2026-12-03: "self-blocking sites as
        sources, combine with .transits and .sinks, pass pyramid"). Every
        free cell a with a free diagonal neighbour is the source of a path;
        the path is followed up the pyramid along .transit (the
        Base.self_blocking_level and Upstream.self_blocking_level_up steps)
        until it reaches a diagonal neighbour of a. Up only. Returns {a: b}:
        the cells whose chain reaches their diagonal neighbour b."""
        observe = observe or (lambda label: None)
        Base.build_level0(mem)
        Base.self_blocking_level(mem)
        observe("Base.self_blocking_level")
        while mem.pyramid[-1].shape != (1, 1):
            level = len(mem.pyramid)
            Upstream.build_level(mem, level)
            Upstream.self_blocking_level_up(mem, level)
            observe(f"Upstream.self_blocking_level_up({level})")
        found = {}
        for arr in mem.pyramid:
            for core in arr.flat:
                for a, b in core.self_blocked.items():
                    found.setdefault(a, b)
        return found

    @staticmethod
    def ineligible_pass(mem, sites, observe=None):
        """Every free cell whose chain of single links reaches a cell of
        `sites` (2026-12-03: the self-blocked sources of pass 1b and the
        blocked fan-outs of pass 1a, "treated as sources of a self-blocked
        path": what reaches them holds a self-blocked path too). Method 5b:
        up - .blocked_ins, the ids whose chain into a realm reaches a site
        (Base.ineligible_up, Upstream.ineligible_up_level); down - each
        child's .blocked_exits (Downstream.ineligible_down_level); at base
        the cells (Base.ineligible_down). Returns the set of those cells."""
        observe = observe or (lambda label: None)
        sites = set(sites)
        Base.build_level0(mem)
        Base.ineligible_up(mem, sites)
        while mem.pyramid[-1].shape != (1, 1):
            level = len(mem.pyramid)
            Upstream.build_level(mem, level)
            Upstream.ineligible_up_level(mem, level)
        mem.pyramid[-1][0, 0].blocked_exits = set()
        for level in range(len(mem.pyramid) - 1, 0, -1):
            Downstream.ineligible_down_level(mem, level)
            observe(f"Downstream.ineligible_down_level({level})")
        Base.ineligible_down(mem, sites)
        return set().union(*(tile.ineligible for tile in mem.pyramid[0].flat))

    @staticmethod
    def entries_pass(mem, observe=None, keep=False):
        """For every tile, the candidates whose chains enter it and the ids
        they enter through - the sets of entries that may be chosen
        simultaneously (2026-12-05, Ivo: "based on .sinks, .transits and
        sources limited to candidates"; replaces the round trip's
        Downstream.inform_level for this purpose). Phase2: origin a
        candidate, terminal any cell. Method 5a-like:
        - up: base .sources limited to candidates (Base.candidate_terms),
          .transit, .sinks, .ins; above, Upstream.skeleton_combine carries
          the candidates' terms to the level where their chain leaves the
          realm (Upstream.entries_up_level);
        - down: each CoreItem walks its .entries and its children's
          candidate terms through the children's .transit/.sinks and hands
          every child the ids through which each candidate enters it
          (Downstream.entries_down_level);
        - base: own candidates added, grouped by placement tile
          (Base.entries_base).
        Then the blocked pairs, removed from the simultaneous choices (Ivo,
        2026-12-05: "remove blocked pairs from the simultaneous groups"), a
        second pass over the same pyramid:
        - base: each tile's reach of every entry candidate, and the pairs
          (c1, c2) of different placement tiles reaching a cell of the tile
          and a diagonal neighbour of it (Base.entry_pairs_level);
        - up: a pair goes up while both chains also reach outside the realm
          (Upstream.entry_pairs_up_level);
        - down: each child gets the pairs whose both candidates enter it or
          lie in it (Downstream.entry_pairs_down_level); at base the pairs
          of two entry candidates -> .blocked_pairs (Base.entry_pairs_base).
        A simultaneous choice: at most one candidate per group of
        .simultaneous, and no pair of .blocked_pairs.
        Last, per base tile, the compounds (Base.compounds_base) and those
        that create a link -> .compounds_def.
        Reads the conditions mem.map holds now (single links) and the base
        tiles' .collapses (n-ary step). keep=True (Ivo, 2026-12-11: "Keep
        the fields in the pyramid pass"): the pyramid of the last pass is
        reused, not rebuilt - its fields (.collapses) stay; up and down run
        again on it. Returns {base tile index: .entries}."""
        observe = observe or (lambda label: None)
        reuse = keep and bool(mem.pyramid)
        if not reuse:
            Base.build_level0(mem)
        Base.entries_up(mem)
        if reuse:
            for level in range(1, len(mem.pyramid)):
                Upstream.entries_up_level(mem, level)
                observe(f"Upstream.entries_up_level({level})")
        while mem.pyramid[-1].shape != (1, 1):
            level = len(mem.pyramid)
            Upstream.build_level(mem, level)
            Upstream.entries_up_level(mem, level)
            observe(f"Upstream.entries_up_level({level})")
        for core in mem.pyramid[-1].flat:
            core.entries = {}
        for level in range(len(mem.pyramid) - 1, 0, -1):
            Downstream.entries_down_level(mem, level)
            observe(f"Downstream.entries_down_level({level})")
        Base.entries_base(mem)
        Base.entry_pairs_level(mem)
        for level in range(1, len(mem.pyramid)):
            Upstream.entry_pairs_up_level(mem, level)
        for core in mem.pyramid[-1].flat:
            core.pairs_down = set(core.pairs)
        for level in range(len(mem.pyramid) - 1, 0, -1):
            Downstream.entry_pairs_down_level(mem, level)
            observe(f"Downstream.entry_pairs_down_level({level})")
        Base.entry_pairs_base(mem)
        Base.compounds_base(mem)
        return {idx: tile.entries for idx, tile in np.ndenumerate(mem.pyramid[0])}

    @staticmethod
    def _leaving(core):
        """The candidates whose chain also reaches outside core's realm:
        every candidate outside it (it enters from there) and the ones of
        the realm with an exit term in .sources (entries pass)."""
        inside_leaving = {c for c, o, _e in core.sources if o != DUMMY}
        return lambda c: not Pyramid.in_realm(c, core.realm) or c in inside_leaving

    @staticmethod
    def placement_tile_of(c):
        """The placement tile (ci, cj) that holds c (global layout)."""
        return ((c[0] - PLACEMENT_ORIGIN) // PLACEMENT_TILE_SIZE,
                (c[1] - PLACEMENT_ORIGIN) // PLACEMENT_TILE_SIZE)

    @staticmethod
    def single_link_phase1(mem, with_1a=False):
        """Pass 1b (self_blocking_pass), then ineligible_pass from its sites:
        every free cell that is ineligible through single links. Each pass
        builds its own pyramid on the conditions in mem.map. Returns
        (ineligible, fanouts {f: (a, b)}, self_blocked {a: b}).

        Pass 1a (fanout_blocking_pass) is off by default (2026-12-05): on
        3153 boards (the swept maps and random boards, every fairy round) its
        704 fan-out sites were all already ineligible through 1b, and the
        ineligible set never changed. with_1a=True runs it again and adds its
        sites; fanouts is {} without it. Why 1a never adds anything is open:
        TODO.md #8."""
        fanouts = Pyramid.fanout_blocking_pass(mem) if with_1a else {}
        selfb = Pyramid.self_blocking_pass(mem)
        return Pyramid.ineligible_pass(mem, set(fanouts) | set(selfb)), fanouts, selfb

    @staticmethod
    def nary_step1(mem, max_rounds=50, neighbours=True, compounds=False):
        """N-ary link generation, step 1 (Ivo, 2026-12-10), run up and down
        the pyramid to convergence with the fields kept in the pyramid
        (2026-12-11); with compounds=True also step 2 (2026-12-17), in the
        same rounds. Once: Phase1 on single links (single_link_phase1), its
        ineligible candidates suspended. Then rounds on one pyramid
        (entries_pass(keep=True) after the first): up and down; the units'
        aliases (Base.candidate_aliases; a compound's with its members'
        added, Base.full_aliases); a candidate whose aliases hold two cells
        blocking each other is suspended (its first contradiction - it
        derives nothing more), a compound likewise, recorded in
        mem.blocked_compounds; every other full collapse - of a single
        candidate (Base.single_candidate_collapses) and, with compounds, of
        a compound (Base.compound_collapses: the units of the tile and its
        8 neighbours) - becomes the link (candidate or compound id) -> y in
        .collapses of the tile holding y, nothing written into the map. A
        compound id comes from mem.compound_ids (one per member set) and is
        made known to is_candidate (COMPOUNDS); the next round's up/down
        carries its chain on from y like a candidate's. Stops when a round
        adds no link and suspends nothing.
        Not yet: partial collapses.
        Leaves the suspension and the compounds of the last round set.
        mem.collapse_links records {(id, y): (condition cells, round)}.
        Returns (ineligible: the Phase1 cells and the suspended candidates,
        [(links added, units suspended) per round])."""
        ineligible = set(Pyramid.single_link_phase1(mem)[0])
        suspended = {x for x in ineligible if Pyramid.in_placement_tile(x)}
        size, origin = mem.tile_size, mem.origin
        Pyramid.set_compounds({cid: members for members, cid in mem.compound_ids.items()} if compounds else {})
        rounds = []

        def add_link(u, y, cells, rnd, new):
            tile = mem.pyramid[0][(y[0] - origin) // size, (y[1] - origin) // size]
            if y not in tile.collapses.get(u, {}):
                tile.collapses.setdefault(u, {})[y] = cells
                if u in COMPOUNDS:
                    tile.compounds_def[u] = COMPOUNDS[u]
                mem.collapse_links[(u, y)] = (cells, rnd)
                new.append((u, y, cells))

        for rnd in range(1, max_rounds + 1):
            Pyramid.set_suspended(suspended)
            Pyramid.entries_pass(mem, keep=rnd > 1)
            if compounds:
                for tile in mem.pyramid[0].flat:      # entries_pass recomputes it from .simultaneous
                    tile.compounds_def = {u: COMPOUNDS[u] for u in tile.collapses if u in COMPOUNDS}
            aliases = Base.candidate_aliases(mem)
            full = Base.full_aliases(aliases)
            bad = Base.self_contradictory(full) - suspended
            for u in bad:
                if u in COMPOUNDS:
                    cells = full[u]
                    pair = next((a, (a[0] + 1, a[1] + d)) for a in sorted(cells) for d in (-1, 1)
                                if (a[0] + 1, a[1] + d) in cells)
                    mem.blocked_compounds.setdefault(COMPOUNDS[u], (pair, rnd))
            new = []
            for c, y, cells in Base.single_candidate_collapses(mem, aliases, neighbours):
                if c not in bad:
                    add_link(c, y, cells, rnd, new)
            if compounds:
                real = {c: full[c] for c in full if c not in COMPOUNDS and c not in bad}
                blocked = {(a, b) for a in real for b in real
                           if a < b and any((p[0] + dr, p[1] + dc) in real[b]
                                            for p in real[a] for dr in (-1, 1) for dc in (-1, 1))}
                for members, y, cells in Base.compound_collapses(mem, {u: f for u, f in full.items() if u not in bad}, blocked):
                    cid = get_or_create_compound(mem.compound_ids, members)
                    COMPOUNDS[cid] = members
                    add_link(cid, y, cells, rnd, new)
            suspended |= bad
            rounds.append((new, sorted(bad, key=repr)))
            if not new and not bad:
                return ineligible | {u for u in suspended if u not in COMPOUNDS}, rounds
        raise RuntimeError("nary_step1 did not converge")

    @staticmethod
    def match_branches(fanouts):
        """{f: (a, b)} for every fan-out f two different branches of which
        hit the two sides of one entry: one branch reaches a, another b."""
        out = {}
        for f, branches in fanouts.items():
            for i, (hits_i, _) in enumerate(branches):
                for p, side in sorted(hits_i):
                    if side == 0 and any((p, 1) in hits_j for j, (hits_j, _) in enumerate(branches) if j != i):
                        out.setdefault(f, p)
        return out

    @staticmethod
    def prune_fanout_blocking(blocked, fanouts, refuted):
        """Keep only what can still match higher up. Returns (blocked,
        fanouts).
        - a hit (p, i) stays while entry p exists and its other side is
          unknown (None) or reachable from outside the realm (aliases);
        - a branch is live with an exit or a hit left; a fan-out stays if it
          is not refuted, has an exit, and two live branches;
        - an entry is dropped when a side nothing outside the realm reaches
          (empty aliases) is carried by no fan-out's hit (or both sides are
          empty)."""
        def live(p, i):
            other = blocked[p][1 - i] if p in blocked else frozenset()
            return other is None or bool(other)

        kept, carried = {}, set()
        for f, branches in fanouts.items():
            if f in refuted:
                continue
            new = [(frozenset(h for h in hits if live(*h)), ex) for hits, ex in branches]
            new = [(h, ex) for h, ex in new if h or ex]
            if len(new) >= 2 and any(ex for _h, ex in new):
                kept[f] = tuple(new)
                carried |= {h for hits, _ex in new for h in hits}
        out = {}
        for p, sides in blocked.items():
            empty = [i for i in (0, 1) if sides[i] is not None and not sides[i]]
            if len(empty) == 2 or any((p, i) not in carried for i in empty):
                continue
            out[p] = sides
        return out, kept

    @staticmethod
    def unfilled_seats(mem):
        """The seats of mem.map not yet filled, sorted: the free corner of
        every real 2x2 block (Base.real_block) with no chosen corner and
        three blocked ones - what fill_seats would place first."""
        m = mem.map
        rows, cols = m.shape
        seats = set()
        for p in range(rows - 1):
            for q in range(cols - 1):
                if not Base.real_block(mem, p, q):
                    continue
                corners = ((p, q), (p, q + 1), (p + 1, q), (p + 1, q + 1))
                if any(m[k].state == StateEnum.chosen for k in corners):
                    continue
                free = [k for k in corners if m[k].state == StateEnum.free]
                if len(free) == 1:
                    seats.add(free[0])
        return sorted(seats)

    @staticmethod
    def empty_inbox(shape):
        """An object array of empty sets - one (candidate, cell) inbox per
        CoreItem of a level (see DeviceMemory.inbox)."""
        inbox = np.empty(shape, dtype=object)
        for idx in np.ndindex(shape):
            inbox[idx] = set()
        return inbox

    # --- shared ---------------------------------------------------------------

    @staticmethod
    def in_realm(id_, realm):
        """True if id_ (a (row, col) base-lattice index) falls inside realm -
        ((row_start, row_end), (col_start, col_end)), both ends exclusive on
        row_end/col_end, matching image_to_squares.core_range_for_tile.
        """
        (row_start, row_end), (col_start, col_end) = realm
        row, col = id_
        return row_start <= row < row_end and col_start <= col < col_end

    @staticmethod
    def set_placement_tiles(tiles, tile_size, origin=0):
        """Set the global placement-tile layout: `tiles` the (ci, cj) indices
        of the placement tiles, `tile_size` the base tile edge M, `origin`
        the grid's offset s. Replaces any earlier layout."""
        global PLACEMENT_TILES, PLACEMENT_TILE_SIZE, PLACEMENT_ORIGIN
        PLACEMENT_TILES = frozenset(tiles)
        PLACEMENT_TILE_SIZE = tile_size
        PLACEMENT_ORIGIN = origin

    @staticmethod
    def is_candidate(id_):
        """True if id_ lies in a placement tile, wherever it is on the map -
        inside the caller's own realm or not, even off the board (negative
        or too-large indices are simply in no placement tile). Pure
        arithmetic on id_ and the global layout, no map access: the same
        answer originalMaps.mark_placement_cores writes into
        .placement_status, available to code that only has an id (e.g. a
        parent looking at a child triple's id_in) - .state is not
        consulted, same as mark_placement_cores.

        A candidate suspended for the current pass (2026-11-12, see
        Base.suspend_contradictory) is not a candidate.
        """
        if id_ in COMPOUNDS:
            return id_ not in SUSPENDED and all(Pyramid.is_candidate(c) for c in COMPOUNDS[id_])
        return Pyramid.in_placement_tile(id_) and id_ not in SUSPENDED

    @staticmethod
    def in_placement_tile(id_):
        """True if id_ lies in a placement tile (the global layout only) -
        is_candidate without the suspension of Base.suspend_contradictory.
        This is what .placement_status and the same-tile pruning use: one
        chosen cell per placement tile is a fixed, structural fact."""
        row, col = id_
        ci = (row - PLACEMENT_ORIGIN) // PLACEMENT_TILE_SIZE
        cj = (col - PLACEMENT_ORIGIN) // PLACEMENT_TILE_SIZE
        return (ci, cj) in PLACEMENT_TILES

    @staticmethod
    def set_compounds(compounds):
        """Set the compounds known to is_candidate ({id: members})."""
        global COMPOUNDS
        COMPOUNDS = dict(compounds)

    @staticmethod
    def set_suspended(ids):
        """Set the candidates suspended for the current pass (see SUSPENDED,
        Base.suspend_contradictory)."""
        global SUSPENDED
        SUSPENDED = frozenset(ids)

    @staticmethod
    def owning_child(core, id_):
        """Index into core.elements of the child whose realm holds id_, or
        None if id_ is outside every child (or is DUMMY)."""
        if id_ == DUMMY:
            return None
        for idx in np.ndindex(core.elements.shape):
            if Pyramid.in_realm(id_, core.elements[idx].realm):
                return idx
        return None

    @staticmethod
    def child_exits(core):
        """A LOCAL view for a core whose children are CoreItems: {id_out:
        set of id_exit outside core's realm}, read off the children's .links
        triples. Exit links that land in a sibling are internal to core and
        dropped. Used by the up step (where a chain leaves core) and the
        down step's consume (where a chain from a sibling leaves core)."""
        exits = {}
        for child in core.elements.flat:
            for _a, b, c in child.links:
                if c != DUMMY and not Pyramid.in_realm(c, core.realm):
                    exits.setdefault(b, set()).add(c)
        return exits

    @staticmethod
    def add_links(core, new):
        """Add `new` triples to core.links, keeping the "partly dying starts
        get no dummy" rule (Ivo, 2026-11-07) across the union: a start that
        has a real triple afterwards loses any (start, DUMMY, DUMMY) - its
        chain gained an exit since (e.g. through a link n-ary generation
        added). Used wherever links are added rather than recomputed."""
        links = core.links | new
        exiting = {a for a, b, _c in links if b != DUMMY}
        core.links = {t for t in links if not (t[1] == DUMMY and t[0] in exiting)}

    @staticmethod
    def fold_into(core, found, entered):
        """Last step of both consume halves (Base.consume_aliases_down,
        Downstream.consume_aliases_down): add each origin's exit triples to
        core.links, or (origin, DUMMY, DUMMY) if its chain entered core but
        reached no exit."""
        new = set()
        for origin, hits in found.items():
            if hits:
                new |= hits
            elif origin in entered:
                new.add((origin, DUMMY, DUMMY))
        Pyramid.add_links(core, new)

    class test:
        """Helpers for tests and display pages only (2026-11-21, Ivo: "move
        everything in Base, Pyramid, Upstream, Downstream that is only for
        test or display into a .test item") - nothing in the algorithm
        calls them."""

        @staticmethod
        def candidate_links(core):
            """The part of core.links whose id_in is a candidate (is_candidate) -
            chains that a placement decision can trigger, as opposed to chains
            from an ordinary cell nothing may ever reach. Replaces the former
            .placement_reach field (removed 2026-11-07): computed on demand, so
            it always matches .links, including triples the down pass added."""
            return {(a, b, c) for a, b, c in core.links if Pyramid.is_candidate(a)}


class Base:
    """Everything that works on SquareItems - stateless; the cells are in
    DeviceMemory.map.

    Prerequisite, set by the CPU: the global placement-tile layout
    (Pyramid.set_placement_tiles). Everything else about the cells beyond
    .state is derived here, by init_map.

    A base tile is a CoreItem whose elements are a tile_size x tile_size
    slice of mem.map (tile / tiles).
    """

    @staticmethod
    def init_map(mem):
        """The Base init step (a kernel later; 2026-11-08, Ivo: "move all map
        preprocessing to Base. The main (CPU) sets only map.state and moves
        map to DeviceMemory ... Then Base calls some init function setting
        .condition etc"): reads each cell's .state in mem.map and the global
        placement-tile layout, and writes the cell's .forced_by (its
        conditions), .forces (their reverse index) and .placement_status, in
        place. Whatever those fields held before is overwritten.

        1. Vacuum conditions from the board's geometry alone
           (conditions.initial_map): every triple whose three placements lie
           on the board, members tagged with their placement_status.
        1a. Already blocked corners (2026-11-12, Ivo: "there must be a seat
           at (9,5)"): the vacuum assumes no corner is blocked yet, and
           step 3 only reduces by the members' own states - a corner that is
           blocked without any chosen cell behind it (the frozen area's
           border, set blocked directly) would still demand a blocker. So
           every free cell also gets blocked_corner_conditions: per 2x2
           block, a blocker only for the corners still open.
        2. .placement_status from the layout (is_candidate: every cell of a
           placement tile is a candidate, every other cell unknown), and
           the condition tags refreshed to match (conditions.retag_forced_by)
           - what originalMaps.mark_placement_cores + retag_forced_by
           did on the CPU before.
        3. Reduce by .state (conditions.compute_conditions): drop every
           condition with a blocked member, remove chosen members, clear the
           conditions of non-free cells. States only ever go free -> chosen
           or free -> blocked, so one reduction with the final states gives
           what reducing after every placement phase gave.
        Conditions naming two candidates of the same placement tile are
        KEPT (2026-11-13, Ivo: "b) is correct"): one cell per placement tile
        is the placement DECISION; seats that decision fills may lie in the
        same tile (frozen area, tile (1,0): choosing (4,1) forces (4,2),
        (6,1), (6,2)), so such a condition can hold - one member decided,
        the other forced by it, which the n-ary alias collapse finds. Until
        then step 4 dropped them (bruteforce.prune_same_core_candidates).

        .forces is kept consistent with .forced_by throughout (each of the
        conditions functions ends with update_forces).
        """
        from algo.conditions import initial_map
        from algo.map_of_squares import PlacementStatus

        m = mem.map
        mem.suspended = set()
        mem.nary_contradictory = {}
        mem.collapsed = {}
        Pyramid.set_suspended(())
        vacuum = initial_map(m.shape)
        for idx in np.ndindex(m.shape):
            cell = m[idx]
            cell.forced_by = vacuum[idx].forced_by
            cell.forces = vacuum[idx].forces
            cell.placement_status = (PlacementStatus.candidate if Pyramid.in_placement_tile(idx)
                                     else PlacementStatus.unknown)
        for idx in np.ndindex(m.shape):
            if m[idx].state == StateEnum.free:
                m[idx].forced_by |= {frozenset((pos, PlacementStatus.unknown) for pos in blockers)
                                     for blockers in Base.blocked_corner_conditions(m, idx)}
        retag_forced_by(m)
        compute_conditions(m)
        if getattr(mem, "interior", None) is not None:
            Base.restrict_to_real_map(mem)

    @staticmethod
    def real_block(mem, p, q):
        """True if the 2x2 block with upper-left cell (p, q) lies on the
        board and needs covering: always without a margin (mem.interior
        None), else only if its pixel (p+1, q+1) lies in the real map (see
        restrict_to_real_map)."""
        rows, cols = mem.map.shape
        if not (0 <= p < rows - 1 and 0 <= q < cols - 1):
            return False
        if getattr(mem, "interior", None) is None:
            return True
        (r0, r1), (c0, c1) = mem.interior
        return r0 - 1 <= p <= r1 - 1 and c0 - 1 <= q <= c1 - 1

    @staticmethod
    def eligible(interior, x):
        """True if cell x may ever be chosen (2026-11-15, Ivo: "make only
        cells that border to the free interior cells (the actual map cells)
        eligible. Placing such a cell has an actual meaning - in the real
        space map, it has a 1x2 / 2x1 inside of the actual map"): x is an
        interior cell, or a half-cell - just outside the interior, sharing
        an edge with an interior cell. interior: ((r0, r1), (c0, c1)), ends
        exclusive."""
        (r0, r1), (c0, c1) = interior
        in_rows, in_cols = r0 <= x[0] < r1, c0 <= x[1] < c1
        if in_rows and in_cols:
            return True
        return (in_cols and x[0] in (r0 - 1, r1)) or (in_rows and x[1] in (c0 - 1, c1))

    @staticmethod
    def covers_real_map(interior, x):
        """True if cell x's square overlaps the actual map's pixels - x is a
        corner of a 2x2 block that needs covering (see restrict_to_real_map):
        an interior cell, a half-cell (1x2 / 2x1 inside, Base.eligible), or a
        quarter-cell diagonal to an interior corner (1x1 inside). Such a cell
        takes part in the conditions like any other: it can be forced, and
        it can force (2026-11-15, Ivo, on a free quarter-cell in a real
        block: "I see no problem here. It becomes an id_in of the margin
        tile and may also force an exit on the map")."""
        (r0, r1), (c0, c1) = interior
        return r0 - 1 <= x[0] <= r1 and c0 - 1 <= x[1] <= c1

    @staticmethod
    def restrict_to_real_map(mem):
        """The conditions of a map with a margin (2026-11-15; run by init_map
        when mem.interior is set). A cell's square covers the pixels (i..i+1,
        j..j+1) (representation.real_space_map), so the interior cells cover
        the real map's pixels r0..r1 x c0..c1, and the 2x2 block of cells
        with upper-left (p, q) is the pixel (p+1, q+1): only blocks with
        r0-1 <= p <= r1-1 (and the same for q) need covering - "real blocks".
        - A cell whose square does not overlap the real map
          (Base.covers_real_map) is never needed: its conditions go, and so
          does every condition naming it.
        - A condition C of any other cell x stays only if it makes x a seat
          for a real block: one with no chosen corner, every corner other
          than x either blocked or a diagonal neighbour of a member of C.
          (A block outside the real map needs no cover.)
        The corners of real blocks are exactly the cells that cover the real
        map, so every real block keeps all its corners - including a free
        quarter-cell at a corner of the map, which may then be forced and
        force (until 2026-11-15 it was refused). .forces is rebuilt
        (conditions.update_forces)."""
        m = mem.map
        rows, cols = m.shape
        (r0, r1), (c0, c1) = mem.interior
        diagonals = ((-1, -1), (-1, 1), (1, -1), (1, 1))

        def real_block(p, q):
            return r0 - 1 <= p <= r1 - 1 and c0 - 1 <= q <= c1 - 1 and 0 <= p < rows - 1 and 0 <= q < cols - 1

        for x in np.ndindex(m.shape):
            cell = m[x]
            if not cell.forced_by:
                continue
            if not Base.covers_real_map(mem.interior, x):
                cell.forced_by = set()
                continue
            blocks = []
            for dr, dc in diagonals:
                p, q = min(x[0], x[0] + dr), min(x[1], x[1] + dc)
                corners = [(x[0] + dr, x[1]), (x[0], x[1] + dc), (x[0] + dr, x[1] + dc)]
                if not real_block(p, q) or any(m[k].state == StateEnum.chosen for k in corners):
                    continue
                blocks.append([k for k in corners if m[k].state != StateEnum.blocked])
            kept = set()
            for condition in cell.forced_by:
                members = [pos for pos, _s in condition]
                if not all(Base.covers_real_map(mem.interior, a) for a in members):
                    continue
                if any(all(any(abs(a[0] - k[0]) == 1 and abs(a[1] - k[1]) == 1 for a in members) for k in open_)
                       for open_ in blocks):
                    kept.add(condition)
            cell.forced_by = kept
        update_forces(m)

    @staticmethod
    def blocked_corner_conditions(m, x):
        """The conditions of cell x that take the corners already blocked in
        m into account (2026-11-12; see init_map, step 1a): for each of the
        four 2x2 blocks around x - x and its three other corners - x is a
        seat once all three are blocked. A corner already blocked needs
        nothing; each corner still open needs one chosen diagonal neighbour
        of its own. Blockers follow the vacuum's rules
        (conditions.vacuum_condition_offsets): never x, a corner of this
        block, or a diagonal neighbour of x (that would block x itself);
        never two blockers diagonal to each other; only free, on-board
        cells. A block with a corner off the board, or a chosen corner, is
        skipped (it can never become a seat that way).

        Returns a set of frozensets of blocker ids (plain ids, untagged) -
        a single blocker where two corners are already blocked, e.g.
        {(8,7)} for (9,5) in the frozen area, whose lower corners are the
        blocked border. A block with all three corners already blocked
        would make x a seat right now: there is no blocker to name, so it
        yields nothing here (the CPU places seats)."""
        from itertools import combinations, product
        rows, cols = m.shape
        diagonals = ((-1, -1), (-1, 1), (1, -1), (1, 1))
        out = set()
        for dr, dc in diagonals:
            corners = [(x[0] + dr, x[1]), (x[0], x[1] + dc), (x[0] + dr, x[1] + dc)]
            if any(not (0 <= r < rows and 0 <= c < cols) for r, c in corners):
                continue
            if any(m[k].state == StateEnum.chosen for k in corners):
                continue
            open_corners = [k for k in corners if m[k].state != StateEnum.blocked]
            if not open_corners:
                continue
            forbidden = set(corners) | {x} | {(x[0] + a, x[1] + b) for a, b in diagonals}
            per_corner = [[(k[0] + a, k[1] + b) for a, b in diagonals
                           if (k[0] + a, k[1] + b) not in forbidden
                           and 0 <= k[0] + a < rows and 0 <= k[1] + b < cols
                           and m[k[0] + a, k[1] + b].state == StateEnum.free]
                          for k in open_corners]
            for blockers in product(*per_corner):
                if any(abs(p[0] - q[0]) == 1 and abs(p[1] - q[1]) == 1
                       for p, q in combinations(blockers, 2)):
                    continue
                out.add(frozenset(blockers))
        return out

    @staticmethod
    def suspend_contradictory(mem, also=()):
        """The Base suspension step (a kernel later; 2026-11-12, Ivo: "If a
        cell A forces two cells that block each other, deprive A of its
        candidate status."): suspends the candidates in `also` - those an
        earlier run of this pass found refuted - and writes mem.suspended.
        Since 2026-11-21 it finds nothing itself: refutations are found by
        the pyramid during the pass (Base.blocked_level, (c, c)) and onepass
        reruns the pass with them suspended. What follows describes the
        detection it did until then, by a global walk over the map's
        single links:

        For every free cell A of a placement tile: its chain - every cell A
        forces through single links (size-1 conditions), map-wide. If two
        cells of A's chain plus A itself are diagonal neighbours - they block
        each other, so A can never validly be chosen - A is suspended: for
        the rest of this pass it is no candidate (Pyramid.is_candidate), so
        it starts no chain, is no start point at any level, and the n-ary
        step does not use it. Known cases: (3,5) on the swept map with seed
        0 (its chain reaches its own diagonal neighbours (2,4), (2,6)), and
        (16,17) / (16,15) with seed 2 (forced seats diagonal to each other).

        Not sticky: init_map clears it, and this step derives it again from
        the current state on every pass - once one of the conflicting cells
        is chosen, the contradiction is gone and A is a candidate again.
        Checked here before the n-ary step, from single links; a candidate
        that only becomes contradictory through the n-ary facts is caught
        after the pass (contradictory_after_nary), and onepass reruns the
        pass with it passed in `also` - suspended from the start.

        Returns the suspended set.
        """
        m = mem.map
        suspended = {a for a in also if m[a].state == StateEnum.free}
        mem.suspended = suspended
        Pyramid.set_suspended(suspended)
        return suspended

    @staticmethod
    def update_blocked(mem):
        """The base tiles' .blocked lists (2026-11-14; a kernel later), run
        when the round trips of a step reach their fixed point:
        - blocking pairs are added by every secondary pass
          (Base.blocked_level, 2026-11-21 - until then a global walk over
          the map's links, now Base.test.global_closure), so a pair shows up
          once both chains reach the tiles where they meet within one
          secondary pass;
        - self-blocking: (c, c) for every suspended candidate c - it forces
          two cells that block each other (Base.suspend_contradictory,
          contradictory_after_nary) - in the .blocked of c's own tile.
          These are the candidates onepass reports in mem.refuted; the
          CPU's placement step blocks them (Pyramid.block_explicit, 2026-11-16).
        The base tiles are new in every pass (build_level0), so the lists
        start empty."""
        base = mem.pyramid[0]
        size, origin = mem.tile_size, mem.origin
        for c in mem.suspended:
            ci, cj = (c[0] - origin) // size, (c[1] - origin) // size
            if c[0] >= origin and c[1] >= origin and ci < base.shape[0] and cj < base.shape[1]:
                base[ci, cj].blocked.add((c, c))

    @staticmethod
    def _single_forcers(m):
        """{a: cells a forces through a single link} over the whole map."""
        forcers = {}
        for idx in np.ndindex(m.shape):
            for condition in m[idx].forced_by:
                if len(condition) == 1:
                    (a, _s), = condition
                    forcers.setdefault(a, set()).add(idx)
        return forcers

    @staticmethod
    def contradictory_after_nary(mem):
        """The free candidates (not suspended) whose chain - single links and
        n-ary collapse targets, grown to its first contradiction
        (Base.chain_until_contradiction) - contains two diagonal neighbours:
        cells that block each other, so choosing the candidate leaves a 2x2
        block nothing can cover (2026-11-13, Ivo: "suspension check after
        the n-ary step"). Still a walk over the whole map's links, not over
        what the pyramid delivered (2026-11-21: to be moved onto the tiles,
        like Base.update_blocked).
        Superlattice swept maps: seed 0 (3,10), (3,11), (4,9), (4,11),
        (5,5), (5,10); seed 1 (9,11).

        Returns {c: (chain, pairs)} - see DeviceMemory.nary_refuted."""
        m = mem.map
        forcers = Base._single_forcers(m)
        found = {}
        for c in np.ndindex(m.shape):
            if m[c].state != StateEnum.free or not Pyramid.is_candidate(c):
                continue
            nary = {y: members for (c0, y), members in mem.collapsed.items() if c0 == c}
            chain, pairs = Base.chain_until_contradiction(c, forcers, nary)
            if pairs:
                found[c] = (chain, pairs)
        return found

    @staticmethod
    def chain_until_contradiction(c, forcers, nary=None):
        """What choosing c forces, grown layer by layer, up to the FIRST
        contradiction (2026-11-16, Ivo on (9,15), seed 1: "(9,15) creates
        seats (8,15) and (7,16) that block each other. They deserve a
        circle. But all others follow from a situation that we already
        flagged as self-contradictory. The problem is we still pretend
        (8,15) and (7,16) to be both placed and work through the
        consequences").

        Layer 0 is c; each next layer is what the previous one forces
        through single links (forcers: Base._single_forcers), plus every
        n-ary collapse target y of c (nary: {y: member sets}, from
        mem.collapsed) one of whose collapsed conditions has all its
        members in the chain by now - the order in which the n-ary step
        could have derived it. (Targets whose members never all appear -
        not expected - are added as one last layer.) Growth stops at the
        first layer that brings two cells blocking each other (diagonal
        neighbours): everything beyond would follow from placing both.
        All pairs of that layer are kept - each comes from consistent
        earlier layers.

        Returns (chain, pairs): chain up to and including that layer (c
        included), pairs its blocking cell pairs - empty (and the chain
        complete) if there is no contradiction."""
        nary = nary or {}
        chain, layer = set(), {c}
        while layer:
            chain |= layer
            pairs = Base.blocking_pairs(chain, chain)
            if pairs:
                return frozenset(chain), pairs
            layer = {y for x in layer for y in forcers.get(x, ())} - chain
            layer |= {y for y, members in nary.items()
                      if y not in chain and any(set(ms) <= chain for ms in members)}
            if not layer:
                layer = set(nary) - chain
        return frozenset(chain), frozenset()

    @staticmethod
    def blocking_pairs(cells1, cells2):
        """The pairs (x, y), x in cells1, y in cells2, that are diagonal
        neighbours - they block each other (2026-11-16). With cells1 ==
        cells2 each pair once, upper cell first."""
        out = set()
        for x in cells1:
            for dr, dc in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
                y = (x[0] + dr, x[1] + dc)
                if y in cells2 and (cells1 is not cells2 or dr == 1):
                    out.add((x, y))
        return frozenset(out)

    @staticmethod
    def _free_diagonals(m, x):
        """The free diagonal neighbours of cell x on the map."""
        rows, cols = m.shape
        out = set()
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            y = (x[0] + dr, x[1] + dc)
            if 0 <= y[0] < rows and 0 <= y[1] < cols and m[y].state == StateEnum.free:
                out.add(y)
        return out

    @staticmethod
    def self_blocking_level(mem):
        """Base step of pass 1b, self-blocking (2026-12-03, see
        Pyramid.self_blocking_pass), for every base tile:
        1. .sources, .transit, .sinks (skeleton_terms);
        2. .aliases: for every free cell of the tile, the id_ins whose chain
           reaches it (kept when there are any);
        3. every free cell a with a free diagonal neighbour is a source: if
           its chain reaches a diagonal neighbour inside the tile, a goes to
           .self_blocked; else it goes to .self_sources with the exits of
           its chain and the neighbours still reachable (a neighbour inside
           the tile that no id_in reaches cannot be reached any more)."""
        m = mem.map
        for tile in mem.pyramid[0].flat:
            tile.sources, tile.transit, tile.sinks = Base.skeleton_terms(tile)
            interior, forward, exits, _ = Base.edges(tile)
            by_id = Base.elements_by_id(tile)
            reached_by = {}
            for id_in in set(forward) - interior:
                for x in Base._walk_inside(forward[id_in], interior, forward):
                    reached_by.setdefault(x, set()).add(id_in)
            tile.aliases = {z: frozenset(ids) for z, ids in reached_by.items()
                            if by_id[z].state == StateEnum.free}
            paths, found = {}, {}
            for a, item in by_id.items():
                if item.state != StateEnum.free:
                    continue
                targets = Base._free_diagonals(m, a)
                if not targets:
                    continue
                cells = Base._walk_inside({a}, interior, forward)
                hit = sorted(targets & cells)
                if hit:
                    found[a] = hit[0]
                    continue
                ex = frozenset((o, e) for o in cells for e in exits.get(o, ()))
                targets = frozenset(t for t in targets if t not in interior or t in tile.aliases)
                if ex and targets:
                    paths[a] = (targets, ex)
            tile.self_sources, tile.self_blocked = paths, found

    @staticmethod
    def ineligible_up(mem, sites):
        """Base step of the ineligible pass, up (see Pyramid.ineligible_pass):
        .exit_links of every base tile, and .blocked_ins - the id_ins whose
        chain inside the tile reaches a cell of `sites`."""
        for tile in mem.pyramid[0].flat:
            tile.sources, tile.transit, tile.sinks = Base.skeleton_terms(tile)
            interior, forward, exits, _ = Base.edges(tile)
            tile.exit_links = {(o, e) for o, es in exits.items() for e in es}
            tile.blocked_ins = {a for a in set(forward) - interior
                                if Base._walk_inside(forward[a], interior, forward) & sites}

    @staticmethod
    def candidate_terms(tile):
        """A base tile's .sources limited to candidates (entries pass): for
        every free candidate c of the tile (forced or not), (c, id_out,
        id_exit) per exit link its chain inside the tile reaches, and
        (c, DUMMY, DUMMY) if it reaches a cell that forces nothing. Also
        from the cells y of .collapses[c] (n-ary step), for any candidate c,
        of this tile or not."""
        interior, forward, exits, _ = Base.edges(tile)
        by_id = Base.elements_by_id(tile)
        terms = set()
        starts = {c: {c} for c in interior
                  if by_id[c].state == StateEnum.free and Pyramid.is_candidate(c)}
        # n-ary collapses kept in the tile (Ivo, 2026-12-11): c's chain goes
        # on from each y of .collapses[c] - also for a c of another tile
        for c, ys in tile.collapses.items():
            if Pyramid.is_candidate(c):
                starts.setdefault(c, set()).update(ys)
        for c, start in starts.items():
            cells = Base._walk_inside(start, interior, forward)
            terms |= {(c, o, e) for o in cells for e in exits.get(o, ())}
            if any(not forward.get(x) and not exits.get(x) for x in cells):
                terms.add((c, DUMMY, DUMMY))
        return terms

    @staticmethod
    def entries_up(mem):
        """Base step of the entries pass, up: .transit, .sinks (skeleton),
        .sources limited to candidates, .ins."""
        for tile in mem.pyramid[0].flat:
            _src, tile.transit, tile.sinks = Base.skeleton_terms(tile)
            tile.sources = Base.candidate_terms(tile)
            interior, forward, _exits, _ = Base.edges(tile)
            tile.ins = set(forward) - interior

    @staticmethod
    def entries_base(mem):
        """Base step of the entries pass, after the descent: each tile's own
        free candidates join its .entries as c: {c}, the cells y of
        .collapses[c] (n-ary step) as y, and .simultaneous groups the
        entries by placement tile."""
        for tile in mem.pyramid[0].flat:
            for c, item in Base.elements_by_id(tile).items():
                if item.state == StateEnum.free and Pyramid.is_candidate(c):
                    tile.entries.setdefault(c, set()).add(c)
            for c, ys in tile.collapses.items():
                if Pyramid.is_candidate(c):
                    tile.entries.setdefault(c, set()).update(ys)
            tile.simultaneous = {}
            for c, ids in tile.entries.items():
                if c in COMPOUNDS:
                    continue        # a compound has no placement tile
                tile.simultaneous.setdefault(Pyramid.placement_tile_of(c), {})[c] = frozenset(ids)

    @staticmethod
    def entry_pairs_level(mem):
        """Base step of the blocked pairs (entries pass, second pass), two
        kernels: 1. every tile's reach of each entry candidate - the cells
        of the tile its chain covers, from the entry ids (or c itself);
        2. every tile: for each of its cells a and each diagonal neighbour
        b (in this tile or the next, read from 1.), the pairs (c1, c2) with
        c1 reaching a, c2 reaching b, c1 != c2, of different placement tiles
        (one placement tile never has two chosen) -> .pairs; those whose
        both chains also leave the tile -> .pairs_up. The reach exists only
        during this step."""
        reach_of = {}
        for tile in mem.pyramid[0].flat:
            interior, forward, _exits, _ = Base.edges(tile)
            for c, ids in tile.entries.items():
                if c in COMPOUNDS:
                    continue        # pairs of real candidates only
                start = set()
                for x in ids:
                    start |= {x} if x in interior else forward.get(x, set()) & interior
                for y in Base._walk_inside(start, interior, forward):
                    reach_of.setdefault(y, set()).add(c)
        for tile in mem.pyramid[0].flat:
            pairs = set()
            for a in Base.elements_by_id(tile):
                for da, db in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    b = (a[0] + da, a[1] + db)
                    for c1 in reach_of.get(a, ()):
                        for c2 in reach_of.get(b, ()):
                            if c1 != c2 and Pyramid.placement_tile_of(c1) != Pyramid.placement_tile_of(c2):
                                pairs.add((min(c1, c2), max(c1, c2)))
            leaving = Pyramid._leaving(tile)
            tile.pairs = pairs
            tile.pairs_up = {p for p in pairs if leaving(p[0]) and leaving(p[1])}

    @staticmethod
    def entry_pairs_base(mem):
        """Last step of the blocked pairs: .blocked_pairs - the pairs of
        .pairs_down whose both candidates are entries of the tile."""
        for tile in mem.pyramid[0].flat:
            tile.blocked_pairs = {p for p in tile.pairs_down if p[0] in tile.entries and p[1] in tile.entries}

    @staticmethod
    def generate_compounds(simultaneous, blocked_pairs, min_size=2):
        """The compounds of a tile (Ivo, 2026-12-10: "we should not generate
        compound ids containing blocked pairs"): every set of candidates
        with at most one per group of simultaneous ({placement tile: {c:
        ids}}) and no pair of blocked_pairs, of min_size or more members.
        Blocked combinations are skipped while generating (depth first over
        the groups, a candidate added only if it blocks no member so far) -
        unlike bruteforce.generate_compound_candidates +
        prune_blocked_compound_candidates, which build the whole product
        first. Returns a list of frozensets, sorted."""
        groups = [sorted(simultaneous[g]) for g in sorted(simultaneous)]
        blocked = {}
        for a, b in blocked_pairs:
            blocked.setdefault(a, set()).add(b)
            blocked.setdefault(b, set()).add(a)
        out = []

        def grow(k, members):
            if k == len(groups):
                if len(members) >= min_size:
                    out.append(frozenset(members))
                return
            grow(k + 1, members)
            for c in groups[k]:
                if not blocked.get(c, set()) & set(members):
                    grow(k + 1, members + [c])
        grow(0, [])
        return sorted(out, key=lambda f: (len(f), sorted(f)))

    @staticmethod
    def compound_links(mem, tile, members, aliases):
        """The links a compound creates in and around a base tile: (y,
        condition) for every free cell y of the tile or within 2 cells of it
        (a condition spans up to two cells), not an alias of a member (a
        member forcing y alone is no compound fact), with
        a pair or triple condition whose cells are all aliases of the
        members together, but not of any proper subset (each member
        needed). aliases: {c: cells chosen whenever c is}. A condition has
        at most 3 cells, so only compounds of 2 or 3 members can create
        one."""
        m = mem.map
        union = set().union(*(aliases[c] for c in members))
        links = []
        if len(members) > 3:
            return links
        rows, cols = m.shape
        (r0, r1), (c0, c1) = tile.realm
        for y in ((r, c) for r in range(max(0, r0 - 2), min(rows, r1 + 2))
                  for c in range(max(0, c0 - 2), min(cols, c1 + 2))):
            if y in union or m[y].state != StateEnum.free:
                continue
            for condition in m[y].forced_by:
                cells = frozenset(pos for pos, _s in condition)
                if len(cells) < 2 or not cells <= union:
                    continue
                if all(not cells <= set().union(*(aliases[d] for d in members if d != c)) for c in members):
                    links.append((y, cells))
        return sorted(links, key=lambda t: (t[0], sorted(t[1])))

    @staticmethod
    def candidate_aliases(mem):
        """{c: cells chosen whenever c is}, per candidate, from the entries
        pass: in every base tile c enters, its entry ids and the tile's
        cells its chain reaches from them (single links; c itself when it
        lies in the tile). A tile reads them for its neighbourhood too: a
        condition of one of its cells can name cells of the neighbouring
        tiles (Ivo, 2026-12-10)."""
        aliases = {}
        for tile in mem.pyramid[0].flat:
            interior, forward, _exits, _ = Base.edges(tile)
            for c, ids in tile.entries.items():
                start = set()
                for x in ids:
                    start |= {x} if x in interior else forward.get(x, set()) & interior
                aliases.setdefault(c, set()).update(set(ids) | Base._walk_inside(start, interior, forward))
        return aliases

    @staticmethod
    def single_candidate_collapses(mem, aliases=None, neighbours=True):
        """N-ary link generation, step 1 (Ivo, 2026-12-10): full collapses
        for single candidates. Per base tile T and every candidate c whose
        aliases (Base.candidate_aliases) come near T - c enters T or one of
        its 8 neighbours: a condition of a cell of T may name cells of the
        neighbouring tiles, so c can collapse terms in T even with a single
        entry into T, or none - and every free cell y of T that is no alias
        of c: a pair or triple condition of y whose cells are all aliases
        of c collapses to the new single link c -> y. Each y is looked at
        by its own tile only. neighbours=False: only the candidates entering
        T (to show what the neighbours add). Returns sorted (c, y,
        condition cells)."""
        m = mem.map
        base = mem.pyramid[0]
        aliases = Base.candidate_aliases(mem) if aliases is None else aliases
        out = set()
        for (ti, tj), tile in np.ndenumerate(base):
            near = set()
            span = (-1, 0, 1) if neighbours else (0,)
            for di in span:
                for dj in span:
                    if 0 <= ti + di < base.shape[0] and 0 <= tj + dj < base.shape[1]:
                        near |= set(base[ti + di, tj + dj].entries)
            for y, item in Base.elements_by_id(tile).items():
                if item.state != StateEnum.free:
                    continue
                # smallest condition first (sorted - set order varies from run to run)
                conditions = sorted((frozenset(pos for pos, _s in cond) for cond in item.forced_by),
                                    key=lambda cs: (len(cs), sorted(cs)))
                for c in sorted(c for c in near if c not in COMPOUNDS):
                    if y in aliases[c]:
                        continue
                    for cells in conditions:
                        if len(cells) >= 2 and cells <= aliases[c]:
                            out.add((c, y, cells))
                            break
        return sorted(out, key=lambda t: (t[0], t[1], sorted(t[2])))

    @staticmethod
    def self_contradictory(aliases):
        """The candidates whose aliases hold two cells that block each other
        (diagonal neighbours): choosing one leaves a 2x2 block nothing can
        cover - its first contradiction (n-ary step). Still a check over each
        candidate's alias set gathered from all tiles."""
        return {c for c, cells in aliases.items()
                if any((a[0] + 1, a[1] + d) in cells for a in cells for d in (-1, 1))}

    @staticmethod
    def unit_members(u):
        """The candidates a unit of the n-ary step stands for: a compound's
        members, or the candidate itself."""
        return COMPOUNDS.get(u, frozenset({u}))

    @staticmethod
    def full_aliases(aliases):
        """Aliases of every unit with a compound's own chain added to the
        union of its members' aliases (a compound is chosen when all its
        members are)."""
        out = {}
        for u, cells in aliases.items():
            if u in COMPOUNDS:
                cells = set(cells).union(*(aliases.get(c, {c}) for c in COMPOUNDS[u]))
            out[u] = set(cells)
        return out

    @staticmethod
    def compound_collapses(mem, full, blocked, max_members=3):
        """N-ary link generation, step 2 (Ivo, 2026-12-17: "do step 2 with
        neighbour compounds"): full collapses of compounds. Per base tile T,
        the units - candidates and compounds - entering T or one of its 8
        neighbours (a condition of a cell of T names cells of the
        neighbouring tiles; seed 23e: (11,16) + (17,9) force (13,15) in a
        tile neither enters). For every free cell y of T and each pair or
        triple condition of y: per cell, the minimal member sets of the
        units forcing it; every union M of one such set per cell is a
        compound if it is:
        - two or more candidates (a compound's own derived cells count
          for its members), of different placement tiles, at most
          max_members (a condition has at most 3 cells);
        - minimal: no candidate of M can be left out;
        - no pair of M in `blocked` (two candidates whose aliases block each
          other) and no contradictory compound (mem.blocked_compounds)
          inside M;
        - y no alias of a unit whose members lie in M (forced already);
        - y blocks no cell forced by M - else M is contradictory at once
          (mem.blocked_compounds, no link).
        Returns sorted (M, y, condition cells)."""
        base = mem.pyramid[0]
        bad_sets = list(mem.blocked_compounds)
        members_of = {u: Base.unit_members(u) for u in full}
        holding = {}                    # cell -> units whose aliases hold it
        for u, cells_u in full.items():
            for x in cells_u:
                holding.setdefault(x, []).append(u)
        out = {}
        for (ti, tj), tile in np.ndenumerate(base):
            units = set()
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if 0 <= ti + di < base.shape[0] and 0 <= tj + dj < base.shape[1]:
                        units |= set(base[ti + di, tj + dj].entries)
            units = sorted((u for u in units if u in full), key=repr)
            unit_set = set(units)
            for y, item in Base.elements_by_id(tile).items():
                if item.state != StateEnum.free:
                    continue
                for condition in sorted(item.forced_by, key=lambda cd: (len(cd), sorted(p for p, _s in cd))):
                    cells = sorted(pos for pos, _s in condition)
                    if len(cells) < 2:
                        continue
                    # per cell: the minimal member sets of the units forcing it
                    options = []
                    for p in cells:
                        sets_ = {members_of[u] for u in holding.get(p, ()) if u in unit_set
                                 and len(members_of[u]) <= max_members}
                        options.append([a for a in sets_ if not any(b < a for b in sets_)])
                    if not all(options):
                        continue
                    forced_by_y = holding.get(y, ())

                    def covers(mm):
                        return all(any(a <= mm for a in opts) for opts in options)
                    for combo in set(frozenset().union(*cmb) for cmb in product(*options)):
                        members = combo
                        if len(members) < 2 or len(members) > max_members:
                            continue        # one candidate: step 1
                        if any(covers(members - {c}) for c in members):
                            continue        # not minimal
                        tiles_ = [Pyramid.placement_tile_of(c) for c in members]
                        if len(set(tiles_)) < len(tiles_):
                            continue        # two of one placement tile
                        if any((a, b) in blocked for a in members for b in members):
                            continue
                        if any(bs <= members for bs in bad_sets):
                            continue
                        if any(members_of[u] <= members for u in forced_by_y):
                            continue        # forced already
                        union = set().union(*(full[u] for u in units if members_of[u] <= members))
                        if any((y[0] + dr, y[1] + dc) in union for dr in (-1, 1) for dc in (-1, 1)):
                            # y blocks a cell the compound forces: the compound
                            # is contradictory at once - no link, recorded
                            pair = next((y, (y[0] + dr, y[1] + dc)) for dr in (-1, 1) for dc in (-1, 1)
                                        if (y[0] + dr, y[1] + dc) in union)
                            mem.blocked_compounds.setdefault(members, (pair, None))
                            bad_sets.append(members)
                            continue
                        out.setdefault((members, y), frozenset(cells))
        # a compound found contradictory in this call drops its links too
        return sorted(((mm, y, cs) for (mm, y), cs in out.items()
                       if not any(bs <= mm for bs in bad_sets)), key=lambda t: (sorted(t[0]), t[1]))


    @staticmethod
    def compounds_base(mem):
        """Last step of the entries pass, per base tile: precompounds - a
        local {compound id: frozenset of candidates} from .simultaneous and
        .blocked_pairs (Base.generate_compounds; ids minted per member set
        over the whole map, mem.compound_ids) - and .compounds_def, the
        precompounds that create a link (Base.compound_links). Aliases of a
        candidate c: its entry ids and the cells its chain reaches from them,
        in every base tile it enters (kernel 1, as in
        Base.entry_pairs_level) - read by a tile for its neighbourhood, so a
        cell next to the tile that a member forces alone is recognised.
        Returns {tile index: precompounds}."""
        aliases = Base.candidate_aliases(mem)
        result = {}
        for idx, tile in np.ndenumerate(mem.pyramid[0]):
            precompounds = {get_or_create_compound(mem.compound_ids, f): f
                            for f in Base.generate_compounds(tile.simultaneous, tile.blocked_pairs)}
            tile.compounds_def = {cid: f for cid, f in precompounds.items()
                                  if Base.compound_links(mem, tile, f, aliases)}
            result[idx] = precompounds
        return result

    @staticmethod
    def ineligible_down(mem, sites):
        """Base step of the ineligible pass, down: the free cells of each
        tile whose chain inside the tile reaches a site, or leaves the tile
        through one of its .blocked_exits -> .ineligible."""
        for tile in mem.pyramid[0].flat:
            interior, forward, exits, _ = Base.edges(tile)
            by_id = Base.elements_by_id(tile)
            tile.ineligible = set()
            for x, item in by_id.items():
                if item.state != StateEnum.free:
                    continue
                cells = Base._walk_inside({x}, interior, forward)
                if cells & sites or any((o, e) in tile.blocked_exits for o in cells for e in exits.get(o, ())):
                    tile.ineligible.add(x)

    @staticmethod
    def build_level0(mem):
        """The Base step (a kernel later): reads mem.map, writes
        mem.pyramid[0] - every whole tile of the map as a CoreItem (tiles),
        with its .links computed (update_links). Starts a new pyramid:
        any earlier levels are dropped."""
        grid = Base.tiles(mem)
        for tile in grid.flat:
            Base.update_links(tile)
        mem.pyramid = [grid]
        return grid

    @staticmethod
    def tile(mem, ci, cj):
        """Base tile (ci, cj): a CoreItem over mem.map's cells origin +
        ci*tile_size .. +tile_size (rows) and the same for columns - cut to
        the map (mem.clip). Its .links is empty until update_links runs."""
        size = mem.tile_size
        rows, cols = mem.map.shape
        r0, c0 = mem.origin + ci * size, mem.origin + cj * size
        r1, c1 = min(rows, r0 + size), min(cols, c0 + size)
        r0, c0 = max(0, r0), max(0, c0)
        return CoreItem(mem.map[r0:r1, c0:c1], margin=None, realm=((r0, r1), (c0, c1)))

    @staticmethod
    def tiles(mem):
        """Every tile of mem.map, as an object array of base CoreItems indexed
        (ci, cj). Whole tiles only - cells before `origin` or in a partial
        tile at the far edge belong to no tile - unless mem.clip: then the
        lattice covers the whole map and the edge tiles are cut to it
        (2026-11-15). .links not yet computed."""
        rows, cols = mem.map.shape
        if getattr(mem, "clip", False):
            n_r = -(-(rows - mem.origin) // mem.tile_size)
            n_c = -(-(cols - mem.origin) // mem.tile_size)
        else:
            n_r = max(0, (rows - mem.origin) // mem.tile_size)
            n_c = max(0, (cols - mem.origin) // mem.tile_size)
        if n_r == 0 or n_c == 0:
            raise ValueError(f"no whole {mem.tile_size}x{mem.tile_size} tile fits in a "
                             f"{rows}x{cols} map from origin {mem.origin}")
        grid = np.empty((n_r, n_c), dtype=object)
        for ci in range(n_r):
            for cj in range(n_c):
                grid[ci, cj] = Base.tile(mem, ci, cj)
        return grid

    @staticmethod
    def elements_by_id(tile):
        """{absolute cell_id: SquareItem} for every one of a base tile's
        elements. Used by edges, which needs to look an id up by its
        absolute (row, col) position."""
        (row_start, _), (col_start, _) = tile.realm
        rows, cols = tile.elements.shape
        return {(row_start + li, col_start + lj): tile.elements[li, lj]
                for li in range(rows) for lj in range(cols)}

    @staticmethod
    def edges(tile):
        """The two kinds of single-link edges of a base tile (was
        CoreItem._base_edges), plus a placement_status lookup for every id
        touched. Shared by update_links and consume_aliases_down.

        - forward_edges: forcer_id -> set of cell_id, from each interior
          cell's own size-1 .forced_by condition {forcer_id} (forcer_id may
          be interior or external).
        - exit_edges: interior_cell -> set of external b, from each interior
          cell's own .forces, wherever (b, conditions) has b outside this
          tile and at least one condition in conditions is size 1 (this
          interior cell is b's sole remaining forcer for that condition).
        - status_of: id -> PlacementStatus, for every id that appeared as a
          forcer_id above (tag carried on the (id, status) condition member
          itself - see SquareItem.forced_by's own docstring) or as one of
          this tile's own cells (read directly off its .placement_status).

        No margin or whole-map access needed - SquareItem.forced_by/.forces
        are already global fields (built over the whole board by
        conditions.initial_map/conditions.update_forces, not scoped to any
        tile), so an interior cell's own .forces already names any external
        cell it directly forces.
        """
        by_id = Base.elements_by_id(tile)
        interior_ids = set(by_id)

        forward_edges = {}
        status_of = {}
        for cell_id, item in by_id.items():
            status_of[cell_id] = item.placement_status
            for condition in item.forced_by:
                if len(condition) == 1:
                    forcer_id, forcer_status = next(iter(condition))
                    forward_edges.setdefault(forcer_id, set()).add(cell_id)
                    status_of.setdefault(forcer_id, forcer_status)

        exit_edges = {}
        for cell_id, item in by_id.items():
            for b, conditions in item.forces:
                if b in interior_ids:
                    continue
                if any(len(c) == 1 for c in conditions):
                    exit_edges.setdefault(cell_id, set()).add(b)

        return interior_ids, forward_edges, exit_edges, status_of

    @staticmethod
    def reach(origin, start_nodes, interior_ids, forward_edges, exit_edges):
        """Breadth-first walk from start_nodes through interior_ids-only
        waypoints (via forward_edges), recording (origin, node, exit) for
        every exit link of every visited node. Shared base-level walk for
        update_links and consume_aliases_down - see edges for what the
        three edge/lookup structures mean.

        "Last cell inside" convention (Ivo, 2026-11-07): id_out is the LAST
        cell INSIDE the tile that has a link pointing out, not the cell
        outside it links to. That cell is then exactly the id_in of the
        neighbouring tile's own triple for the same chain (its forcer from
        outside), so a parent can join the two directly. Where the link
        actually points is the triple's third item, id_exit - one triple
        per exit link of that cell. Replaces the earlier "first cell
        outside" id_out, which never matched the next tile's id_in - see
        test_upstream_forced_by.py and upstream-forced-by.html /
        upstream-forced-by-current.html (project root).
        """
        frontier = {node for node in start_nodes if node in interior_ids}
        visited = set()
        found = set()
        while frontier:
            next_frontier = set()
            for node in frontier:
                if node in visited:
                    continue
                visited.add(node)
                for exit_id in exit_edges.get(node, ()):
                    found.add((origin, node, exit_id))
                for nxt in forward_edges.get(node, ()):
                    if nxt in interior_ids and nxt not in visited:
                        next_frontier.add(nxt)
            frontier = next_frontier
        return found

    @staticmethod
    def compute_links(tile):
        """A base tile's links, computed from its cells and returned (not
        stored - update_links stores them; the CoreItem-children half is
        Upstream.compute_links) - "we need only one item to force another
        item."

        A breadth-first walk (reach) from (a) every external id with a
        direct entry edge into the tile - a chain passing through, "how far
        the chosen items on different tiles can travel" - and (b) every one
        of this tile's own candidate cells (is_candidate) - a path
        originating there, added 2026-10-23, "for the placement tiles we
        also add to the list paths that originate inside the tile": a
        placement tile's own cells are genuine future placement decisions,
        unlike a transit tile's, which are only ever relays. Records
        (origin, last cell inside, exit) for every exit link of every
        reached cell. A candidate whose own cell links straight out gives
        (candidate, candidate, exit).

        A cell suspended for this pass (Base.suspend_contradictory) is no
        start at all, not even as an external id linking in (2026-11-12, Ivo:
        "do it" - a suspended cell leaves no trace in the pass). That cuts
        no chain that is not contradictory anyway: a chain that runs through
        a suspended cell contains that cell's own conflicting pair, so its
        start is suspended too.

        Ins that die (2026-11-07): a start whose chain forces at least one
        cell inside the tile but reaches no exit gets (start, DUMMY, DUMMY).
        A candidate that links to nothing gets nothing (nothing dies there),
        and a start with at least one exit gets no DUMMY even if another of
        its branches dies (Ivo, 2026-11-07: "partly dying starts get no
        dummy").
        """
        interior_ids, forward_edges, exit_edges, _status_of = Base.edges(tile)

        results = set()

        external_ins = {fid for fid in forward_edges
                        if fid not in interior_ids and fid not in SUSPENDED}
        for id_in in external_ins:
            found = Base.reach(id_in, forward_edges[id_in], interior_ids, forward_edges, exit_edges)
            # an external in always forces a cell inside (that is what makes
            # it an in), so no exit means its chain died in here
            results |= found or {(id_in, DUMMY, DUMMY)}

        candidate_starts = {cid for cid in interior_ids if Pyramid.is_candidate(cid)}
        for cell_id in candidate_starts:
            found = Base.reach(cell_id, {cell_id}, interior_ids, forward_edges, exit_edges)
            if not found and forward_edges.get(cell_id, set()) & interior_ids:
                found = {(cell_id, DUMMY, DUMMY)}
            results |= found

        return results

    @staticmethod
    def update_links(tile):
        """Set a base tile's .links to compute_links(tile)."""
        tile.links = Base.compute_links(tile)

    @staticmethod
    def skeleton_terms(tile):
        """A base tile's .sources, .transit and .sinks (2026-11-30, see
        CoreItem), computed from its cells' single links and returned as
        (sources, transit, sinks).

        One walk per start through the tile's cells (as in reach):
        - start: a free cell of the tile that no single link forces (from
          inside or outside) -> .sources: (start, last cell inside, exit)
          per exit link reached, (start, DUMMY, DUMMY) if it reaches a sink;
        - start: an id outside the tile linking into it -> .transit for
          the exit links reached, .sinks for the sinks reached.
        A sink is a cell of the tile with no single link to anything,
        inside or outside the tile; it is not named in the term (DUMMY)."""
        interior_ids, forward_edges, exit_edges, _status_of = Base.edges(tile)
        by_id = Base.elements_by_id(tile)
        forced = set().union(*forward_edges.values()) if forward_edges else set()

        def walk(origin, start):
            seen, frontier = set(), set(start) & interior_ids
            while frontier:
                seen |= frontier
                frontier = {n for x in frontier for n in forward_edges.get(x, ())
                            if n in interior_ids} - seen
            exits = {(origin, x, e) for x in seen for e in exit_edges.get(x, ())}
            dead = any(not forward_edges.get(x) and not exit_edges.get(x) for x in seen)
            sinks = {(origin, DUMMY, DUMMY)} if dead else set()
            return exits, sinks

        sources, transit, sinks = set(), set(), set()
        for x in interior_ids - forced:
            if by_id[x].state == StateEnum.free:
                exits, ends = walk(x, {x})
                sources |= exits | ends
        for id_in in set(forward_edges) - interior_ids:
            exits, ends = walk(id_in, forward_edges[id_in])
            transit |= exits
            sinks |= ends
        return sources, transit, sinks

    @staticmethod
    def skeleton_level(mem):
        """Set .sources, .transit and .sinks of every base tile
        (skeleton_terms). Not called by any pass yet."""
        for tile in mem.pyramid[0].flat:
            tile.sources, tile.transit, tile.sinks = Base.skeleton_terms(tile)

    @staticmethod
    def fanout_blocking_level(mem):
        """Base step of pass 1a, blocking without self-blocking (2026-12-02,
        see Pyramid.fanout_blocking_pass), for every base tile:
        1. .sources, .transit, .sinks (skeleton_terms);
        2. .blocked: the blocking list (as Base.branch_pairs) without
           self-blocking: a pair whose one cell's chain reaches the other
           inside the tile is dropped, and a side holds only the id_ins
           whose chain reaches the cell (not the cell itself);
        3. .fanouts: every free cell with at least two single links out,
           one branch per link (inside: the cells its chain reaches give the
           hits and the exits; a link out of the tile: no hits, that one
           exit);
        4. matching (Pyramid.match_branches) -> .blocked_explicit, then
           Pyramid.prune_fanout_blocking."""
        m = mem.map
        rows, cols = m.shape
        for tile in mem.pyramid[0].flat:
            tile.sources, tile.transit, tile.sinks = Base.skeleton_terms(tile)
            interior, forward, exits, _ = Base.edges(tile)
            by_id = Base.elements_by_id(tile)

            def walk(start):
                return Base._walk_inside(start, interior, forward)

            reached_by = {}
            for id_in in set(forward) - interior:
                for x in walk(forward[id_in]):
                    reached_by.setdefault(x, set()).add(id_in)
            blocked = {}
            for x, item in by_id.items():
                if item.state != StateEnum.free:
                    continue
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    y = (x[0] + dr, x[1] + dc)
                    if not (0 <= y[0] < rows and 0 <= y[1] < cols) or m[y].state != StateEnum.free:
                        continue
                    a, b = (x, y) if x < y else (y, x)
                    if (a, b) in blocked:
                        continue
                    if a in interior and b in interior and (b in walk({a}) or a in walk({b})):
                        continue            # self-blocking: pass 1b
                    blocked[(a, b)] = tuple(frozenset(reached_by.get(z, ())) if z in interior else None
                                            for z in (a, b))
            sides = {}
            for p in blocked:
                for i in (0, 1):
                    if p[i] in interior:
                        sides.setdefault(p[i], set()).add((p, i))
            fanouts = {}
            for f, item in by_id.items():
                if item.state != StateEnum.free:
                    continue
                inside = sorted(forward.get(f, set()) & interior)
                out = sorted(exits.get(f, ()))
                if len(inside) + len(out) < 2:
                    continue
                branches = []
                for s_ in inside:
                    cells = walk({s_})
                    hits = frozenset(h for x in cells for h in sides.get(x, ()))
                    ex = frozenset((o, e) for o in cells for e in exits.get(o, ()))
                    branches.append((hits, ex))
                branches += [(frozenset(), frozenset({(f, e)})) for e in out]
                fanouts[f] = tuple(branches)
            tile.blocked_explicit = Pyramid.match_branches(fanouts)
            tile.blocked, tile.fanouts = Pyramid.prune_fanout_blocking(blocked, fanouts, tile.blocked_explicit)

    @staticmethod
    def nary_level(mem, entries):
        """The n-ary step at base level (a kernel later; option 2, see
        Pyramid.round_trip): for every base tile, nary_links with that
        tile's simultaneous entries. entries: laid out like mem.pyramid[0],
        each a set of (candidate, cell) messages.

        nary_links reports the CELLS whose conditions it changed - they can
        lie in other tiles than the one whose entries produced them (an
        alias found in tile (1,1) can collapse a condition of a cell in tile
        (2,2)). Each changed cell marks the base tile that holds it. Keeps
        .forces consistent (update_forces) if anything changed. Returns a
        boolean array laid out like mem.pyramid[0] - True for every tile
        holding a changed cell."""
        tiles = mem.pyramid[0]
        changed_cells = set()
        for idx, tile in np.ndenumerate(tiles):
            changed_cells |= set(Base.nary_links(mem, tile, entries[idx]))
        changed = np.zeros(tiles.shape, dtype=bool)
        size, origin = mem.tile_size, mem.origin
        for r, c in changed_cells:
            ci, cj = (r - origin) // size, (c - origin) // size
            if 0 <= ci < tiles.shape[0] and 0 <= cj < tiles.shape[1]:
                changed[ci, cj] = True
        if changed_cells:
            update_forces(mem.map)
        return changed

    @staticmethod
    def nary_links(mem, tile, entries):
        """Term collapses for the candidates entering one base tile (2026-11-10,
        Ivo: "candidate (6,7) forces (6,6). one level up (6,6) gets alias
        (6,7). ... in cell (8,7) a term collapses, creating a link."; reworked
        2026-11-13: "only T should get informed because this is the only
        thing we wanted to know originally - which candidates from other
        tiles can reach T and cause term collapses there together").

        `entries`: the tile's simultaneous entries, (candidate, cell)
        messages from the round trip's descent - cell is where the
        candidate's chain enters the tile (the cell just outside, linking
        in) or one of the tile's own cells it passes through. The tile's
        own free candidates count as entries (c, c) as well.

        For every candidate c among them:
        1. Aliases of c: c itself, its entry cells, and every cell of this
           tile its chain reaches from there along single links (Base.edges)
           - whenever c is chosen, all of them are.
        2. Collapse, for every free cell y within reach of the aliases
           (conditions span up to two cells, so y can lie in another tile)
           and each of its pair or triple conditions:
           - ALL members aliases: y is forced by c. NO link is written into
             the map - the fact belongs to the tile T that holds y: T gets
             c's chain from y, (c, last cell of T, exit) per exit link, or
             (c, DUMMY, DUMMY) if it dies in T (Pyramid.add_links keeps the
             dummy rule). c's own tile learns nothing. y, and the cells its
             chain reaches inside T, become aliases of c too, and the
             collapse is repeated until nothing new collapses; beyond T, c's
             chain travels through T's exits and the pyramid. The members
             are noted in mem.collapsed[(c, y)] (for display);
           - two or more members aliases, but not all (2026-11-12, "partial
             collapses should be present in .condition data"): y - T's own
             cell - gets the reduced condition {c} + the non-alias members
             in mem.map;
           - exactly one member an alias: only a renaming - left out.
           Size-1 conditions are links already and are left alone.
        Compounds of several candidates completing a condition together are
        not done yet.

        Returns the set of cells whose tile learned something (a new triple
        for c in T, or a reduced condition) - nary_level marks their tiles
        for the climb back up. Before 2026-11-13 the full collapse wrote the
        single link c -> y into the map, which made c's own tile record an
        exit straight into T and gave every candidate with the same aliases
        the same long links.
        """
        m = mem.map
        rows, cols = m.shape
        base = mem.pyramid[0]
        size, origin = mem.tile_size, mem.origin
        interior_ids, forward_edges, _exit_edges, _status_of = Base.edges(tile)
        by_candidate = {}
        for candidate, cell in entries:
            by_candidate.setdefault(candidate, set()).add(cell)
        for cid in interior_ids:
            if Pyramid.is_candidate(cid) and m[cid].state == StateEnum.free:
                by_candidate.setdefault(cid, set()).add(cid)
        start = Base.entry_reach(mem, tile, entries)

        def tile_of(y):
            ci, cj = (y[0] - origin) // size, (y[1] - origin) // size
            if 0 <= ci < base.shape[0] and 0 <= cj < base.shape[1]:
                return base[ci, cj]
            return None

        changed = set()
        # sorted orders throughout (2026-11-13): set and frozenset order depends on
        # string hashing (the enum tags in the conditions) - with it, which
        # condition mem.collapsed records changed from run to run
        for candidate, cells in sorted(by_candidate.items()):
            if candidate in mem.nary_contradictory:
                continue            # already found impossible: derive nothing more
            aliases = set(start[candidate])
            c_member = (candidate, m[candidate].placement_status)

            def contradiction(cells_):
                """Two cells c forces that block each other: c is impossible.
                Recorded; the caller derives nothing more for c (2026-11-16)."""
                pairs = Base.blocking_pairs(cells_, cells_)
                if pairs:
                    mem.nary_contradictory[candidate] = (frozenset(cells_), pairs)
                return bool(pairs)

            collapsed_now = not contradiction(aliases)
            while collapsed_now:
                collapsed_now = False
                on_board = [a for a in aliases if 0 <= a[0] < rows and 0 <= a[1] < cols]
                r0 = max(0, min(a[0] for a in on_board) - 2)
                r1 = min(rows, max(a[0] for a in on_board) + 3)
                c0 = max(0, min(a[1] for a in on_board) - 2)
                c1 = min(cols, max(a[1] for a in on_board) + 3)
                for y in np.ndindex(r1 - r0, c1 - c0):
                    y = (y[0] + r0, y[1] + c0)
                    cell_y = m[y]
                    if y in aliases or cell_y.state != StateEnum.free:
                        continue
                    full, reduced = None, set()
                    for condition in sorted(cell_y.forced_by, key=lambda c: sorted(pos for pos, _s in c)):
                        if len(condition) < 2:
                            continue
                        others = frozenset(mem_ for mem_ in condition if mem_[0] not in aliases)
                        n_alias = len(condition) - len(others)
                        if n_alias == len(condition):
                            full = frozenset(pos for pos, _s in condition)
                            break
                        if n_alias >= 2:
                            reduced.add(others | {c_member})
                    if full is not None:
                        # y is forced by c (a valid fact as long as c's aliases so
                        # far are consistent - they are, or we had stopped)
                        mem.collapsed.setdefault((candidate, y), set()).add(full)
                        target = tile_of(y)
                        # y, and what its chain reaches inside its own tile T,
                        # become aliases - layer by layer, stopping at the first
                        # contradiction (2026-11-16, Ivo: "Everything derived
                        # from an impossible situation is worthless and can
                        # only be trouble"): then T gets no triple - it would
                        # carry c's chain on past the contradiction - and the
                        # collapses for c end here
                        grow, layer = set(), {y}
                        if target is not None:
                            t_interior, t_forward, t_exits, _st = Base.edges(target)
                        while layer:
                            grow |= layer
                            if contradiction(aliases | grow):
                                break
                            if target is None:
                                break
                            layer = {z for x in layer for z in t_forward.get(x, ())
                                     if z in t_interior} - grow - aliases
                        if candidate in mem.nary_contradictory:
                            collapsed_now = False
                            break
                        if target is not None:
                            new = Base.reach(candidate, {y}, t_interior, t_forward, t_exits) \
                                or {(candidate, DUMMY, DUMMY)}
                            before = set(target.links)
                            Pyramid.add_links(target, new)
                            if target.links != before:
                                changed.add(y)
                        # beyond T, c's chain travels through T's exits and the
                        # pyramid, not through this call
                        aliases |= grow
                        collapsed_now = True
                        continue
                    reduced -= cell_y.forced_by
                    if reduced:
                        cell_y.forced_by |= reduced
                        changed.add(y)
        return changed

    @staticmethod
    def entry_reach(mem, tile, entries):
        """The reach of each candidate in one base tile (2026-11-21).
        entries: the tile's simultaneous entries from the round trip's
        descent - its aliases (candidate, entry): a candidate, possibly far
        away, and the id where its chain enters the tile (the cell just
        outside, linking in) or a cell of the tile it passes through;
        inside the tile the entry stands for the candidate. The tile's own
        free candidates count as (c, c). The reach of a candidate: the
        candidate, its entries, and every cell of the tile they force over
        the tile's own single links - the cells chosen whenever the
        candidate is. Returns {candidate: cells}."""
        m = mem.map
        interior_ids, forward_edges, _exit_edges, _status_of = Base.edges(tile)
        by_candidate = {}
        for candidate, cell in entries:
            by_candidate.setdefault(candidate, set()).add(cell)
        for cid in interior_ids:
            if Pyramid.is_candidate(cid) and m[cid].state == StateEnum.free:
                by_candidate.setdefault(cid, set()).add(cid)
        out = {}
        for candidate, cells in by_candidate.items():
            aliases = {candidate}
            frontier = set()
            for cell in cells:
                aliases.add(cell)
                frontier |= {cell} if cell in interior_ids else forward_edges.get(cell, set()) & interior_ids
            while frontier:
                node = frontier.pop()
                if node in aliases and node not in cells:
                    continue
                aliases.add(node)
                frontier |= (forward_edges.get(node, set()) & interior_ids) - aliases
            out[candidate] = aliases
        return out

    @staticmethod
    def blocked_level(mem, entries):
        """Blocking pairs at base level, in every secondary pass (the round
        trip's descent to base level, 2026-11-21; a kernel later): from the
        base tiles' simultaneous entries - the aliases (candidate, entry) -
        each tile's reach of each candidate (Base.entry_reach), then every
        pair of candidates c1, c2 of DIFFERENT placement tiles whose reach
        (or themselves) contains two diagonal neighbours - choosing both
        forces two cells that block each other. (c1, c2), low id first, is
        ADDED to the .blocked of the base tile holding each of the two cells
        (once if it is the same tile); a pair straddling a tile edge reads
        the neighbour's reach. The reach exists only during this step: the
        levels above keep the pairs, never the cells (Ivo: "we should not
        have a .reach field at level L where we spell out every single cell
        reached by a candidate/supertile entry"). Two candidates of one
        placement tile are never both decisions (one per tile), so they are
        not paired. entries: laid out like mem.pyramid[0]."""
        m = mem.map
        base = mem.pyramid[0]
        size, origin = mem.tile_size, mem.origin

        def tile_of(x):
            ci, cj = (x[0] - origin) // size, (x[1] - origin) // size
            if x[0] >= origin and x[1] >= origin and ci < base.shape[0] and cj < base.shape[1]:
                return (ci, cj)
            return None

        def placement_tile_of(c):
            return ((c[0] - PLACEMENT_ORIGIN) // PLACEMENT_TILE_SIZE,
                    (c[1] - PLACEMENT_ORIGIN) // PLACEMENT_TILE_SIZE)

        reaching = {}           # cell -> candidates whose reach holds it (this step only)
        for idx, tile in np.ndenumerate(base):
            for c, cells in Base.entry_reach(mem, tile, entries[idx]).items():
                if m[c].state != StateEnum.free or not Pyramid.is_candidate(c):
                    continue
                for x in cells | {c}:
                    reaching.setdefault(x, set()).add(c)
        for x, cs1 in reaching.items():
            for dc in (-1, 1):
                y = (x[0] + 1, x[1] + dc)
                for c1 in cs1:
                    for c2 in reaching.get(y, ()):
                        if c1 != c2 and placement_tile_of(c1) == placement_tile_of(c2):
                            continue
                        pair = (c1, c2) if c1 <= c2 else (c2, c1)
                        for t in {tile_of(x), tile_of(y)} - {None}:
                            base[t].blocked.add(pair)

    @staticmethod
    def relink_level(mem, changed):
        """Up, at base level (option 2, see Pyramid.round_trip): for every
        base tile marked in `changed` (laid out like mem.pyramid[0]),
        recompute its links from its cells and ADD them to .links."""
        for idx, tile in np.ndenumerate(mem.pyramid[0]):
            if changed[idx]:
                Pyramid.add_links(tile, Base.compute_links(tile))

    @staticmethod
    def consume_aliases_down(tile, aliases_down):
        """The consume step at base level (the CoreItem-children half is
        Downstream.consume_aliases_down): fold `aliases_down` - this tile's
        inbox, the set its parent's Downstream.update_aliases_down collected
        for it - into its .links. Does not modify the set it is given.

        For every (origin, b) in aliases_down, b is either one of this
        tile's own cells (the chain passes through it) or, under the "last
        cell inside" convention, the cell just outside that links in (the
        chain enters here) - in that case the walk starts from the cells it
        links to, the same way update_links starts from an external id_in.
        Adds (origin, last cell inside, exit) for every exit link reached -
        origin, not b, since b is only ever a relay waypoint.

        Ins that die (2026-11-07, same rule as update_links): an origin
        whose chain enters this tile but reaches no exit through any of its
        messages gets (origin, DUMMY, DUMMY).
        """
        if not aliases_down:
            return
        interior_ids, forward_edges, exit_edges, _status_of = Base.edges(tile)
        found = {}       # origin -> triples with a real exit, over all its messages
        entered = set()  # origins whose chain enters this tile at all
        for origin, b in aliases_down:
            start = {b} if b in interior_ids else forward_edges.get(b, set()) & interior_ids
            if start:
                entered.add(origin)
            found.setdefault(origin, set()).update(
                Base.reach(origin, start, interior_ids, forward_edges, exit_edges))
        Pyramid.fold_into(tile, found, entered)

    # --- block-explicit pass (2026-11-27, see Pyramid.block_explicit_pass) -----

    @staticmethod
    def explicit_blocked_level(mem):
        """Base step of the block-explicit pass (a kernel later): for every
        base tile -
        1. the reach of its branches (branch_reach) and of its free cells
           (fanout_reach);
        2. the blocking list (branch_pairs) -> .explicit_blocked, keyed by
           the cell pair, each side's aliases the cell and the id_ins that
           force it;
        3. the fan-out list -> .explicit_fanout: every free cell f of the
           tile, its ids every cell its chain reaches in the tile - the entry
           cells and the tile's exit cells among them;
        4. Pyramid.match_fanout -> .explicit_refuted (a contradiction that
           stays inside the tile is found here)."""
        for tile in mem.pyramid[0].flat:
            reach = Base.branch_reach(tile)
            fan = Base.fanout_reach(tile)
            tile.explicit_blocked = Base.branch_pairs(mem, tile, reach)
            tile.explicit_fanout = {f: frozenset(cells) for f, (cells, _exits) in fan.items()}
            tile.explicit_exits = {x: frozenset(ys) for x, ys in Base.edges(tile)[2].items()}
            tile.explicit_refuted = Pyramid.match_fanout(tile.explicit_blocked, tile.explicit_fanout)
            tile.block_explicit = {}

    @staticmethod
    def _walk_inside(start, interior_ids, forward_edges):
        """Every interior cell reached from `start` along single links that
        stay inside the tile (start cells inside the tile included)."""
        seen = {x for x in start if x in interior_ids}
        frontier = list(seen)
        while frontier:
            x = frontier.pop()
            for y in forward_edges.get(x, ()):
                if y in interior_ids and y not in seen:
                    seen.add(y)
                    frontier.append(y)
        return seen

    @staticmethod
    def branch_reach(tile):
        """{id_in: cells inside the tile its chain forces} for every id_in
        of tile.links - dead ends ((id_in, DUMMY, DUMMY)) included. No
        candidates in this pass, so every id_in is a cell outside the tile
        with a link into it. The walk is compute_links' (edges + reach),
        keeping the visited cells instead of only the exit triples. Exists
        only during the step - the levels above keep ids, never the cells."""
        interior_ids, forward_edges, _exit_edges, _status = Base.edges(tile)
        out = {}
        for id_in in {a for a, _b, _c in tile.links}:
            if id_in == DUMMY or id_in in interior_ids:
                continue
            out[id_in] = Base._walk_inside(forward_edges.get(id_in, ()), interior_ids, forward_edges)
        return out

    @staticmethod
    def fanout_reach(tile):
        """{f: (cells, id_outs)} for every free cell f of the tile: the cells
        inside the tile its chain forces (f included) and the tile's id_outs
        (last cells inside with a link out) among them. The same walk as
        branch_reach, started at f. Gives the fan-out list."""
        interior_ids, forward_edges, exit_edges, _status = Base.edges(tile)
        by_id = Base.elements_by_id(tile)
        out = {}
        for f, item in by_id.items():
            if item.state != StateEnum.free:
                continue
            cells = Base._walk_inside({f}, interior_ids, forward_edges)
            out[f] = (cells, {x for x in cells if x in exit_edges})
        return out

    @staticmethod
    def branch_pairs(mem, tile, reach):
        """The blocking list of the tile: {(a, b): (aliases_a, aliases_b)}
        for every two cells a < b that block each other (diagonal
        neighbours), both free, at least one in this tile - every such pair,
        whatever forces it (an entry no forcer reaches is dropped on the way
        up). aliases of a cell in this tile: the cell and the id_ins whose
        branch reaches it (reach: branch_reach). A cell in a neighbouring
        base tile (a pair across the edge) gets None: that tile holds the
        same entry with its own side, and the two are joined further up
        (Upstream.lift_blocked)."""
        m = mem.map
        rows, cols = m.shape
        by_id = Base.elements_by_id(tile)
        forcers = {}
        for id_in, cells in reach.items():
            for x in cells:
                forcers.setdefault(x, set()).add(id_in)

        def side(x):
            return frozenset({x} | forcers.get(x, set())) if x in by_id else None

        out = {}
        for x, item in by_id.items():
            if item.state != StateEnum.free:
                continue
            for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                y = (x[0] + dr, x[1] + dc)
                if not (0 <= y[0] < rows and 0 <= y[1] < cols) or m[y].state != StateEnum.free:
                    continue
                a, b = (x, y) if x < y else (y, x)
                if (a, b) not in out:
                    out[(a, b)] = (side(a), side(b))
        return out

    class test:
        """Helpers for tests and display pages only (2026-11-21, Ivo: "move
        everything in Base, Pyramid, Upstream, Downstream that is only for
        test or display into a .test item") - nothing in the algorithm
        calls them."""

        @staticmethod
        def global_closure(mem, candidate, forcers=None, single_only=False):
            """Every cell `candidate` forces after a pass: the closure from it
            over the map's single links, together with its n-ary collapse
            targets (mem.collapsed) - which no map link records since
            2026-11-13 - and what those force in turn. Excludes the candidate.
            forcers: Base._single_forcers(mem.map), if already at hand."""
            if forcers is None:
                forcers = Base._single_forcers(mem.map)
            frontier = ([] if single_only else [y for (c, y) in mem.collapsed if c == candidate]) + [candidate]
            reached = set(frontier)
            while frontier:
                for y in forcers.get(frontier.pop(), ()):
                    if y not in reached:
                        reached.add(y)
                        frontier.append(y)
            reached.discard(candidate)
            return reached

        @staticmethod
        def refutation(mem, c):
            """Why the refuted candidate c (mem.refuted) is refuted, for
            display (2026-11-21): (chain, pairs) - the cells c forces up to
            its first contradiction and the pairs of them that block each
            other (Base.chain_until_contradiction over the map's single
            links), or, for one refuted only through n-ary facts, what
            mem.nary_refuted kept."""
            chain, pairs = Base.chain_until_contradiction(c, Base._single_forcers(mem.map))
            if not pairs and c in mem.nary_refuted:
                return mem.nary_refuted[c]
            return chain, pairs

        @staticmethod
        def blocking_cells(mem, c1, c2):
            """Why candidates c1 and c2 block each other after a pass: the pairs
            (x, y) with x forced by c1 (or c1), y forced by c2 (or c2), diagonal
            neighbours (Base.update_blocked's rule)."""
            forcers = Base._single_forcers(mem.map)
            return Base.blocking_pairs(Base.test.global_closure(mem, c1, forcers) | {c1},
                                       Base.test.global_closure(mem, c2, forcers) | {c2})


class Upstream:
    """The up step - stateless; reads and writes DeviceMemory.pyramid."""

    @staticmethod
    def update_links(core):
        """Set .links of a core whose children are CoreItems to
        compute_links(core)."""
        core.links = Upstream.compute_links(core)

    @staticmethod
    def update_blocked(mem, level):
        """The .blocked lists of mem.pyramid[level] (2026-11-14): each
        supertile's is the union of its children's - every blocking pair
        and self-blocking candidate found in its realm. The old CoreItem
        rule "id0 forces both of a child's blocked pair -> id0 is
        self-blocking" (2026-10-29) needs no step of its own any more: such
        an id0 forces two cells that block each other, so the suspension
        steps already suspend it, and it arrives here as (id0, id0)."""
        for core in mem.pyramid[level].flat:
            core.blocked = set().union(*(child.blocked for child in core.elements.flat))

    @staticmethod
    def relink_level(mem, level, changed_below):
        """Up, one level (option 2, see Pyramid.round_trip): every CoreItem
        of mem.pyramid[level] with a child marked in `changed_below` (laid
        out like mem.pyramid[level-1]) recomputes its links from its
        children and ADDS them to .links. Returns the marks for this level,
        for the next one up."""
        parents = mem.pyramid[level]
        changed = np.zeros(parents.shape, dtype=bool)
        for (pi, pj), core in np.ndenumerate(parents):
            if changed_below[3 * pi:3 * pi + 3, 3 * pj:3 * pj + 3].any():
                Pyramid.add_links(core, Upstream.compute_links(core))
                changed[pi, pj] = True
        return changed

    @staticmethod
    def compute_links(core):
        """The links of a core whose children are CoreItems, computed and
        returned (not stored - update_links stores them; the base-level half
        is Base.compute_links): the children's .links, joined by compose_up
        (one child's id_out is the next child's id_in).

        Start points (Ivo, 2026-11-07): every child id_in outside this realm
        (a chain entering from outside), plus every child id_in that is a
        candidate (is_candidate) - wherever inside this realm it lies. An
        id_in inside this realm that is not a candidate is an ordinary cell
        of some child - a relay waypoint, not a start - and is dropped here
        (the reason for the 2026-10-25 require_external_origin fix: such an
        origin, once interior, is not a placement decision).
        """
        child_links = set()
        for child in core.elements.flat:
            child_links |= child.links
        origins = {a for a, _b, _c in child_links
                   if not Pyramid.in_realm(a, core.realm) or Pyramid.is_candidate(a)}
        return Upstream.compose_up(child_links, Pyramid.child_exits(core), origins)

    @staticmethod
    def compose_up(child_links, exits, origins):
        """Compose children's (id_in, id_out, id_exit) triples into the
        bigger realm's own .links - the walk behind update_links.

        "Last cell inside" convention (2026-11-07, see Base.reach): a
        child's id_out is its own last cell, and that same cell is the id_in
        of the neighbouring child's triple for the same chain. So
        child_links, unioned across all children, chains directly: (a, b, _)
        in one child, (b, c, _) in the next. The earlier version (id_out =
        first cell outside) never found a continuation, because the next
        child's pair started one cell earlier - every chain was cut at the
        first border between two children
        (test_three_tile_straight_chain_joins_across_child_borders).

        exits: {id_out: set of id_exit outside this realm}, read off the
        children's triples (a local view, see Pyramid.child_exits).
        origins: the ids to start from; the caller decides.

        Each origin is walked breadth-first along child_links (id_in ->
        id_out); for every visited node with exit links out of this realm,
        (origin, node, exit) is recorded per exit - node is then this core's
        own last cell inside. A node whose links only point into a sibling
        continues via that sibling's triples starting at it; if the sibling
        has none, or only (node, DUMMY, DUMMY), the chain died inside it
        and that branch ends.

        Ins that die (2026-11-07): an origin whose walk records no exit at
        all - every branch died somewhere inside this realm - is recorded as
        (origin, DUMMY, DUMMY), so the in stays visible further up. Every
        origin here has at least one child triple (that is how it became an
        origin), so its chain always enters this realm. DUMMY itself is
        never walked on.
        """
        edges = {}
        for a, b, _c in child_links:
            edges.setdefault(a, set()).add(b)

        results = set()
        for origin in origins:
            found = set()
            frontier = {origin}
            visited = set()
            while frontier:
                next_frontier = set()
                for node in frontier:
                    if node in visited or node == DUMMY:
                        continue
                    visited.add(node)
                    for exit_id in exits.get(node, ()):
                        found.add((origin, node, exit_id))
                    for nxt in edges.get(node, ()):
                        if nxt not in visited:
                            next_frontier.add(nxt)
                frontier = next_frontier
            results |= found or {(origin, DUMMY, DUMMY)}
        return results

    @staticmethod
    def build_level(mem, level):
        """The Upstream step (a kernel later): reads mem.pyramid[level-1],
        writes mem.pyramid[level] - the CoreItems of the level below,
        grouped 3x3 (at the far edge a group may be smaller, 2 or 1
        rows/cols, when the count is not a multiple of 3), each with its
        .links computed (update_links). A parent's realm is the bounding box
        of its children's realms. level must be len(mem.pyramid) (the next
        level to build)."""
        assert level == len(mem.pyramid), (level, len(mem.pyramid))
        below = mem.pyramid[level - 1]
        b_r, b_c = below.shape
        grid = np.empty(((b_r + 2) // 3, (b_c + 2) // 3), dtype=object)
        for pi in range(grid.shape[0]):
            for pj in range(grid.shape[1]):
                children = below[3 * pi:3 * pi + 3, 3 * pj:3 * pj + 3]
                first, last = children[0, 0].realm, children[-1, -1].realm
                realm = ((first[0][0], last[0][1]), (first[1][0], last[1][1]))
                parent = CoreItem(children.copy(), margin=None, realm=realm)
                Upstream.update_links(parent)
                grid[pi, pj] = parent
        mem.pyramid.append(grid)
        return grid

    @staticmethod
    def skeleton_combine(core):
        """Combine the children's .sources, .transit and .sinks (a 3x3
        array, smaller at the far edge) into core's own, relative to core's
        realm, plus core.internal (2026-12-01; base level: Base.skeleton_terms).
        Returns (sources, transit, sinks, internal).

        A child term (x, id_out, id_exit) whose id_exit lies in a sibling
        continues with that sibling's .transit and .sinks terms whose id_in
        is id_out ("last cell inside" convention). Walks:
        - from every child source s (unforced in the child, so unforced in
          core): exits of core reached -> (s, id_out, id_exit) in .sources,
          a dead end reached -> (s, DUMMY, DUMMY);
        - from every id_in outside core that a child's .transit / .sinks
          names: exits -> .transit, a dead end -> .sinks (id_in, DUMMY, DUMMY).
        .internal: every child term's handover to a sibling, (id_out,
        id_exit). A chain that ends in a cycle reaches nothing and adds no
        term (the open cases of skeleton_*.html)."""
        kids = [(idx, core.elements[idx]) for idx in np.ndindex(core.elements.shape)]

        def child_of(x):
            for idx, kid in kids:
                if Pyramid.in_realm(x, kid.realm):
                    return idx
            return None

        entering = {}      # (child, id_in) -> [(id_out, id_exit)]
        starts_src, starts_ext = {}, {}
        internal = set()
        for idx, kid in kids:
            for a, o, e in kid.transit | kid.sinks:
                entering.setdefault((idx, a), []).append((o, e))
                if not Pyramid.in_realm(a, core.realm):
                    starts_ext.setdefault(a, []).append((idx, o, e))
            for a, o, e in kid.sources:
                starts_src.setdefault(a, []).append((idx, o, e))
            for _a, o, e in kid.sources | kid.transit:
                if e != DUMMY and Pyramid.in_realm(e, core.realm):
                    internal.add((o, e))

        def walk(first):
            exits, dead, seen, stack = set(), False, set(), list(first)
            while stack:
                _idx, o, e = stack.pop()
                if o == DUMMY:
                    dead = True
                elif not Pyramid.in_realm(e, core.realm):
                    exits.add((o, e))
                else:
                    key = (child_of(e), o)
                    if key not in seen:
                        seen.add(key)
                        stack.extend((key[0], o2, e2) for o2, e2 in entering.get(key, ()))
            return exits, dead

        sources, transit, sinks = set(), set(), set()
        for s, first in starts_src.items():
            exits, dead = walk(first)
            sources |= {(s, o, e) for o, e in exits}
            if dead:
                sources.add((s, DUMMY, DUMMY))
        for a, first in starts_ext.items():
            exits, dead = walk(first)
            transit |= {(a, o, e) for o, e in exits}
            if dead:
                sinks.add((a, DUMMY, DUMMY))
        return sources, transit, sinks, internal

    @staticmethod
    def skeleton_level(mem, level):
        """Set .sources, .transit, .sinks and .internal of every CoreItem of
        mem.pyramid[level] (skeleton_combine). Not called by any pass yet."""
        for core in mem.pyramid[level].flat:
            core.sources, core.transit, core.sinks, core.internal = Upstream.skeleton_combine(core)

    @staticmethod
    def fanout_blocking_level(mem, level):
        """Upstream step of pass 1a (2026-12-02, see
        Pyramid.fanout_blocking_pass), for every CoreItem A of
        mem.pyramid[level], from the 3x3 children's .fanouts, .transit and
        .blocked:
        1. A's .sources, .transit, .sinks, .internal (skeleton_combine);
        2. every branch of every child fan-out is walked on from its exits
           into the siblings: entering sibling C through id o, it hits the
           sides of C's .blocked entries whose aliases hold o, and goes on
           along C's .transit terms (o, id_out, id_exit); an exit out of A
           stays an exit;
        3. matching (Pyramid.match_branches) -> A.blocked_explicit;
        4. A.blocked: the children's entries joined (a side known in one
           child, None in the other), each side lifted to A's ids: an alias
           outside A stays, an alias x inside A (a cell of sibling C) is
           replaced by the id_ins of C's .transit terms ending at x
           (recursively);
        5. Pyramid.prune_fanout_blocking."""
        for core in mem.pyramid[level].flat:
            core.sources, core.transit, core.sinks, core.internal = Upstream.skeleton_combine(core)
            kids = [(idx, core.elements[idx]) for idx in np.ndindex(core.elements.shape)]

            def child_of(x):
                for idx, kid in kids:
                    if Pyramid.in_realm(x, kid.realm):
                        return idx
                return None

            entering, ending, hits_at = {}, {}, {}
            for idx, kid in kids:
                for a, o, e in kid.transit:
                    entering.setdefault((idx, a), []).append((o, e))
                    ending.setdefault((idx, o), set()).add(a)
                for p, side_pair in kid.blocked.items():
                    for i, side in enumerate(side_pair):
                        for x in side or ():
                            hits_at.setdefault((idx, x), set()).add((p, i))

            fanouts = {}
            for _idx, kid in kids:
                for f, branches in kid.fanouts.items():
                    new = []
                    for hits, ex in branches:
                        hits, out, seen, stack = set(hits), set(), set(), list(ex)
                        while stack:
                            o, e = stack.pop()
                            if not Pyramid.in_realm(e, core.realm):
                                out.add((o, e))
                                continue
                            key = (child_of(e), o)
                            if key in seen:
                                continue
                            seen.add(key)
                            hits |= hits_at.get(key, set())
                            stack.extend(entering.get(key, ()))
                        new.append((frozenset(hits), frozenset(out)))
                    fanouts[f] = tuple(new)
            core.blocked_explicit = Pyramid.match_branches(fanouts)

            def lift(side):
                if side is None:
                    return None
                out, seen, stack = set(), set(), list(side)
                while stack:
                    x = stack.pop()
                    if x in seen:
                        continue
                    seen.add(x)
                    if not Pyramid.in_realm(x, core.realm):
                        out.add(x)
                    else:
                        stack.extend(ending.get((child_of(x), x), ()))
                return frozenset(out)

            joined = {}
            for _idx, kid in kids:
                for p, side_pair in kid.blocked.items():
                    old = joined.get(p, (None, None))
                    joined[p] = tuple(s if s is not None else t for s, t in zip(side_pair, old))
            blocked = {p: (lift(sa), lift(sb)) for p, (sa, sb) in joined.items()}
            core.blocked, core.fanouts = Pyramid.prune_fanout_blocking(blocked, fanouts, core.blocked_explicit)

    @staticmethod
    def self_blocking_level_up(mem, level):
        """Upstream step of pass 1b (2026-12-03, see
        Pyramid.self_blocking_pass), for every CoreItem A of mem.pyramid[level]:
        1. A's skeleton terms (skeleton_combine);
        2. every open path of a child is walked on from its exits into the
           siblings (entering sibling C through id o, it reaches the cells
           of C whose .aliases hold o, and goes on along C's .transit): if it
           reaches one of its targets, its source goes to A.self_blocked;
        3. A.aliases: the children's, lifted to ids outside A (as the sides
           of .blocked in pass 1a);
        4. A.self_sources: the paths still open - with exits out of A, and
           targets outside A or reachable from outside A."""
        for core in mem.pyramid[level].flat:
            core.sources, core.transit, core.sinks, core.internal = Upstream.skeleton_combine(core)
            kids = [(idx, core.elements[idx]) for idx in np.ndindex(core.elements.shape)]
            child_of = Upstream._child_finder(kids)
            entering, ending, reaches = {}, {}, {}
            for idx, kid in kids:
                for a, o, e in kid.transit:
                    entering.setdefault((idx, a), []).append((o, e))
                    ending.setdefault((idx, o), set()).add(a)
                for z, ids in kid.aliases.items():
                    for x in ids:
                        reaches.setdefault((idx, x), set()).add(z)
            found, walked = {}, {}
            for _idx, kid in kids:
                for a, (targets, ex) in kid.self_sources.items():
                    out, seen, stack, hit = set(), set(), list(ex), None
                    while stack and hit is None:
                        o, e = stack.pop()
                        if not Pyramid.in_realm(e, core.realm):
                            out.add((o, e))
                            continue
                        key = (child_of(e), o)
                        if key in seen:
                            continue
                        seen.add(key)
                        got = sorted(targets & reaches.get(key, set()))
                        if got:
                            hit = got[0]
                        stack.extend(entering.get(key, ()))
                    if hit is not None:
                        found[a] = hit
                    else:
                        walked[a] = (targets, frozenset(out))

            def lift(side):
                out, seen, stack = set(), set(), list(side)
                while stack:
                    x = stack.pop()
                    if x in seen:
                        continue
                    seen.add(x)
                    if not Pyramid.in_realm(x, core.realm):
                        out.add(x)
                    else:
                        stack.extend(ending.get((child_of(x), x), ()))
                return frozenset(out)

            aliases = {}
            for _idx, kid in kids:
                for z, ids in kid.aliases.items():
                    lifted = lift(ids)
                    if lifted:
                        aliases[z] = lifted
            paths = {}
            for a, (targets, out) in walked.items():
                targets = frozenset(t for t in targets if not Pyramid.in_realm(t, core.realm) or t in aliases)
                if out and targets:
                    paths[a] = (targets, out)
            core.self_blocked, core.aliases, core.self_sources = found, aliases, paths

    @staticmethod
    def _child_finder(kids):
        """child_of(x): the index of the child whose realm holds x, or None."""
        def child_of(x):
            for idx, kid in kids:
                if Pyramid.in_realm(x, kid.realm):
                    return idx
            return None
        return child_of

    @staticmethod
    def _leading_keys(core, kids, child_of, exits_blocked):
        """The (child, id) keys of `core` whose chain reaches a site: id is in
        that child's .blocked_ins, or the child's .transit term from id
        leads - inside core - to another such key, or out of core through a
        link in exits_blocked. A fixpoint over the keys (cycles allowed)."""
        succ, good = {}, set()
        for idx, kid in kids:
            for a in kid.blocked_ins:
                good.add((idx, a))
            for a, o, e in kid.transit:
                key = (idx, a)
                if Pyramid.in_realm(e, core.realm):
                    succ.setdefault(key, set()).add((child_of(e), o))
                elif (o, e) in exits_blocked:
                    good.add(key)
                else:
                    succ.setdefault(key, set())
        pred = {}
        for k, vs in succ.items():
            for v in vs:
                pred.setdefault(v, set()).add(k)
        stack = list(good)
        while stack:
            for k in pred.get(stack.pop(), ()):
                if k not in good:
                    good.add(k)
                    stack.append(k)
        return good

    @staticmethod
    def entries_up_level(mem, level):
        """Up step of the entries pass for mem.pyramid[level]: the children's
        candidate .sources, .transit, .sinks combined (skeleton_combine), and
        .ins - the children's ins from outside the realm."""
        for core in mem.pyramid[level].flat:
            core.sources, core.transit, core.sinks, core.internal = Upstream.skeleton_combine(core)
            core.ins = {a for kid in core.elements.flat for a in kid.ins
                        if not Pyramid.in_realm(a, core.realm)}

    @staticmethod
    def entry_pairs_up_level(mem, level):
        """Up step of the blocked pairs for mem.pyramid[level] (the pyramid
        of the entries pass, not rebuilt): .pairs - the children's
        .pairs_up; .pairs_up - those whose both chains also reach outside
        the realm (Pyramid._leaving)."""
        for core in mem.pyramid[level].flat:
            core.pairs = set().union(*(kid.pairs_up for kid in core.elements.flat))
            leaving = Pyramid._leaving(core)
            core.pairs_up = {p for p in core.pairs if leaving(p[0]) and leaving(p[1])}

    @staticmethod
    def ineligible_up_level(mem, level):
        """Up step of the ineligible pass for mem.pyramid[level]: skeleton
        terms, .exit_links (the children's links leaving the realm) and
        .blocked_ins (ids outside the realm whose chain into it reaches a
        site, through the children's .transit and .blocked_ins)."""
        for core in mem.pyramid[level].flat:
            core.sources, core.transit, core.sinks, core.internal = Upstream.skeleton_combine(core)
            kids = [(idx, core.elements[idx]) for idx in np.ndindex(core.elements.shape)]
            child_of = Upstream._child_finder(kids)
            core.exit_links = {(o, e) for _idx, kid in kids for o, e in kid.exit_links
                               if not Pyramid.in_realm(e, core.realm)}
            good = Upstream._leading_keys(core, kids, child_of, set())
            core.blocked_ins = {a for (_idx, a) in good if not Pyramid.in_realm(a, core.realm)}

    # --- block-explicit pass (2026-11-27, see Pyramid.block_explicit_pass) -----

    @staticmethod
    def lift_blocked_level(mem, level):
        """Upstream step of the block-explicit pass (a kernel later): every
        CoreItem of mem.pyramid[level] (its .links already composed by
        build_level) -
        1. merges its children's blocking lists (entries with the same key
           are one entry, per side the children's aliases united; None only
           if no child knows the side) and fan-out lists, and carries their
           .explicit_refuted;
        2. walks: walk_visits (origins) and fanout_visits (listed cells);
        3. matches: Pyramid.match_fanout on the children's ids, with each
           listed cell's ids replaced by everything its walk visits ->
           .explicit_refuted;
        4. lifts both lists to its own ids (lift_blocked), and matches
           again: an id on both sides of a lifted entry - an origin whose
           chain forks inside the realm (it lies outside the realm; the down
           pass relays it to its tile), or a carried listed cell."""
        for core in mem.pyramid[level].flat:
            blocked, fanout, refuted, exits = {}, {}, {}, {}
            for child in core.elements.flat:
                for key, (side_a, side_b) in child.explicit_blocked.items():
                    old_a, old_b = blocked.get(key, (None, None))
                    blocked[key] = (Upstream._union(old_a, side_a), Upstream._union(old_b, side_b))
                fanout.update(child.explicit_fanout)
                for x, ys in child.explicit_exits.items():
                    out = frozenset(y for y in ys if not Pyramid.in_realm(y, core.realm))
                    if out:
                        exits[x] = exits.get(x, frozenset()) | out
                for x, why in child.explicit_refuted.items():
                    refuted.setdefault(x, why)
            visits = Upstream.walk_visits(core)
            fan_visits = Upstream.fanout_visits(core, fanout)
            for x, why in Pyramid.match_fanout(blocked, fan_visits).items():
                refuted.setdefault(x, why)
            core.explicit_exits = exits
            for x, why in Upstream.lift_blocked(core, blocked, visits, fan_visits).items():
                refuted.setdefault(x, why)
            core.explicit_refuted = refuted
            core.block_explicit = {}

    @staticmethod
    def _union(a, b):
        """Two sides of one entry from two children, united; None is unknown."""
        if a is None:
            return b
        if b is None:
            return a
        return a | b

    @staticmethod
    def _link_graph(core):
        """{id_in: set of id_out} over the children's .links, DUMMY left out."""
        edges = {}
        for child in core.elements.flat:
            for a, b, _c in child.links:
                if b != DUMMY:
                    edges.setdefault(a, set()).add(b)
        return edges

    @staticmethod
    def _walk(edges, start):
        """Every id reached from `start` along edges, start included."""
        seen = set(start)
        frontier = list(seen)
        while frontier:
            x = frontier.pop()
            for y in edges.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    frontier.append(y)
        return seen

    @staticmethod
    def walk_visits(core):
        """{child id: set of core's origins whose walk reaches it} - the
        walk of compute_links / compose_up over the children's .links, from
        the same origins (no candidates in this pass: only the ids entering
        the realm from outside), keeping every node it visits (compose_up
        keeps only the exits). An origin reaches itself."""
        edges = Upstream._link_graph(core)
        origins = {a for child in core.elements.flat for a, _b, _c in child.links
                   if a != DUMMY and not Pyramid.in_realm(a, core.realm)}
        visits = {}
        for o in origins:
            for n in Upstream._walk(edges, {o}):
                visits.setdefault(n, set()).add(o)
        return visits

    @staticmethod
    def fanout_visits(core, fanout):
        """{f: every child id core's walk visits from f's ids} for the merged
        fan-out list (fanout: {f: child ids}) - the same walk as walk_visits,
        started at f's ids. A chain that leaves a child and enters a sibling
        is followed here; one that leaves the realm and comes back is
        followed one level up, where both lie inside."""
        edges = Upstream._link_graph(core)
        return {f: frozenset(Upstream._walk(edges, ids)) for f, ids in fanout.items()}

    @staticmethod
    def lift_blocked(core, blocked, visits, fan_visits):
        """The merged lists, lifted to core's own ids (Ivo, 2026-11-27:
        paths (id_in1, id_out1) (id_in2=id_out1, id_out2) --> (id_in1,
        id_out2) ... "This also changes .blocked.") - after the matching.
        Writes core.explicit_fanout and core.explicit_blocked; returns the
        refutations of the lifted entries (an id on both sides).
        - core.explicit_fanout: each f's ids become the exit cells of the
          realm (core.explicit_exits) its walk reached; f is dropped if none
          is left - its chain stays inside this realm.
        - core.explicit_blocked: each side's aliases become the core origins
          reaching any of them (visits), plus the listed cells kept above
          that are an alias of the side or whose walk reached one - without
          them a cell inside that reaches this side, and the other side only
          through another realm, would be lost (MC4 on
          block_explicit_matching.html). None stays None. An entry with a
          side left empty is dropped: nothing can force that cell any more
          from outside, and every cell inside has been matched."""
        exits = set(core.explicit_exits)
        kept = {}
        for f, seen in fan_visits.items():
            out = frozenset(seen & exits)
            if out:
                kept[f] = out
        core.explicit_fanout = kept
        carried = {}                       # id -> kept listed cells reaching it
        for f in kept:
            for n in fan_visits[f] | {f}:
                carried.setdefault(n, set()).add(f)

        def lift(side):
            if side is None:
                return None
            out = set()
            for n in side:
                out |= visits.get(n, set())
                out |= carried.get(n, set())
            return frozenset(out)

        lifted, refuted = {}, {}
        for key in sorted(blocked):
            side_a, side_b = (lift(x) for x in blocked[key])
            if side_a == frozenset() or side_b == frozenset():
                continue
            lifted[key] = (side_a, side_b)
            if side_a is not None and side_b is not None:
                for z in sorted(side_a & side_b):
                    refuted.setdefault(z, key)
        core.explicit_blocked = lifted
        return refuted

class Downstream:
    """The down step - stateless; reads and writes DeviceMemory.pyramid and
    DeviceMemory.inbox."""

    @staticmethod
    def down_level(mem, level):
        """The Downstream step for one level (a kernel later): reads
        mem.pyramid[level] and mem.inbox[level], updates the .links of
        mem.pyramid[level-1] and writes mem.inbox[level-1].

        For every CoreItem of the level, update_aliases_down(core, level,
        inherited) with inherited = its own inbox: every candidate whose
        chain reaches into a child - the children's own candidates
        (siblings informing each other) and every candidate the core
        received from its own parent, including candidates outside the core,
        like Z (Ivo, 2026-11-07: "all candidates must be copied down,
        including those outside P") - is delivered to each child it enters
        or passes through, and each child consumes that into its own .links
        (at level 1 the children are base tiles: Base.consume_aliases_down).
        The inbox each child was given goes to mem.inbox[level-1] at the
        child's own grid position (parent (pi, pj) has children (3*pi + i,
        3*pj + j)).

        At level 1 the base level is final: mem.map_after = mem.pyramid[0]
        (Ivo, 2026-11-07: "After updating the lowest CoreItem level
        Downstream writes the lowest-level array back").
        """
        parents = mem.pyramid[level]
        children = mem.pyramid[level - 1]
        child_inbox = Pyramid.empty_inbox(children.shape)
        for (pi, pj), core in np.ndenumerate(parents):
            told = Downstream.update_aliases_down(core, level, mem.inbox[level][pi, pj])
            for (i, j), messages in np.ndenumerate(told):
                child_inbox[3 * pi + i, 3 * pj + j] = messages
        mem.inbox[level - 1] = child_inbox
        if level == 1:
            mem.map_after = mem.pyramid[0]
        return child_inbox

    @staticmethod
    def update_aliases_down(core, level, inherited=frozenset()):
        """The down step for one core (added 2026-10-25 - "we need to follow
        through links between child supertiles of the same level"): tells
        each child about every candidate whose chain reaches into it, which
        the child's own up step can never see, then lets each child consume
        that into its own .links.

        Two sources, both delivered by the same walk (_walk):
        - the children's own candidates - every child id_in that
          is_candidate says is one. Example (Ivo's own): on a supertile with
          a 3x3 grid of children, (1,0) a placement tile - is there a path
          from (1,0) reaching all the way into (1,2), passing through
          (1,1)? Neither (1,0) nor (1,2) could find it alone;
        - `inherited`: what this core received from its own parent in this
          down pass, (candidate, cell) messages - see push_down.

        level: core's own level in the pyramid (base tiles are level 0, so
        level >= 1 here). It decides which consume step the children get:
        Base.consume_aliases_down for level 1 (children are base tiles),
        Downstream.consume_aliases_down above that.

        The inbox is a LOCAL variable, `aliases_down`: an object array with
        the same shape as core.elements, one set per child, built fresh on
        every call (Ivo, 2026-11-07: "make .aliases_down a local variable, a
        3x3 array of set type"). Returns it, so the caller (down_level, or a
        test) can see who was told what; down_level stores it in
        DeviceMemory.inbox as each child's `inherited` one level further
        down.
        """
        aliases_down = Downstream.inform(core, inherited)
        consume = Base.consume_aliases_down if level == 1 else Downstream.consume_aliases_down
        for idx in np.ndindex(core.elements.shape):
            consume(core.elements[idx], aliases_down[idx])
        return aliases_down

    @staticmethod
    def inform(core, inherited=frozenset()):
        """The message half of update_aliases_down, without the consume
        step: returns the local inbox array (shape of core.elements, one set
        per child) of (candidate, cell) messages - from the children's own
        candidates and from `inherited` (push_down). Reads only; changes
        nothing. Used directly by the read-only descent of
        Pyramid.round_trip (inform_level)."""
        aliases_down = Pyramid.empty_inbox(core.elements.shape)
        graph = Downstream._graph(core)
        _owners, edges, _exits = graph
        origins = {a for a in edges if a != DUMMY and Pyramid.is_candidate(a)}
        for origin in origins:
            Downstream._walk(core, graph, origin, origin, Pyramid.owning_child(core, origin), aliases_down)
        Downstream.push_down(core, inherited, aliases_down, graph)
        return aliases_down

    @staticmethod
    def inform_level(mem, level, inbox):
        """Down one level, read-only (option 2, see Pyramid.round_trip):
        inform for every CoreItem of mem.pyramid[level] with its own inbox
        (`inbox`, laid out like mem.pyramid[level]). Returns the children's
        inboxes, laid out like mem.pyramid[level-1] (parent (pi, pj) has
        children (3*pi + i, 3*pj + j)). Writes nothing to mem."""
        child_inbox = Pyramid.empty_inbox(mem.pyramid[level - 1].shape)
        for (pi, pj), core in np.ndenumerate(mem.pyramid[level]):
            for (i, j), messages in np.ndenumerate(Downstream.inform(core, inbox[pi, pj])):
                child_inbox[3 * pi + i, 3 * pj + j] = messages
        return child_inbox

    @staticmethod
    def push_down(core, inherited, aliases_down, graph=None):
        """Copy down every candidate this core received from its parent
        (2026-11-07, Ivo: "all candidates must be copied down, including
        those outside P, like Z"; replaces the earlier push_down, which
        copied the core's own triples to the child holding their id_in - a
        child that, for a triple spanning several children, did not even
        contain its id_out).

        inherited: (candidate, cell) messages from the parent's down step -
        cell is either the cell just outside this core where the
        candidate's chain enters, or one of this core's cells it passes
        through. For each, walk from cell along the children's triples and
        put (candidate, node) into the inbox (`aliases_down`, filled in
        place) of every child the chain enters or passes through - see
        _walk. Each child then derives its own triples for the candidate in
        the consume step: (candidate, its last cell, exit), or (candidate,
        DUMMY, DUMMY) where the chain dies in it.
        """
        if graph is None:
            graph = Downstream._graph(core)
        for origin, cell in inherited:
            Downstream._walk(core, graph, origin, cell, Pyramid.owning_child(core, origin), aliases_down)

    @staticmethod
    def _graph(core):
        """The children's triples as a walkable graph (shared by
        update_aliases_down and push_down): owners {(id_in, id_out): set of
        child indices whose .links hold that link}, edges {id_in: set of
        id_out}, exits {id_out: set of id_exit}."""
        owners, edges, exits = {}, {}, {}
        for idx in np.ndindex(core.elements.shape):
            for a, b, c in core.elements[idx].links:
                owners.setdefault((a, b), set()).add(idx)
                edges.setdefault(a, set()).add(b)
                if c != DUMMY:
                    exits.setdefault(b, set()).add(c)
        return owners, edges, exits

    @staticmethod
    def _walk(core, graph, origin, start, src_child, aliases_down):
        """Walk from `start` along the children's triples and record
        (origin, node) in the inbox of every child, other than src_child
        (the origin's own child, None if the origin lies outside core),
        that the chain
        - passes through: node is that child's own cell (its last cell on
          the chain);
        - enters: node is the id_in of a triple of that child (2026-11-07 -
          also catches a chain that dies in the first child it enters,
          where node is no child's last cell), or an exit link of node
          points into that child.
        DUMMY is never walked on.

        src_child knows its own candidate's chain only up to where the chain
        leaves it: a chain that leaves src_child and comes back into it
        through another child (or from outside the core) is told to
        src_child from there on (2026-11-21 - until then src_child was never
        told, and the re-entered part was lost: swept map seed 1, candidate
        (9,16) -> (8,14) in another level-1 tile -> (10,14) back in its
        own)."""
        owners, edges, exits = graph
        frontier = {(start, False)}     # (node, has the chain left src_child?)
        visited = set()
        while frontier:
            next_frontier = set()
            for node, left in frontier:
                if (node, left) in visited or node == DUMMY:
                    continue
                visited.add((node, left))
                told = set()
                owner = Pyramid.owning_child(core, node)
                left = left or owner != src_child
                if owner is not None:
                    told.add(owner)
                for target in exits.get(node, ()):
                    if Pyramid.in_realm(target, core.realm):
                        entered = Pyramid.owning_child(core, target)
                        if entered is not None:
                            told.add(entered)
                for nxt in edges.get(node, ()):
                    told |= owners[(node, nxt)]
                    if (nxt, left) not in visited:
                        next_frontier.add((nxt, left))
                for idx in told:
                    if idx != src_child or left:
                        aliases_down[idx].add((origin, node))
            frontier = next_frontier

    @staticmethod
    def consume_aliases_down(core, aliases_down):
        """The consume step for a core whose children are CoreItems (the
        base-level half is Base.consume_aliases_down): fold `aliases_down` -
        this core's inbox, the set its parent's update_aliases_down
        collected for it - into its .links. Does not modify the set it is
        given.

        For every (origin, b) in aliases_down, walks forward from b along
        the children's .links, and adds (origin, node, exit) for every exit
        link of a reached node out of this core's realm. The exits come from
        the children's triples (local, see Pyramid.child_exits): a chain
        from a sibling can enter at an ordinary cell and reach a child
        id_out that no triple of this core ends at.

        Ins that die (2026-11-07, same rule as the up step): an origin whose
        chain enters this core but reaches no exit through any of its
        messages gets (origin, DUMMY, DUMMY).

        No-op if core.elements is None - only synthetic unit tests of the
        informing logic build such CoreItems; there is nothing to walk.
        """
        if not aliases_down or core.elements is None:
            return
        edges = {}
        for child in core.elements.flat:
            for a, b, _c in child.links:
                edges.setdefault(a, set()).add(b)
        leaves = Pyramid.child_exits(core)
        found = {}       # origin -> triples with a real exit, over all its messages
        entered = set()  # origins whose chain enters this core at all
        for origin, b in aliases_down:
            hits = found.setdefault(origin, set())
            if edges.get(b) or b in leaves:
                entered.add(origin)
            frontier = {b}
            visited = set()
            while frontier:
                next_frontier = set()
                for node in frontier:
                    if node in visited or node == DUMMY:
                        continue
                    visited.add(node)
                    for exit_id in leaves.get(node, ()):
                        hits.add((origin, node, exit_id))
                    for nxt in edges.get(node, ()):
                        if nxt not in visited:
                            next_frontier.add(nxt)
                frontier = next_frontier
        Pyramid.fold_into(core, found, entered)


    # --- block-explicit pass (2026-11-29, see Pyramid.block_explicit_pass) -----

    @staticmethod
    def entries_down_level(mem, level):
        """Down step of the entries pass, from mem.pyramid[level] to its
        children. Per candidate c, a walk over keys (child, id_in): it starts
        at every child that an id of core.entries[c] links into, and at
        every handover of a child's candidate term (c, id_out, id_exit) into
        a sibling; from a key it goes on along that child's .transit terms
        whose id_in is the key's (an exit out of core ends it - the parent
        already handed that on). Every key reached is an entry of c into
        that child: child.entries[c] gets id_in."""
        for core in mem.pyramid[level].flat:
            kids = [(idx, core.elements[idx]) for idx in np.ndindex(core.elements.shape)]
            child_of = Upstream._child_finder(kids)
            entering, ins_of, starts = {}, {}, {}
            for idx, kid in kids:
                kid.entries = {}
                for a, o, e in kid.transit:
                    entering.setdefault((idx, a), []).append((o, e))
                for a in kid.ins:
                    ins_of.setdefault(a, []).append(idx)
                for c, o, e in kid.sources:
                    if o != DUMMY and Pyramid.in_realm(e, core.realm):
                        starts.setdefault(c, []).append((child_of(e), o))
            for c, ids in core.entries.items():
                starts.setdefault(c, []).extend((idx, a) for a in ids for idx in ins_of.get(a, ()))
            for c, keys in starts.items():
                seen, stack = set(), list(keys)
                while stack:
                    key = stack.pop()
                    if key in seen:
                        continue
                    seen.add(key)
                    idx, a = key
                    core.elements[idx].entries.setdefault(c, set()).add(a)
                    for o, e in entering.get(key, ()):
                        if Pyramid.in_realm(e, core.realm):
                            stack.append((child_of(e), o))

    @staticmethod
    def entry_pairs_down_level(mem, level):
        """Down step of the blocked pairs, from mem.pyramid[level] to its
        children: child.pairs_down = child.pairs + the parent's pairs_down
        whose both candidates enter the child (child.entries) or lie in its
        realm - only those can both reach a base tile below it."""
        for core in mem.pyramid[level].flat:
            for kid in core.elements.flat:
                def rel(c, kid=kid):
                    return c in kid.entries or Pyramid.in_realm(c, kid.realm)
                kid.pairs_down = kid.pairs | {p for p in core.pairs_down if rel(p[0]) and rel(p[1])}

    @staticmethod
    def ineligible_down_level(mem, level):
        """Down step of the ineligible pass, from mem.pyramid[level] to its
        children: a child's exit link leads to a site if it leaves the parent
        through one of the parent's .blocked_exits, or enters a sibling
        through a key that leads to a site (Upstream._leading_keys, now with
        the parent's .blocked_exits) -> the child's .blocked_exits."""
        for core in mem.pyramid[level].flat:
            kids = [(idx, core.elements[idx]) for idx in np.ndindex(core.elements.shape)]
            child_of = Upstream._child_finder(kids)
            good = Upstream._leading_keys(core, kids, child_of, core.blocked_exits)
            for _idx, kid in kids:
                kid.blocked_exits = {(o, e) for o, e in kid.exit_links
                                     if ((o, e) in core.blocked_exits if not Pyramid.in_realm(e, core.realm)
                                         else (child_of(e), o) in good)}

    @staticmethod
    def relay_refuted_level(mem, level):
        """Down step of the block-explicit pass (a kernel later; Ivo,
        2026-11-29: "Downstream you just relay the result back to individual
        cells"): every CoreItem of mem.pyramid[level] hands each child the
        refuted cells of its realm, as the child's .block_explicit. The top
        starts from its .explicit_refuted. Run for level = top .. 1; at
        level 1 the children are the base tiles."""
        cores = mem.pyramid[level]
        if level == len(mem.pyramid) - 1:
            for core in cores.flat:
                core.block_explicit = dict(core.explicit_refuted)
        for core in cores.flat:
            for child in core.elements.flat:
                child.block_explicit = {x: why for x, why in core.block_explicit.items()
                                        if Pyramid.in_realm(x, child.realm)}


# Module-level name kept for vacuum.py, which imports it.
in_realm = Pyramid.in_realm
