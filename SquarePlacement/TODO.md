# TODO

Open design/implementation items for the condition-based closure redesign
(conditions.py/bruteforce.py/cores.py). See also OPTIMIZATIONS.md for
performance-specific candidates - this file is for correctness/design work,
not efficiency.

## 0. `.forces`: interim supersupertile scope, not a precise margin-3

`conditions.forced_by_on_realm` (added 2026-10-31) computes `.forced_by`
for just one core's own cells, without needing the rest of the board -
"compute on the superlattice," confirmed safe because FORCED_BY_REACH (2
cells) bounds every real triple member, and needs no actual neighbour
data - just the true board shape (`init_vacuum` is pure offset
arithmetic). `.forces` was deliberately left out of that function (Ivo,
2026-10-31: "only switch `.forced_by` to per-core computation now").

The two fields aren't actually symmetric here: `.forces`'s *initial*
build (inside `conditions.initial_map`, via `init_vacuum`'s own cached
`_forces_offsets`) is just as purely geometric as `.forced_by` is - no
margin issue there either. The real margin-3 requirement only shows up
for `bruteforce.update_forces`'s own ongoing maintenance, which rebuilds
`.forces` by inverting every nearby cell's CURRENT (real,
placement-mutated) `.forced_by` - genuinely needs real neighbour data
within reach 3, not just the true board shape, every time `.forced_by`
changes (`compute_conditions`, `prune_same_core_candidates`,
`retag_forced_by` all call it).

Decided 2026-10-31 (interim, not a precise solution): when `.forces`
needs refreshing for a core, run `bruteforce.update_forces` scoped to
that core's own level-2 CoreItem realm (a "supersupertile" - 3x3 of 3x3
of base tiles) rather than the whole board, or a precise margin-3 window.
Comfortably correct for any cell away from the supersupertile's own outer
edge; wasteful (recomputes far more than the minimal margin needs) by
design - tracked as OPTIMIZATIONS.md item 6, to revisit with a real
`forces_on_realm`-style margin-3 window once the precision is worth
building.

## 1. RESOLVED (2026-10-31): doubly-external `.forced_by` pairs during composition

Found 2026-10-31: `_compose_up`'s own union can carry a `.forced_by` pair
into a composed parent even when BOTH of its ids are external to every one
of the parent's own children (confirmed concretely - `((6,9),(9,6))`
already existed verbatim in child (2,2)'s own `.forced_by`, a genuine
"chain passes all the way through tile (2,2)" fact, carried up unchanged
even though neither endpoint is inside the bigger parent either).

Resolved: such a pair is never actually ownerless, and this is structural,
not merely unobserved. `_compose_up`'s own BFS (see its docstring) only
records a result the moment a hop already lands outside the realm being
composed - so a doubly-external pair's raw `(id_in, id_out)` edge must
already have existed, unchanged, as a literal member of exactly one
child's own `.forced_by` before this core's union ever ran. And it stays
true recursively: anything `push_down` itself ever pushes into a child's
own `.forced_by` always has an `id_in` that is a confirmed
`PlacementStatus.candidate` (the only way an interior `id_in` gets into
`.forced_by` at all - see `update_forced_by`'s own docstring), i.e. one
fixed physical cell, which is interior to exactly one grandchild too - so
`owning_child` always succeeds again one level further down. There is no
path, upstream or downstream, that ever produces a `.forced_by` pair
genuinely homeless in every child.

Given that, `push_down` needs no special-case code for this at all - it's
back to simply skipping an entry when `owning_child(id_in)` finds no
match (same as its very first version), now correctly understood as "it's
already exactly where it belongs" rather than "nothing to do because
nothing can be done." An `already_homed`/assert check was added briefly
to verify this before the structural argument was nailed down, then
removed again once confirmed unreachable (2026-10-31). Test:
`test_push_down_leaves_a_doubly_external_forced_by_pair_where_it_already_is`
(test_context_tiles.py).

## 2. Downstream stubs - step 1 and 2 implemented, step 2's "how to proceed" still open

**Tests for `create_compound_ids`, `generate_compound_candidates`,
`prune_compound_candidates`, and `prune_blocked_compound_candidates` now
live in `test_compounds.py`, not `test_context_tiles.py`** (moved
2026-11-01, Ivo: "make your tests explicit and put them into a file
test_compounds.py") - also rewritten to assert the full expected literal
data directly rather than deriving/checking it piecemeal; the two
`generate_compound_candidates` tests referenced by name below (`..
matches_ivos_own_worked_example` / `..fills_is_subset_of_for_small_terms`)
were merged into one explicit test there. `collapse_synced_ids`'s own
tests stayed in `test_context_tiles.py` - only the compound-id functions
moved.

Ivo's own base-level ordering (2026-11-01):

1. **`bruteforce.collapse_synced_ids(m, id0, synced_ids)` - implemented.**
   Replaces every occurrence of every id in `synced_ids` with `id0` across
   every SquareItem's own `.forced_by`, map-wide, re-tagging each
   replacement's embedded `placement_status` to `id0`'s current one; a
   condition naming two or more of `synced_ids` collapses for free via
   frozenset dedup ("creating more links"). Calls `update_forces(m)` at
   the end to keep `.forces` consistent. Deliberately does NOT recompute
   the `CoreItem` pyramid ("don't recompute the tile yet") - that stays
   the caller's job, same discipline as `block_explicit_path`. The dedup carries
   all the way down: if every member of a condition maps to `id0` (a pair
   `{id1, id2}` both syncing), it collapses to a plain size-1 condition
   `{id0}` - "(id0, id0) becomes id0" - with no special case needed, same
   frozenset mechanism as the partial-collapse case. Tests:
   `test_collapse_synced_ids_simplifies_a_triple_and_updates_forces`,
   `test_collapse_synced_ids_collapses_a_pair_entirely_into_a_single_link`.

2. **`bruteforce.create_compound_ids(ids)` - implemented, renamed from
   `create_virtual_sync_id` ("virtual id" -> "compound id").** Builds and
   returns `compound_ids`: a set of `(compound_id, members, is_subset_of)`
   triples (expanded from `(compound_id, members)` pairs, Ivo, 2026-11-01),
   one per non-trivial subset (size >= 2, including n > 3 - "I still
   maintain n-aries with n>3 matter") of `ids`. A compound id's own value
   is arbitrary (just unique, tagged `("compound", n)` so it can never
   collide with a real `(row, col)` id) rather than the earlier plan's
   deterministic `frozenset(members)` encoding - the mapping lives in the
   returned set instead. `is_subset_of` names every OTHER compound id
   whose own `members` is a superset of this entry's own - computed only
   when `len(members) <= 3` ("Do this only for A with number of id1,id2
   ... <=3. Empty otherwise" - Ivo's own words, matching the standing
   "a real board condition is capped at 3 members" fact), always the
   empty `frozenset` above that, even when a real superset exists. Tests:
   `test_create_compound_ids_enumerates_every_subset_size_two_and_up`,
   `test_create_compound_ids_is_subset_of_links_small_terms_to_their_supersets`.
   **Deliberately stops here** - not wired into any `SquareItem` field,
   condition, or `CoreItem` yet; Ivo said twice "I will tell later how to
   proceed," so the next step (which n-ary terms get rewritten to
   reference a compound id, and how a compound id's own "chosen" status
   gets determined) is still open and intentionally unbuilt.

   **Refined 2026-11-01 - a subtle but real correction to the generation
   step (Ivo, same day: "a subtle change in our generation of compound
   ids").** `create_compound_ids`'s flat-subset-of-`ids` enumeration is too
   permissive: in the real board, the ids reaching one tile's border don't
   float free - each comes from some specific placement tile, and a
   placement tile that offers more than one way to reach the border
   (Ivo's own b1/b2 on tile "b") offers MUTUALLY EXCLUSIVE alternatives,
   since they're different placements on the very same spot - a flat
   subset enumeration doesn't know this and would wrongly allow e.g.
   `{b1, b2}` together. The correct combinatorics (Ivo's own worked
   example, verbatim): "Do combinatorics of tiles: all subsets of
   `{a,b,c}` with more than one member... then there are two choices on
   tile b and two on tile c" - i.e. enumerate subsets of PLACEMENT TILES
   (size >= 2), then cross-product one choice per tile in that subset.
   With `a=(id1,)`, `b=(id2,id3)`, `c=(id4,id5)`, this is exactly the 12
   sets Ivo listed by hand (`{a,b1}, {a,b2}, {b1,c1}, ... {a,b2,c2}`).

   On top of that, a further complication: one id can FORCE another id
   that belongs to a different placement tile (Ivo's own "id2=b1 forces
   id4=c1") - meaning a candidate naming `b1` is only real if it also
   names `c1`, whether tile c was left out of the candidate entirely
   (`{a,b1}`) or included with the wrong alternative (`{b1,c2}`); such
   candidates have to be pruned.

   **Implemented, "no use yet" per Ivo's own instruction** (exact words:
   "Create functions to generate the sets, and to prune them. No use
   yet."):
   - `bruteforce.generate_compound_candidates(tile_choices)` - takes
     `{tile: (choice_1, choice_2, ...)}`, returns the set of frozensets
     from the tile-subset x per-tile-choice cross product described
     above. Verified against Ivo's own 12-set worked example. Test:
     `test_generate_compound_candidates_matches_ivos_own_worked_example`.
   - `bruteforce.prune_compound_candidates(candidates, forces)` - takes
     that set plus an iterable of `(id_a, id_b)` forcing pairs (same
     direction as `SquareItem.forces`), returns only the candidates where
     every `id_a` present also has its forced `id_b` present. Verified
     against Ivo's own worked example: with `forces = {(id2, id4)}`,
     discards exactly `{a,b1}`, `{b1,c2}`, `{a,b1,c2}`, keeps the other 9
     - Ivo's own words, matched exactly. Test:
     `test_prune_compound_candidates_discards_candidates_contradicting_a_forcing_relation`.

   Neither function assigns compound id values or an `is_subset_of` yet
   (unlike `create_compound_ids`) and neither is wired into anything -
   this refines the GENERATION step only; "how to proceed" from here is
   still Ivo's to decide.

   **Third pruning pass added (2026-11-01, same day, Ivo: "check the
   compound list also against the .blocked list. remove blocking items
   from the compound list").** `prune_compound_candidates` only checks
   forcing; `.blocked` (`cores.CoreItem.update_blocked`) is a separate,
   unordered set of `(id1, id2)` pairs meaning id1 and id2 can never both
   be chosen, regardless of which placement tile either came from - a
   compound candidate naming both halves of a blocked pair is just as
   impossible as one contradicting a forcing relation, so it needs the
   same kind of discard.
   - `bruteforce.prune_blocked_compound_candidates(candidates, blocked)` -
     drops any candidate containing both ids of any `(id1, id2)` in
     `blocked`. Verified by extending Ivo's own worked example: starting
     from the 9 candidates `prune_compound_candidates` already kept
     (`forces={(id2,id4)}`), adding `blocked={(id3,id4)}` (b2/c1 mutually
     exclusive) discards `{b2,c1}` and `{a,b2,c1}`, leaving 7. Test:
     `test_prune_blocked_compound_candidates_discards_candidates_naming_both_halves_of_a_blocked_pair`.
   Still "no use yet" - not wired into anything.

   **`is_subset_of` filled in for `generate_compound_candidates` too
   (2026-11-01, same day, Ivo: "also fill the "is subset of" - field of
   the compounds, if not already done").** It wasn't done yet -
   `generate_compound_candidates` now returns a set of `(members,
   is_subset_of)` pairs instead of bare frozensets, same rule as
   `create_compound_ids`'s own `is_subset_of`: every OTHER candidate's own
   `members` that is a proper superset of this entry's, computed only
   when `len(members) <= 3` (every entry qualifies in the running example,
   since the tile-grouped generation never exceeds 3 picked tiles there).
   No separate arbitrary compound id was introduced for these entries -
   `members` (a frozenset) already serves as its own unique handle, unlike
   `create_compound_ids`, which needs a real id because its own entries
   get referenced BY id elsewhere. `prune_compound_candidates` and
   `prune_blocked_compound_candidates` both updated to operate on
   `(members, is_subset_of)` pairs - only `members` is inspected by either,
   and a surviving entry's `is_subset_of` passes through unchanged
   (describes the entry's relationship to the full, pre-pruning candidate
   universe, same as `create_compound_ids`'s own `is_subset_of` is never
   pruning-aware either). Tests:
   `test_generate_compound_candidates_fills_is_subset_of_for_small_terms`,
   plus the three existing tests updated to unpack the new tuple shape.

   **Size->=2 floor dropped (2026-11-01, same day, Ivo: "drop the
   condition 'number of ids in a compound >1'. In other words, turn id1,
   id2 ... the single items into compounds and put them on the list").**
   `generate_compound_candidates`'s tile-subset loop now starts at size 1,
   not 2 - every individual choice from every tile (id1 through id5 in
   the running example) now gets its OWN singleton candidate too, on top
   of the 12 multi-tile ones (17 total). A singleton still gets a real
   `is_subset_of` (every bigger candidate containing it, same `<=3` cap as
   before) - only the floor on candidate SIZE was dropped, not the
   `is_subset_of` rule. Both pruning functions needed no code change, and
   behave correctly on singletons for the right reason: a singleton like
   `{id2}` is now correctly discarded by `prune_compound_candidates` when
   `forces` names `id2`, since "id2 alone" is impossible once id2 forces
   id4 (id4 always comes with it) - 4 discarded instead of 3 in the
   running example. A singleton can never be discarded by
   `prune_blocked_compound_candidates` on an ordinary 2-id blocked pair
   (it only names one id, never both halves), UNLESS the blocked pair is
   itself self-blocking (`(id0, id0)`, a real case `update_blocked`'s own
   docstring documents) - then the singleton correctly gets removed too,
   since id0 could never validly be chosen at all. `create_compound_ids`'s
   own size->=2 floor (flat id list, a different function/case) is
   untouched. Tests updated to include the 5 singletons and their
   is_subset_of/pruning behavior; full suite 39/39.

   **First actual wiring: `bruteforce.compoundize_forced_by`/
   `propagate_compound_links` (2026-11-01, same day) - Ivo's own "how to
   proceed" instruction, the thing twice deferred above.** Operates on a
   realm of real SquareItems (same `((row_start,row_end),(col_start,
   col_end))` convention as `forced_by_on_realm`/`compute_eligibility`),
   not on a pre-enumerated candidate pool - compounds are minted lazily,
   on demand, via a new shared helper:
   - `bruteforce.get_or_create_compound(compounds, members)` - `compounds`
     is a registry dict `{members_frozenset: compound_id}`, built up
     incrementally (unlike `create_compound_ids`/
     `generate_compound_candidates`, which both enumerate a whole pool up
     front). Same arbitrary-but-unique `("compound", n)` tagging.
   - `bruteforce.compoundize_forced_by(m, realm, compounds=None)` - step 1
     ("now replace all ids, tuple terms and triple terms in .forced_by
     and .forces in the 3x3 of SquareItems by compounds if possible" -
     Ivo). For every term in every realm cell's own `.forced_by`: if a
     compound ALREADY exists (in the registry) for the term's EXACT full
     id-set, the whole term collapses to that one compound ("if possible"
     succeeds). Otherwise, each individual id in the term is wrapped in
     ITS OWN singleton compound instead (minted on first use, reused on
     every later occurrence of that id), preserving the term's own arity
     - a triple of ids becomes a triple of singleton compounds, not
     collapsed, since nothing bigger exists for it yet. Every
     compound-tagged entry gets `PlacementStatus.unknown` uniformly - a
     compound's own "chosen" status (are ALL its members chosen?) is a
     standing open design question (see the "virtual id can itself
     become a member of some FURTHER condition" note at the end of #4
     below), so borrowing a real id's own status here would misrepresent
     that. `.forces` is cleared, not rebuilt the normal way
     (`bruteforce.update_forces` would crash - `m[a].forces = ..` isn't
     valid once `a` is a compound id, not an array index) - where this
     information goes now is the separate registry the next function
     builds.
   - `bruteforce.propagate_compound_links(m, realm, compounds)` - step 2,
     must run after step 1 on the same `m`/`realm`/`compounds`. Builds and
     returns `compound_forces`, a dict `{compound_id: set of real ids}` -
     "a forced_by list for compounds to terminals" (Ivo), the compound-
     side analog of `SquareItem.forces`, kept separately since a compound
     has no array slot of its own. Pass 1: same "participates in"
     semantics as the real `.forces` field - every compound named in any
     term of any realm cell b's own (already-compoundized) `.forced_by`
     gets b added to its own `compound_forces` entry. Pass 2 (Ivo's own
     worked illustration: "for a term (A,B,C) in the forced_by of some
     id6, with A, B, C compounds, find the compound Q that is the union
     of A,B and C. The such-created new link is only for Q"): for every
     remaining multi-compound term, unions every one of its own
     compounds' own members, gets-or-creates Q for that union, credits
     b to Q's own `compound_forces` entry directly, records a NEW size-1
     `{(Q, unknown)}` term back into b's own `.forced_by` (alongside the
     original multi-compound term, not replacing it), THEN inherits: "a
     link for A is also a link for any compound id P that A is subset
     of... all links for A,B,C that lead to the Q link above are also
     links for Q" - scans every OTHER compound in the registry ("and
     others", not just A/B/C) whose own members are a subset of Q's, and
     absorbs ITS `compound_forces` entry into Q's too (no `<=3`-members
     cap here, unlike `is_subset_of` elsewhere - that cap was about
     whether a small compound bothers pointing up to its own supersets;
     this is the reverse query, from Q looking down, with no such
     restriction). Verified against Ivo's own worked example directly (A
     forces id7; B forces id8; C forces id8; Q = union(A,B,C) ends up
     forcing exactly {id6, id7, id8}, not just the directly-created
     {id6}). Tests:
     `test_compoundize_forced_by_replaces_every_term_with_singleton_compounds`,
     `test_propagate_compound_links_creates_union_compound_and_inherits_forces`
     (test_compounds.py). Full suite 45/45 (verify against the latest run
     before trusting this count - confirm via `python -m pytest -q`).

   Still not wired into `compute_conditions`/the `CoreItem` pyramid/any
   actual caller outside these two tests - this is the mechanism now
   built and proven correct on a hand-built example, not yet hooked into
   the real per-round closure loop.

## 3. Recompute ordering and convergence across the CoreItem pyramid

We now have several `update_*`/`push_down` methods that read and write each
other's output, and it's not yet formalized what order they need to run in,
or whether one pass ever suffices. Traced directly from the code
(2026-10-31):

- **Within one level, going up**: `update_placement_reach()` must run
  before `update_forced_by()` (the recursive branch reads
  `self.placement_reach` directly - see its own docstring). `update_blocked()`
  needs the children's own `.forced_by`/`.placement_reach`/`.blocked` all
  already complete, which means the children themselves must have already
  finished their own `update_placement_reach` -> `update_forced_by` ->
  `update_blocked` sequence before a parent can even start its own.
- **The "down" passes mutate what the "up" pass already read**:
  `update_aliases_down`'s own consumption step (`_consume_aliases_down`)
  and `push_down` both write directly into a child's own `.forced_by`/
  `.blocked` - fields the parent's own `update_forced_by`/`update_blocked`
  already read to produce ITS OWN result. So a parent's own already-computed
  `.forced_by`/`.blocked` can go stale the moment a down-pass changes what
  it was built from - potentially revealing new composed facts that weren't
  visible the first time up.
- **Open**: does one full up-pass (base to top) followed by one full
  down-pass (top to base) actually reach a fixed point, or can a down-pass
  always reveal something a repeated up-pass would still need to pick up
  (requiring iteration: up, down, up, down, ... until nothing changes)?
  Not yet proven either way. The whole process is still a monotone closure
  (every mutation only ever ADDS entries to `.forced_by`/`.blocked`, never
  removes them - same argument already confirmed 2026-10-03 for the
  broader design), so it's bounded and must eventually terminate - but
  "terminates" isn't the same as "terminates in one pass," and that's the
  open part.

## 3a. "Last cell inside" convention (implemented 2026-11-07) - open downstream points

**Restructured 2026-11-08 towards CPU/GPU** (Ivo: "move the map, the
map_after and the .pyramid list out of the classes ... to a new class
DeviceMemory ... Base, Upstream and Downstream function will later become
kernel calls ... each step uses only data from one level"):
`DeviceMemory` holds all data between steps - `.map`, `.pyramid` (index =
level), `.inbox` (down-pass messages, laid out like `.pyramid`; was a local
variable between levels), `.map_after` (was `Base.map_onepass`), and the
constants `tile_size`, `origin`. `CoreItem` is data only. `Base`,
`Upstream`, `Downstream` hold no data; each has one level step plus the
per-CoreItem functions it applies:
`Base.build_level0(mem)` (.map -> .pyramid[0]),
`Upstream.build_level(mem, k)` (.pyramid[k-1] -> .pyramid[k]),
`Downstream.down_level(mem, k)` (.pyramid[k] + .inbox[k] -> .pyramid[k-1]
links + .inbox[k-1]; at k == 1 also .map_after). `Pyramid` is the CPU main
(`upward`, `downward`, `onepass(mem)`) plus the shared static helpers
(`in_realm`, `is_candidate`, `set_placement_tiles`, `owning_child`,
`child_exits`, `candidate_links`, `fold_into`, `empty_inbox`).
**Same day, preprocessing moved to Base** (Ivo: "The main (CPU) sets only
map.state ... Then Base calls some init function setting .condition etc"):
`Base.init_map(mem)` derives `.forced_by`, `.forces`, `.placement_status`
from `.state` + the placement layout (initial_map, retag, one
compute_conditions with the final states, prune_same_core_candidates) -
identical, cell by cell, to the old CPU-side preprocessing
(`test_init_map_from_state_matches_cpu_preprocessing`).
`Pyramid.onepass(mem)` = `init_map` + `upward` + `downward`. Former method names below (CoreItem.*, Pyramid instances,
`build`, `run`, `map_onepass`) refer to these.

**Renamed 2026-11-07:** `CoreItem.forced_by` is now `CoreItem.links`
(`update_forced_by` -> `update_links`), holding `(id_in, id_out, id_exit)`
triples - the exit link is the third item, so the separate `.exits` field
is gone; a dying in is `(id_in, DUMMY, DUMMY)`. The old `CoreItem.links`
(direct links from size-1 conditions) and `CoreItem.forces` were removed;
`candidate_pairs()` is now `candidate_links()`. Also removed the same day:
`.dependencies`, `.blocked`, `.conflicts` (see "Blocking - postponed"
below). Older items in this file still use the old names. `SquareItem.forced_by` (per-cell conditions) is
unchanged.

`CoreItem.forced_by`/`.placement_reach` id_out is now the LAST cell INSIDE
the tile that has a link pointing out (was: the first cell outside), and
every CoreItem keeps `.exits` = (last_inside, first_outside) links. A
parent joins child pairs directly (one child's id_out is the next child's
id_in), takes start points by the realm rule (id_in outside the parent, or
inside its own reporting child = a candidate), and records a pair when the
reached cell has an exit link out of the parent. Before this, every chain
was cut at the first border between two children. Tests:
`test_upstream_forced_by.py`; pictures: `upstream-forced-by.html` (this
convention) and `upstream-forced-by-current.html` (what the OLD code
produced on the same scenario). `update_aliases_down` now also informs the
sibling an exit link points into; `_consume_aliases_down` records the last
cell inside.

**Ins that die inside a tile (2026-11-07, Ivo: "a clear bug in the
upstream")**: a start whose chain forces a cell inside the tile but reaches
no exit is now kept as `(id_in, cores.DUMMY)` - at base level, in
`_compose_up` at every level above, and in `_consume_aliases_down`. Before,
it was dropped, and could never be connected further up (identified with a
candidate shared with another path, it can form new links through n-ary
conditions back at base level). On the swept maps 30-73% of parent pairs
are such dummies. A start with at least one exit gets no DUMMY, even if
another of its branches dies (C's (4,4) in the scenario) - decided by Ivo,
2026-11-07: "partly dying starts get no dummy".

Still open:
- **How to process DUMMY** (Ivo: "we then have to work out how to process
  dummy"). Nothing reads it yet beyond carrying it up.
- ~~`push_down` home child~~ - resolved 2026-11-07 (Ivo: "all candidates
  must be copied down, including those outside P, like Z"): `push_down` no
  longer copies the core's own triples to a child. It walks every
  `(candidate, cell)` the core received from its parent along the
  children's triples and tells every child the chain enters or passes
  through; each child derives its own triples for the candidate in the
  consume step. Test:
  `test_push_down_copies_an_outside_candidate_into_every_child_its_chain_touches`;
  picture: `downstream-z.html` (project root).
- **Blocking - postponed ("entirely for another day", Ivo, 2026-11-07;
  `.blocked` back 2026-11-14, see item 5)**:
  `CoreItem.dependencies`, `.blocked`, `.conflicts` and their update_*
  methods were removed for simplicity, with the 6 tests that only checked
  `update_blocked` (`bruteforce.block_explicit_path` itself is kept, now without a
  test). Points to remember for that day: a chain that enters a sibling
  and dies there forces cells no CoreItem list names (only its
  `(id_in, DUMMY, DUMMY)` survives); and between CoreItem children there
  is no way to tell whether they block each other.
- ~~Consumed facts lose candidate status going up~~ - resolved 2026-11-07:
  `.placement_reach` was removed. A candidate is whatever
  `cores.Pyramid.is_candidate` says (global placement-tile layout, every cell of a
  placement tile); `CoreItem.candidate_pairs()` is the candidate-started
  part of `.forced_by`, computed on demand, so pairs added on the way down
  count too.
- **Re-running the up pass from base erases the down pass** (base
  `update_forced_by` is a full recompute) - a second up pass must start one
  level above the children (see #3).

## 4. Possible explosion in `create_compound_ids` - reopened, the "capped
   at 3" assumption below no longer holds

Raised 2026-10-31: if many different placement tiles all contribute ids
that are mutually "syncable" (point 3 of the downstream plan - see #2
above), does enumerating every non-trivial subset (2^n - n - 1 for n ids)
blow up combinatorially, the way `compute_eligibility`'s own
flatten-and-substitute approach did (2026-10-14/15)?

Original preliminary analysis (2026-10-31, before implementation): likely
bounded, NOT exponential in the total number of placement tiles on the
board - reasoning rested on every vacuum condition being capped at 3
members (pre-reduction), giving exactly 4 subsets for 3 ids.

**Reopened 2026-11-01**: `create_compound_ids` (implemented, see #2 above)
is explicitly built to handle n > 3 too - Ivo, same day: "i still maintain
n-aries with n>3 matter" - confirmed working for n=4 (11 subsets) in
`test_create_compound_ids_enumerates_every_subset_size_two_and_up`.

**Why n > 3 genuinely matters, Ivo's own worked example (2026-11-01)**: on
one tile, 4 border ids id1/id2/id3/id4 (each from a different placement
tile, independently choosable - exactly create_compound_ids's own target
scenario). A border cell id5 has forced_by condition {id1, id2} (size 2).
A separate border cell id6 has forced_by condition {id3, id4} (size 2). An
interior cell id7 has forced_by condition {id5, id6} (size 2). Every
single condition here stays at size 2, never exceeding the real "<=3
members" cap - but id7 only ever actually becomes forced once id5 AND id6
are both chosen, and id5/id6 themselves each only become chosen once
BOTH of their own 2 members are chosen - so id7's real, transitive
dependency set is {id1, id2, id3, id4}, a genuine 4-ary fact ("a link is
created only if id1,id2,id3,id4 are chosen simultaneously" - Ivo's own
words), built entirely out of a CHAIN of size-2 conditions. The <=3 cap
bounds any single condition's own member count; it says nothing about
how large the compound group of ultimately-relevant border ids can grow
once several such conditions chain together - which is exactly why
create_compound_ids cannot be capped at n<=3 itself, even though the
individual board conditions it will eventually need to interact with
always are.

So the
"always <= 3 members" premise the original analysis leaned on no longer
holds as stated, so 2^n - n - 1 growth for a genuinely large n is back on
the table as an open risk, not a closed one - not yet a real problem
(n=4 is still trivially 11 subsets), but revisit the actual expected size
of n once step 2's "how to proceed" is decided and this gets a real
caller, rather than continuing to assume it stays small.

One thing that DOES need an explicit decision once this is implemented:
whether a virtual id can itself become a member of some FURTHER condition,
recursively (if so, that reintroduces something close to
compute_eligibility's own disaster - flattening-with-substitution across
multiple levels). Recommend deciding up front that virtual ids do NOT
recurse into further virtual-id creation, rather than discovering this the
hard way.

**One decision per placement tile (2026-11-13, Ivo: reading "b) is
correct"):** "one chosen cell per placement tile" holds for the placement
DECISION only - seats a decision fills may lie in its own tile. So a
compound (several decisions together) never has two members from the same
placement tile; this is where the old one-per-tile rule now lives, and it
bounds the subsets to enumerate. A same-tile condition is satisfied only
by one member decided and the other forced by it - the single-candidate
alias collapse (item 5), not a compound.

## 5. N-ary link generation during the passes - option 2 (decided 2026-11-08)

**Situation (Ivo, 2026-11-08):** base tiles now receive simultaneous
entries - several candidates whose chains enter the same tile (the down
pass delivers them: `(candidate, last cell, exit)` and
`(candidate, DUMMY, DUMMY)` triples in a base tile's `.links`). Entered
cells chosen together can complete an n-ary condition (a pair or triple
in some cell's `SquareItem.forced_by`) and so create a NEW single link,
from the compound of those candidates. The functions for this exist but
are untested in combination and not integrated:
`bruteforce.collapse_synced_ids`, `create_compound_ids`,
`generate_compound_candidates`, `prune_compound_candidates`,
`prune_blocked_compound_candidates`, `compoundize_forced_by`,
`propagate_compound_links` (see item 2). "Testing is a challenge, many
situations arise here and we have no overview or theoretical grasp."

**Three ways (Ivo):**
1. generate n-ary links once, on `.map_after` - OPTIMIZATIONS.md #7;
2. after EACH up step and EACH down step, take the new candidate links
   of that level down to base level, generate the n-ary links there, and
   climb back up to that level - (log n)^2 instead of log n, but easier
   to understand - **chosen, "for now we do 2"**;
3. move some n-ary information up, so links can be generated from one
   level's own data - OPTIMIZATIONS.md #8.

**Implemented 2026-11-10 (skeleton, n-ary step still a stub)** - Ivo:
"each time links of a supertile are generated, we go down the pyramid to
base level, generate links by n-ary (not yet fully implemented, don't
bother), go up to that level. Downstream, we do the same."
`Pyramid.round_trip(mem, level, inbox)`, repeated by `round_trips` until it
changes nothing; called by the CPU main after every `Upstream.build_level`
(from that level, empty inbox) and every `Downstream.down_level` (from the
level just updated, its `mem.inbox`). Down: `Downstream.inform_level`, the
down pass's message walk without the consume step (read-only). Base:
`Base.nary_level` / `Base.nary_links(mem, tile, entries)` - THE STUB, returns
False; its docstring says what it should do. Up: `Base.relink_level`,
`Upstream.relink_level` - recompute changed tiles and their ancestors up to
the level and ADD to `.links` (union; replacing would erase down-pass
facts). Granularity is a whole level per round trip (a step builds a whole
level at once). Tests (test_upstream_forced_by.py): entries delivered on
the way up, Z delivered from an inherited inbox, and the climb back with a
stand-in n-ary step that adds one single link.

**`Base.nary_links`, first version (2026-11-10)** - Ivo: "candidate (6,7)
forces (6,6). one level up (6,6) gets alias (6,7). This affects all
.conditions, including tile (2,2). in cell (8,7) a term collapses, creating
a link." Per base tile and candidate c among its simultaneous entries (plus
the tile's own free candidates): aliases = c, its entry cells, and the
tile's cells c's chain reaches from there; every free cell y within reach
whose PAIR or TRIPLE condition consists of aliases only gets the single
link c -> y (conditions kept, size-1 ones never collapsed - that would only
add shortcuts). Returns the changed cells - y AND c (c's .forces gains y, a
possible new exit of c's tile) - so `nary_level` marks every affected tile,
also in other tiles than the one whose entries produced the link. Adding
links keeps the dummy rule across unions (`Pyramid.add_links` drops
(x, DUMMY, DUMMY) once x has a real triple). **Partial collapses added
2026-11-12** (Ivo: "partial collapses should be present in .condition
data"): a pair/triple with two or more aliases of c, but not all, adds the
reduced condition {c} + the non-alias members (one alias only would just
rename a member - left out); originals stay. Frozen area: 26 reduced pairs,
e.g. {(6,7), (9,5)} on (8,5). Swept maps (seeds 0/1/2): links 55/22/202,
reduced pairs 50/48/384 - seed 2's links jump from 32 because reduced pairs
collapse fully in later round trips once more cells became aliases. Not
yet: compounds of several candidates.

**Already blocked corners in `Base.init_map` (2026-11-12, Ivo: "we still
need to repeat to convergence. there must be a seat at (9,5)"):** the
vacuum conditions assume no corner is blocked, and `compute_conditions`
only reduces by the members' own states - so a corner blocked without a
chosen cell behind it (the frozen area's border, set blocked directly)
still demanded a blocker, and (9,5) had no single link. New step 1a,
`Base.blocked_corner_conditions(m, x)`: per 2x2 block of x, a blocker only
for the corners still open (vacuum rules otherwise). (9,5) now gets single
links from (8,3), (8,5), (8,7); with the round trips repeated to
convergence, (6,7) forces (8,7), (9,5), (9,7) - the old pipeline's
(8,7).forces1. On the swept maps nothing changes (every blocked cell there
comes from a chosen one; the init_map equivalence test still holds).

**Contradictory candidates suspended (2026-11-12, Ivo: "If a cell A forces
two cells that block each other, deprive A of its candidate status. This is
a harmless postponement. Once one of the blocked cells is chosen, A becomes
eligible again.")** - `Base.suspend_contradictory(mem)`, run by `onepass`
right after `init_map`: a free cell A of a placement tile whose single-link
chain (map-wide, A included) contains two diagonal neighbours goes into
`mem.suspended` (mirrored to `cores.SUSPENDED`); `Pyramid.is_candidate` is
False for it this pass (no chain starts, no start point at any level, not
used by n-ary). `Pyramid.in_placement_tile` is the layout alone -
`.placement_status` and the same-tile pruning keep using it. Not sticky:
init_map clears it, the check reruns from `.state` every pass. Swept maps:
seed 0 (3,5), seed 1 (5,3), seed 2 (16,15) and (16,17); n-ary links
55/22/202 -> 34/18/5. Seed 2: choosing (15,17) lifts (16,17)'s suspension
(test_nary_isolation.py). Limitation: checked once per pass, before n-ary -
a candidate made contradictory only by n-ary links is not caught yet
(resolved 2026-11-13, see "Suspension after the n-ary step" below).
Same day, "do it": a suspended cell is also no external entry point in
`Base.compute_links` - it leaves no trace in the pass (seed 2: the triples
starting at (16,17) in tiles (4,6) and (5,6) are gone). Cuts no
non-contradictory chain: a chain through a suspended cell contains its
conflicting pair, so its start is suspended too. Frozen area: the new
link (6,7) -> (8,7) appears (test_nary_isolation.py). Swept maps: 55 / 22 /
32 new links for seeds 0 / 1 / 2; seed 0's are dominated by (3,5), the known
self-blocking candidate - its chain forces cells it would block itself, so
its aliases collapse many conditions (blocking: "for another day").

**Full collapses inform only tile T (2026-11-13)** - Ivo: "only T should get
informed because this is the only thing we wanted to know originally -
which candidates from other tiles can reach T and cause term collapses there
together." Before, a full collapse wrote the single link c -> y into the
map, so c's own tile S recorded an exit straight into T, and every
candidate with the same aliases got the same long links. Now
`Base.nary_links` writes NO map link: the tile T holding y gets c's chain
from y, `Base.reach(c, {y}, ...)` within T - (c, last cell of T, exit) per
exit link, or (c, DUMMY, DUMMY) via `Pyramid.add_links` - and y (plus what
it forces through single links) becomes an alias of c; the collapse repeats
until nothing new collapses. `mem.collapsed[(c, y)]` records the members
(the display draws the fact through them, and `links_html.candidate_schema`
takes its targets from there). Partial collapses unchanged (reduced
conditions in `m[y].forced_by`). Checked against a simulation oracle
(place c, fill seats to a fixed point): on the frozen area, for placement
tiles (1,2) and (1,0) alike, every free candidate's claimed forced set
equals the simulation's exactly, e.g. (6,7) 21 cells, (4,1) 20. Tests:
`test_build_upstream_every_level_matches_direct_computation` now runs with
n-ary off (it checks lossless composition; tiles now carry facts the map
lacks); the frozen-area test looks for (6,7) -> (8,7) in `mem.collapsed`
and tile (2,2), not in the map. New test
`test_frozen_area_claims_match_simulation` (the oracle, every free
candidate of placement tiles (1,2) and (1,0)).

**Same-tile pruning removed (2026-11-13)** - Ivo, asked whether "one chosen
cell per placement tile" means (a) every chosen cell or (b) only the
placement decision: "b) is correct". On the frozen area, choosing (4,1)
forces (4,2), (6,1), (6,2) - its own tile's cells. So a condition naming
two candidates of one placement tile can hold (one decided, the other
forced by it), and `Base.init_map` no longer drops such conditions
(`bruteforce.prune_same_core_candidates` is no longer called; nor by
test_context_tiles.build_swept_map). The n-ary alias collapse handles them.
Swept maps, pruned -> kept: collapses 221/35/15 -> 224/37/16 (seeds 0/1/2),
the 6 new ones all confirmed by simulation, e.g. seed 0 (4,15) -> (4,17)
via {(4,15), (5,15)} - facts the pruning lost. Frozen area unchanged
(oracle still exact); the pair {(6,7), (6,8)} on (8,7) now stays.

**Superlattice placement tiles (2026-11-13)** - Ivo: "So far, we have used
the supersuper lattice for placement tiles. Now create a new subfolder and
create new htmls using the superlattice. Then we have several candidates
placed simultaneously". test_nary_superlattice.py, pages in
html_out/superlattice/: swept maps with tiles (1+2I, 1+2J) (9 tiles), frozen
area with (0,0), (0,2), (2,0), (2,2). The swept maps carry open seats the
sweep never filled (seeds 0/1/2: 4/9/6) - filled first
(`_fill_open_seats`); seed 0 is then already uncompletable: filling them is a cascade of 18
seats in 10 rounds, and in round 8 seats (8,13) and (11,14) block (9,12)
and (10,13), the last free cells of the 2x2 block at (9,12). Shown in
html_out/superlattice/swept_open_seats.html. Ivo: "the original placement
without check is wrong. for now, just check for this and discard" -
`completable_swept_map` returns None for such a board, and the superlattice
pass tests skip it (seed 0: no pages).
Conditions naming candidates of 2+ placement tiles: 34/31/7 (swept), 106
(frozen) - the compound situations of item 4, not computed yet.

**Suspension after the n-ary step (2026-11-13)** - Ivo: "suspension check
after the n-ary step". On the superlattice, seed 0 (3,10), (3,11), (4,9),
(4,11), (5,5), (5,10) and seed 1 (9,11) claimed - with their n-ary facts -
two cells that block each other; choosing any of them leaves a new
uncoverable 2x2 block (simulation). `Base.contradictory_after_nary(mem)`
finds these after the down pass from `Base.claimed(mem, c)` (map singles +
mem.collapsed targets, transitively); `Pyramid.onepass` then reruns the
whole pass with them suspended from the start
(`Base.suspend_contradictory(mem, also)`), so they leave no trace - their
n-ary facts in other tiles go too. Repeats until nothing new; the set only
grows. One rerun was enough on every map tried. Also catches, on the old
supersuperlattice swept map seed 0, (4,15), (4,17), (5,5). Every remaining
candidate on all superlattice maps now matches the simulation exactly.

**`.blocked` re-introduced (2026-11-14)** - Ivo: "Its time to re-introduce
keeping tab of blocking and self-blocking but we dont do unblocking yet. So
each time we touch base and done everything else, fill the tile's .blocked
list and also update the .blocked list of supertiles." `CoreItem.blocked`:
(id1, id2) pairs, low id first, of candidates that can never both be
chosen; (c, c) = c self-blocking. `Pyramid.update_blocked(mem)` runs when
`round_trips` reaches its fixed point (after every up and down step):
- `Base.update_blocked`: c1, c2 of different placement tiles block each
  other if a cell of `Base.claimed(c1)` + c1 is a diagonal neighbour of a
  cell of `Base.claimed(c2)` + c2; the pair goes into the tile(s) holding
  those two cells. Self-blocking: (c, c) for every suspended c, in c's
  tile. Same-tile pairs are skipped (one decision per tile). Full
  recompute every call.
- `Upstream.update_blocked`: each supertile's list is the union of its
  children's. The old transitive rule ("id0 forces both halves of a
  blocked pair -> id0 self-blocking", 2026-10-29) is what suspension
  already does, so it arrives as (id0, id0).
Checked (test_nary_superlattice.test_blocked_lists): frozen area
superlattice 30 pairs, seeds 1/2 4/0 pairs; every listed pair is a real
conflict when both are chosen; self-blocking = suspended; supertiles = union.
Not listed: 6 (seed 1) / 4 (seed 2) real conflicts that only arise when
both are chosen together - new seats neither makes alone, i.e. compounds
(item 4). Nothing reads .blocked yet; block-explicit is the next stage.

**Every blocked cell comes from a chosen one (2026-11-14)** - Ivo: "the
margin in swept_seed is created by actually chosen cells. This is the right
way. In test [frozen] area, there are blocked cells whose origin is
unexplained. Change this. Also for maps in all other tests." The frozen
area (test_nary_isolation._frozen_area_map, test_sudden_appearance.
test_frozen_area) is now built by representation.build_margin_free_map(9):
13x13, outer ring chosen, the ring inside it blocked by those cells, the
free 9x9 core at (2,2)..(10,10) - the same states as before, one ring
further out. **All frozen-area cell coordinates in this file before this
date are the old ones: add 1** ((6,7) -> (7,8), (8,7) -> (9,8), (9,5) ->
(10,6), ...); tile origin 1 -> 2, tile indices unchanged; step pages renamed
nary_frozen_area_steps_59.html / nary_frozen_area_p10_steps_52.html.
Results unchanged (all assertions shifted, superlattice counts identical).
Also: test_closure_refactor's minimal board (blocked (4,2), (6,2), (7,2) ->
chosen (5,1), (8,1); same results) and test_simple_situations.test_rectangle
(blocked (2,3), (3,3) -> chosen (1,4), (4,4)). No test calls
place_blocked_squares any more.

**Soft ("zipper") margin (2026-11-15)** - Ivo: "A margin as a solid wall of
chosen cells has an annoying property: Just a few more placements can
'freeze' large areas, that is, cells can no longer be chosen independently.
... In the line defining the margin, leave out every second placement".
`representation.build_zipper_margin_map(n)`: of the outer ring only the
cells with i + j even are chosen (no two diagonal, corners included), so
only every second cell of the ring inside is blocked; no seats to fill.
test_nary_isolation.test_nary_isolation_on_zipper_area: the frozen-area
scenario ((5,5), (6,5) placed) on it, placement tile (1,0) / (1,2), pages
html_out/nary_zipper_area_p10*.html / _p12*.html. The freezing is gone:
the most any candidate forces is 5 cells (solid wall: 20 for (5,2), 24 for
(5,9)); many force nothing. Pass = simulation exactly. Caveat: the free
cells of the two margin rings lie outside every tile (origin 2), so a chain
through them could not be followed - checked, none of these candidates
reaches them; a board where chains do would need tiles over the margin.

**Zipper swept maps and superlattice versions (2026-11-15)** - Ivo: "now do
the zipper margin version of Swept map, and the supertile-not-
supersupertile versions of frozen area and swept maps".
`build_framed_map(zipper=True)` / `build_swept_map(zipper=True)`: the frame
chooses only cells with r + c even. test_zipper_maps.py, pages in
html_out/zipper/: swept seeds 0/1/2 on the supersuperlattice and the
superlattice, the zipper frozen area on the superlattice (map, candidates,
and for the superlattice the entries page). Open seats the sweep leaves:
10/5/6 (solid frame: 18/19/8); seed 0 is completable now (solid: the
uncoverable block at (9,12)). Forcing stays small: at most 3-9 cells per
candidate. Every candidate's claims equal the simulation on every map. The
free frame cells lie inside the tiles here (origin 0), unlike the frozen
area's margin. Full suite now ~4.5 min (was ~2.3).

**Half-cells; tiles over the margin (2026-11-15)** - Ivo: "let's do the right
thing and extend the lattice of tiles to contain the margin cells too.
however keep the placement tiles at their old position. Also make only
cells that border to the free interior cells (the actual map cells)
eligible. Placing such a cell has an actual meaning - in the real space
map, it has a 1x2 / 2x1 inside of the actual map. ... We now allow the
selection of half-cells at the margin. Recompute the zipper maps and allow
half-cells to be forced. Later a half-cell will also be allowed to be a
candidate."
- `DeviceMemory(clip=True)`: the tile lattice covers the whole map, origin
  may be negative, edge tiles cut to the map (`Base.tile`/`Base.tiles`).
  Zipper frozen area: origin -1, 5x5 base tiles; a tile (ci, cj) at origin
  2 is (ci+1, cj+1) now, same cells.
- `DeviceMemory(interior=((r0, r1), (c0, c1)))`: the actual map's cells.
  `Base.eligible`: interior cells and half-cells (just outside, sharing an
  edge with an interior cell). `Base.restrict_to_real_map` (run by
  init_map): a cell's square covers pixels (i..i+1, j..j+1), so only blocks
  with upper-left r0-1..r1-1 need covering; conditions of non-eligible
  cells, conditions naming one, and conditions that make a cell a seat only
  for blocks outside the real map are dropped. Without interior nothing
  changes. Same day, Ivo, on a free non-eligible corner of a real block
  (first refused with a ValueError): "I see no problem here. It becomes an
  id_in of the margin tile and may also force an exit on the map." - so
  the conditions now keep every cell whose square overlaps the real map
  (`Base.covers_real_map`: interior, half-cells, and the quarter-cells
  diagonal to the core's corners); they can be forced and force. Test:
  test_zipper_maps.test_quarter_cells_can_be_forced - the zipper's other
  phase (`build_zipper_margin_map(9, phase=1)`) leaves (1,1), (1,11),
  (11,1), (11,11) free; superlattice candidates (3,3), (3,9), (9,3), (9,9)
  each force the one next to them; pass = simulation. `Base.eligible`
  (interior + half-cells) is kept for candidates later.

**Blocking marked on the full-closed maps (2026-11-16)** - Ivo: "For now, we
return to the full-closed margins of swept map and frozen area map. ... find
a situation where a path from a candidate blocks the path of a candidate
from another placement tile, and a candidate that is self-blocking. Mark
the blocking cells and the blocked candidates in the maps." Survey (one
pass, no compounds): swept seed 1, superlattice tiles - 4 blocking pairs,
self-blocking (9,11), (9,15), (11,15); frozen area, tiles (1,0) + (1,2)
together - 10 blocking pairs; no layout of the frozen area has a
self-blocking candidate (every single tile, both superlattice phases
checked). `mem.self_blocking` {c: (chain, blocking cell pairs)} records why
a candidate was suspended - needed for (9,11), which is self-blocking only
through its n-ary facts that the rerun drops (its chain then: 52 cells, 51
pairs - a cascade). `Base.blocking_pairs`, `Base.blocking_cells(mem, c1,
c2)`; `contradictory_after_nary` returns {c: (chain, pairs)}. Pages:
html_out/blocking/swept_seed1.html, frozen_area.html
(links_html.render_blocking_html); test_blocking_pages.py.

**Chains stop at the first contradiction (2026-11-16)** - Ivo on (9,15):
"(9,15) creates seats (8,15) and (7,16) that block each other. They deserve
a circle. But all others follow from a situation that we already flagged as
self-contradictory. The problem is we still pretend (8,15) and (7,16) to be
both placed and work through the consequences." `Base.chain_until_contradiction`
grows a candidate's chain layer by layer (single links; an n-ary target joins
once all members of one of its collapsed conditions, mem.collapsed, are in
the chain) and stops at the first layer with a blocking pair; all pairs of
that layer are kept. Used by suspend_contradictory and
contradictory_after_nary, so mem.self_blocking holds only first-generation
contradictions: (9,15) 3 cells, 1 pair ((7,16),(8,15)); (11,15) the same
pair; (9,11) 13 cells, 6 pairs (was 52 cells, 51 pairs) - derived as (9,11)
-> (11,12) -> (9,13) -> (8,15),(9,15),(11,14),(11,15) -> contradictions
(8 cells and 2 pairs since the n-ary step stops too, below).
The n-ary step itself stops too (2026-11-16, Ivo: "Everything derived from
an impossible situation is worthless and can only be trouble" - and with
block-explicit, part A up to the blocking pair stays valid while part B,
derived from placing both, would not): `Base.nary_links` checks c's aliases
for a blocking pair whenever they grow - first the entry aliases, then y and
y's chain inside T layer by layer. At the first pair it records
`mem.nary_contradictory[c] = (aliases, pairs)`, writes no triple into T for
that collapse (it would carry the chain on), and derives nothing more for c
in any tile. onepass adds those candidates to the rerun's suspensions.
Seed 1: the n-ary step catches (9,11) itself, at (8,16)/(9,15); its record
is now 8 cells, 2 pairs ((7,16),(8,15)), ((8,16),(9,15)). Final suspensions
unchanged on swept seeds 1, 2 and the frozen area. Still open: a
contradiction across tile boundaries (step 2 - from the children's .links
triples in Upstream); the after-pass check stays as the safety net. Blocking
PAIRS of two candidates are unaffected: both chains are consistent on their
own, and the combination is not propagated (no compounds).
**Block-explicit rule (named the unblocking rule until 2026-11-27) implemented (2026-11-15)** - Ivo: "From the foundations
script I conclude the unblocking rule is indeed just as legitimate as the
seat rule. Now implement unblocking." (docs/foundation, section 9: a
refutation stays valid in every later state, so a refuted candidate is
blocked for good.) `Pyramid.onepass` no longer suspends: every refuted
candidate (before the pass from single links - `suspend_contradictory`, now
detection only -, in the n-ary step, after the pass) is blocked in mem.map
by `Pyramid.block_explicit`, which records the reason in `mem.refuted` and the
round in `mem.block_explicit_rounds`, then fills the seats that makes
(`Pyramid.fill_seats`, the seat rule on the CPU, `Base.real_block`; raises
`cores.Uncompletable` on a real block with four blocked corners), and the
pass starts again from init_map. init_map already handles blocked cells with
no chosen blocker (blocked_corner_conditions). Results:
- swept seed 1, superlattice: round 1 blocks (9,15), (11,15), fills seats
  (10,14), (10,12); round 2 blocks (9,11) - now refuted by its single links
  ((10,13)/(11,12)), no n-ary facts needed. 5 blocking pairs on the new state
  (new: (5,11)/(9,9)).
- swept seed 2, superlattice: (10,11), (11,3), (16,15), (16,17), (17,11),
  then (15,11) in a later round; 4 seats.
- swept seed 2, supersuper layout: (16,15), (16,17); seats (17,14), (17,16),
  (18,12), (18,16) (test_onepass_from_state_only...).
- frozen area: nothing.
- swept seed 0 raw: filling its open seats hits the known hole - raises
  Uncompletable; tests use completable_swept_map.
Oracle (test_nary_superlattice._run): each round's refutations are replayed
on that round's state (choosing the cell leaves a hole), and every
candidate is checked against the simulation on the final state. .blocked has
no (c, c) entries after onepass any more. Blocking pages draw refuted
candidates on the state of their round.
**Clean split (2026-11-16)** - Ivo: "This is not a link, but an actual
placement in a step that is supposed to be analysis-only (of the form "if
candidate Z is chosen this will happen")." `Pyramid.onepass` is analysis
only again: no .state changes; refuted candidates are suspended in the pass
(as before 11-15) and reported in `mem.refuted`. Blocking them and filling
the seats is the CPU's placement step, `Pyramid.block_explicit` (log
`mem.block_explicit_rounds`); `Pyramid.analyse_and_block_explicit` alternates pass and
step until a pass refutes nothing. Seed 1 superlattice: one round blocks
(9,11), (9,15), (11,15) and fills (10,12), (10,14) (two rounds when
block-explicit ran inside the pass). Seed 2 superlattice: two rounds, (15,11)
in the second. Tests restored to the analysis-only behaviour, plus
test_analyse_and_block_explicit_reaches_a_stable_state and
test_block_explicit_step_swept_map; _run asserts the pass changes no state and
that every reported refutation is a real hole. Write-up:
docs/block_explicit/block_explicit.tex (make_block_explicit_tex.py) - the rule against
suspending and against block-explicit inside the pass. Open: where block-explicit
goes in the CPU step relative to the decisions.
**Blocking pairs from the pyramid; test-only helpers moved (2026-11-21)** -
`Base.claimed` was a global walk over the map's links, bypassing the
pyramid, and Base.update_blocked used it - so .blocked was not produced by
the pyramid at all. Now every secondary pass (a round trip's descent to
base level) finds the pairs at base level (`Base.blocked_level`, before the
n-ary step): from the tiles' simultaneous entries - the aliases
(candidate, entry) - each tile's reach of each candidate (`Base.entry_reach`:
the cells its entries force over the tile's single links), and adds the
pairs to the base tiles' .blocked - same rule, same placement of a pair in
the tiles holding its two cells. The reach exists only during that step
(Ivo: "we should not have a .reach field at level L where we spell out
every single cell reached by a candidate/supertile entry"); the levels keep
the pairs. `Base.update_blocked` only adds (c, c) for suspended candidates.
Single links only (Ivo: n-ary with n>1 is postponed).
A pair is found only if one secondary pass delivers both chains to the
tiles where they meet. Test
`test_blocking_pairs_delivered_in_different_secondary_passes`: swept seed 9
(superlattice phase (1,1)) and seed 23 (phase (0,0)) have pairs whose
chains arrive in different secondary passes (one from level 1, the other
only from level 2, the top) - none of the earlier test maps has one. All are
delivered together by the secondary pass from the top level and found. In
general: the up pass ends with a secondary pass from the top, whose realm is
the whole map, so the down-pass secondary passes add nothing for blocking.
Downstream was NOT complete: `Downstream._walk` never told the origin's own
child, so a chain that leaves the candidate's tile and comes back into it
through another child was lost there (swept seed 1: (9,16) -> (8,14) in
level-1 tile (0,1) -> (10,14) back in (1,1); seed 5: (17,5) in four base
tiles). Fixed 2026-11-21: src_child is told once the chain has left it.
Test `test_every_base_tile_gets_every_candidate_that_reaches_it`: after the
pass every base tile's final inbox (aliases) and its triples name exactly
the free candidates whose single-link chain reaches it.

**Self-blocking from the pyramid (2026-11-21)** - no global walk before the
pass any more: `Base.blocked_level` also finds (c, c) - a candidate whose
reach holds two cells that block each other - and `Pyramid.onepass` reruns
the pass with those suspended (as for the n-ary ones).
`Base.suspend_contradictory` only suspends what an earlier run found.
`mem.refuted` is a set; the reason for display is
`Base.test.refutation(mem, c)` (first-contradiction walk over single links,
or what `mem.nary_refuted` kept for n-ary refutations). `mem.self_blocking`
removed. Test `test_refuted_candidates_come_from_the_pyramid` (n-ary off):
the pyramid's refuted = the global single-link ones on the frozen area and
swept seeds 1, 2, 4, 5, 9, 23. Cost: one more pass whenever a map has a
refuted candidate. `chain_until_contradiction` stays in Base:
`contradictory_after_nary` (n-ary, postponed) still uses it - the one global
walk left. test_suspension_lifts_once_a_conflicting_cell_is_chosen records a
weakness, not a rule: the evidence of a permanent refutation is dropped when
the forced cell gets blocked (foundations, sections 4 and 9). Test `test_blocking_pairs_come_from_the_pyramid` (n-ary step
off): the pairs equal those of the global closure over single links on the
frozen area (both layouts) and swept seeds 1-6. With the n-ary step on, the
frozen area lists 27 pairs instead of 30 - three only show through n-ary
facts; test_blocked_lists no longer asks for completeness against the
simulation.
Ivo: "move everything in Base, Pyramid, Upstream, Downstream that is only
for test or display into a .test item": `Base.test.global_closure` (was
Base.claimed), `Base.test.blocking_cells`, `Pyramid.test.candidate_links`;
Upstream and Downstream have none. Still a global walk in the algorithm:
`Base.suspend_contradictory` and `Base.contradictory_after_nary` (with
chain_until_contradiction). Test isolation: the module-global SUSPENDED set
survives a test (test_blocked_lists then test_context_tiles fails); the
suite order hides it.
- Swept zipper maps: interior 1..N-2 (the frame row is the half-cell row);
  frozen zipper area: interior = the 9x9 core.
- Test helpers take interior too (_simulate_forced, _fill_open_seats,
  _holes; _run(clip, interior)).
- In the zipper maps as they are, no candidate forces a half-cell (even with
  every tile a placement tile). test_half_cells_can_be_forced: one more
  placement, (8,4), on the zipper frozen area - (5,3) forces the half-cells
  (4,1), (6,1); (7,8) forces (4,11), (6,11), (8,11), (10,11); pass =
  simulation. (With (2,5), (5,2) would force (2,1) but is contradictory -
  the real block at (3,1) - and is suspended after the n-ary step.)
- Half-cells as candidates: later.
- Found on the way, not followed up: with EVERY tile a placement tile
  (adjacent placement tiles, not a designed layout), zipper swept seed 2,
  the pass misses (12,18) and (14,17) for candidate (18,17) - also without
  interior, so not from this change.

**Trial blocking, "the fairy" (2026-11-22)** - Ivo: "It is worthwhile to
block fields that will not be part of any solution early." Rule found by
trial: place a free cell on a copy, fill seats until nothing changes; a
pixel left with no square -> block the cell; fill seats; repeat until no new
block. On swept seeds 1, 2, 4, 5, 9, 23 it finds every cell an exhaustive
cover search calls impossible and blocks none that is in a cover (the
search, with a step cap, leaves some cells undecided; the extras of the
repeated rule are all among those). Found by: the pass 1-5 per map, single
links ~80%, one trial round all but one (seed 1, (5,11), round 2). Ivo
checked the blocked cells and filled seats: accepted as correct. NOT
implemented - "without a better rule we cannot implement this": the trial
is a global per-cell propagation; a pyramid version would grow the reach
through seats (n-ary facts), postponed with n > 1. Pages
(html_out/blocking): trial_blocks.html (blocks per round, blocking pairs /
direct holes, real map), fairy_maps.html (initial vs after the fairy, map
of squares and real map), trial_10_13_steps.html (seed 2),
trial_5_13_steps.html (seed 1: (3,14), (4,15) are both forced by the trial,
needing two chain cells each - n-ary - and block each other). Scripts were
scratch only (not in the repo).

**Option 2, as first proposed (2026-11-08):** for the step at
level k (`Upstream.build_level(mem, k)` or `Downstream.down_level(mem, k)`):
1. Find the new candidate links of level k - the `candidate_links` that
   the step added.
2. Down: follow each to the base tiles its chain enters (the same
   walk-and-inbox mechanism as the down pass).
3. At base level: from each such tile's simultaneous entries, generate the
   n-ary links (compounds), and write them as new size-1 conditions into
   the cells' `SquareItem.forced_by` in `.map` (so everything downstream
   reads them the normal way).
4. Up: `Base.update_links` for the changed tiles, `Upstream.update_links`
   for their ancestors, up to level k.
5. Repeat 1-4 until the step adds no new candidate links (only additions
   ever happen, so this terminates).

**Decided (Ivo, 2026-12-10):** a base tile's `.simultaneous` stays as it
is (all entry candidates, grouped by placement tile); its `.blocked_pairs`
restricts compound generation instead - no compound id is generated that
contains a blocked pair. A compound = at most one candidate per group of
`.simultaneous`, no pair of `.blocked_pairs` (`bruteforce.
generate_compound_candidates` + `prune_blocked_compound_candidates` do this
in two steps; better to skip blocked combinations while generating).
Implemented the same day: `Base.generate_compounds` (skips blocked
combinations while generating), `Base.compounds_base` (last step of
`Pyramid.entries_pass`: a local `precompounds` {("compound", n): members}
per base tile, ids from `mem.compound_ids`, one per member set map-wide;
`CoreItem.compounds_def` = the precompounds that create a link,
`Base.compound_links`: a free cell of the tile or within 2 cells, not
forced by a member alone, with a pair/triple condition every member is
needed for). Map 23e: 37 tiles with precompounds (tile (4,2): 21, none
creates a link); 6 in .compounds_def, all in tile (3,3), all (9,11) + a
candidate of another placement tile. Against a propagation oracle (all
conditions, fixed point): 5 confirmed; ((9,11), (17,15)) claims (9,9),
which (17,15) forces alone through its own n-ary collapses; missed:
((17,9), (17,15)) -> (15,8), (16,6), (17,7), (18,5) (+ its supersets),
which also builds on (17,15)'s n-ary collapses. Both: aliases are single
links only - the single-candidate n-ary step (Base.nary_links) has to run
first. No test yet.

**N-ary step 1 on the skeleton (2026-12-10/11)** - Ivo: "start with step 1
but be careful: .conditions also contains ids from the neighboring tiles
which have candidate aliases as well"; 2026-12-11: "Run the pyramid up and
down several time to convergence. Keep the fields in the pyramid pass."
`Pyramid.nary_step1(mem)`: Phase1 on single links once (its ineligible
candidates suspended), then rounds on ONE pyramid (`entries_pass(keep=True)`
reuses it): up and down -> aliases (`Base.candidate_aliases`: entry ids +
in-tile reach, in every tile the candidate enters) -> candidates whose
aliases hold two diagonal neighbours suspended (`Base.self_contradictory`,
first contradiction) -> every other full collapse
(`Base.single_candidate_collapses`: a tile checks its own free cells against
the candidates entering it or one of its 8 neighbours) -> the link c -> y in
`CoreItem.collapses` of the tile holding y (`mem.collapse_links` records the
round). Nothing is written into the map (the 2026-11-13 rule "full
collapses inform only tile T" holds); the next round's up/down carries c's
chain on from y (`Base.candidate_terms` starts c's chain also at its
collapse cells, `Base.entries_base` makes them entries of c). Ends when a
round adds no link and suspends nothing. Full collapses only (no
partial/reduced conditions, no compounds). Checked (test_nary_step1.py)
against an oracle (one candidate, all conditions layer by layer, stop at
the first contradiction) on swept seeds 1, 2, 4, 11, 12, 23 and 23e:
ineligible = oracle-contradictory and every other candidate's aliases = the
oracle's forced set, exactly; map unchanged. Rounds: links/suspended per
round e.g. seed 12 38/8/8/5/6/0/0 and 0/6/0/1/1/2/0, 23e 28/5/0 and 0/1/0.
With only the tile's own entries (`neighbours=False`) seed 12 keeps (3,5),
(4,3), (10,3), (10,5) eligible (test_neighbour_tiles_needed).

**N-ary step 2: neighbour compounds (2026-12-17)** - Ivo: "yes, do step 2
with neighbour compounds" (after seed 3's random selection hit a
contradiction step 1 cannot see: no single candidate forces it).
`nary_step1(mem, compounds=True)`: per round, after step 1,
`Base.compound_collapses`: per tile, the units (candidates and compounds
with links) of the tile and its 8 neighbours; for each free y and each
pair/triple condition the minimal member sets covering its cells; a
compound = 2-3 candidates from distinct placement tiles, minimal, no blocked
pair, no subset already contradictory, y not already forced by a subset. Its
aliases (`Base.full_aliases`: own collapses + union of its members' aliases)
holding a diagonal pair -> `mem.blocked_compounds` (never chosen together);
else link compound -> y in `tile.collapses` and `compounds_def`, id from
`get_or_create_compound`, members in global `COMPOUNDS`; `is_candidate` of a
compound = not suspended and all members candidates. Converges in 6-14
rounds, 0.4-5.4 s (23e: 8 rounds, 239 compounds with links, 90
contradictory). Checked against the oracle: all pairs (289-510 per map), 300
random triples per map, 200 full random selections on 23e, 12, 4 (prediction
as the selection filter): exact, no contradiction (before step 2: 15 of 40
selections contradictory). (11,16)+(17,9) on 23e found contradictory
(test_step2_finds_the_23e_selection_contradiction). Cap at 3 members is a
choice, not shown sufficient; `compounds_def` from `compounds_base`
(own-tile precompounds) is overwritten by the collapse-based one in
`nary_step1`. Page: html_out/blocking/nary_step2_23e.html.

**Random placements to a complete tiling (2026-12-17)** - Ivo: "now go on
with random placements until a tiling is complete".
make_random_tiling_page.py: per step one superlattice phase ((1,1), (0,0),
(0,1), (1,0) in turn) as placement tiles; steps 1+2 to convergence on the
current map; one random selection, as on the step-2 page; that selection
chosen with its diagonals blocked and open seats filled. 35 runs (maps 1, 2,
4, 11, 12, 23, 23e x rng 1-5): every step's chosen cells = the prediction,
never a hole. Complete in 23 runs, 9-15 steps, about 10 s. Stuck in 12:
free cells left, every one contradictory on its own.
- Map 12 (5 runs): uncompletable from the start (exact solver), although
  completable_swept_map accepted it - it checks only for holes.
- 23e rng 3 (likewise 23 rng 3/5, 4 rng 3/4, 23e rng 5 presumably): step 1
  already makes the map uncompletable. (10,11) alone and (17,9) alone do it;
  both are eligible by steps 1+2 = the oracle (no forced contradiction).
**Gap:** eligibility is "forward forcing reaches no diagonal pair", not
"completable". A dead end shows up only as a region where every candidate
is contradictory; that needs a case split over a block's corners, which
forcing does not do.
**Dead-block check (2026-12-17)** - Ivo: "put the dead-block check into the
placement loop and rerun". `dead_block_checker` in
make_random_tiling_page.py: a selection is refused if some open 2x2 block
(no chosen corner, none forced by the selection) has no free corner that can
be added to the selection without a contradiction. The closure runs over all
of the map's conditions and every free cell, not only candidates. It is a
one-level case split, run on the CPU in the script and not in the pyramid.
Result: 67 runs on completable maps (1, 2, 4, 11, 23, 23e: rng 1-5, plus
6-13 on 1, 4, 23, 23e), all complete, all predictions exact. The check
turned down 0-4 candidates per run. Map 12: dead([]) is not empty (20
blocks in rows 1-5, cols 3-8), so it is recognised as uncompletable
before any placement. Not shown: that one level always suffices. Open: where
it goes in the design (Phase 2 per placement tile? as links in the pyramid?).
Pages: html_out/blocking/random_tiling_23e_r1.html and _r3.html (r3 was
stuck before the check); final_tilings.html (4 runs, map of squares + real
space).
**Zipper margins (2026-12-17)** - Ivo: "create 4 more maps, but with zipper
margins". Keys "z<seed>" (zipper_swept_map) in make_random_tiling_page: the
actual map (interior) is passed to DeviceMemory, seats, holes and dead
blocks. Only real blocks need covering. Only interior cells are selected;
half-cells are only forced (they are not candidates yet). Done = no real
block without a chosen corner; free cells whose blocks are all covered may
stay. Runs: z0-z7 x rng 1-2. 12 complete, every step = prediction.
- z7: uncompletable from the start (exact solver), but dead([]) is empty -
  the one-level check does not see it.
- z5: completable, yet stuck in both runs. Rng 1: (5,11) in step 1 passes
  the dead-block check but alone makes the map uncompletable (dead region
  rows 1-4, cols 5-9, at the margin). **One case-split level is not
  enough.**
Page: final_tilings_zipper.html (z0 rng 2, z1 rng 1, z3 rng 2, z6 rng 1).
**Oracle folder (2026-12-17)** - Ivo: "Put the "oracle" into an oracle
folder". Now theproject/oracle/ (repo root; Ivo, same day: "move
"oracle" to the base folder"):
- forcing.py: forced_closure, forced_set, ConditionIndex. These were
  make_nary_step1_page.oracle and test_nary_step1._oracle / _oracle_set,
  three copies of one closure.
- blocks.py: real_blocks, open_real_blocks, dead_block_checker (from
  make_random_tiling_page).
- exact.py: solve, the exact completability DPLL (it was only a scratch
  script).
Behaviour unchanged: final_tilings(_zipper).html byte-identical,
test_nary_step1 passes. Not moved: the "fairy"
(test_block_explicit_pass.fairy_reference / first_contradiction, with its
own _real_blocks).
**originalMaps (2026-12-17)** - Ivo: "Move all creation and definition of
original maps to a "originalMaps" folder and import from there. Also the
boundary creation functions". theproject/originalMaps/ (repo root, next to
oracle/); every importer imports from there:
- boundaries.py: margin_ring_positions, build_margin_free_map,
  build_zipper_margin_map (from representation), add_margin_ring (from
  closure), build_framed_map (from test_context_tiles);
- seats.py: DIAGONALS, state_only, real_block, is_seat, simulate_forced,
  seat_block, fill_open_seats, find_holes (from test_nary_isolation /
  test_nary_superlattice). The leading underscores are dropped, and _holes
  is now find_holes;
- swept.py: SWEPT_SEEDS, placement_core_indices, mark_placement_cores,
  place_chessboard_cores, build_swept_map, completable_swept_map,
  swept_interior, zipper_swept_map;
- scenarios.py: frozen_area_map, zipper_area_map, ZIPPER_INTERIOR,
  ZIPPER_ORIGIN;
- variants.py: VARIANTS, apply_edits (from make_original_map_page), plus
  board(key) / load(key), which replace three copies
  (make_nary_step1_page.board, test_nary_step1._board,
  make_random_tiling_page.load).
Left in the tests: scenario fixtures derived from the original maps
(test_refutation_steps._moved_board / _fairy_board,
test_block_explicit_pass._maps / _case_split_board,
test_upstream_forced_by.build_map), plus build_map_of_squares and
map_of_squares_from_array (generic, in representation). pytest.ini
pythonpath now includes "." (the root packages). Older notes above still
name the functions' former homes.
**bruteforce.py removed (2026-12-17)** - Ivo: "yes, move the five and delete
the rest". Moved:
- init_vacuum (+ _forces_offsets), update_forces, retag_forced_by and
  compute_conditions -> conditions.py, next to initial_map. This removed
  the conditions <-> bruteforce import cycle.
- get_or_create_compound -> cores.py, as a module function. cores now
  imports from conditions at module level; there are no more deferred
  imports.
Deleted with the rest: the November compound design
(create_compound_ids, generate_compound_candidates,
prune_compound_candidates, prune_blocked_compound_candidates,
compoundize_forced_by, propagate_compound_links) and test_compounds.py (7
tests); collapse_synced_ids and its 2 tests in test_context_tiles; the
unused prune_same_core_candidates / core_index, compute_eligibility /
_has_diagonal_conflict and block_explicit_path. Today's compounds are
Base.generate_compounds / Base.compound_collapses. Older notes still name
bruteforce.*.
**oldAlgo (2026-12-17)** - Ivo: "move the old algo files and tests to a new
folder oldAlgo. Copy the tests and rewrite them to run with the new algo".
- theproject/oldAlgo/ (git mv) holds the old pipeline (closure.py,
  alert_graphs.py, test_utils.py with closure_test_scorecards.json) and its
  tests: test_simple_situations, test_complex_graphs, test_impossible,
  test_margins, test_complex_blocked_links, test_sudden_appearance,
  test_closure_refactor and tests_generated (which pytest never collects:
  its name doesn't match test_*.py).
- It is on pytest.ini's pythonpath but not in testpaths; run it with
  `pytest oldAlgo` (24 passed with MPLBACKEND=Agg; with the Tk backend the
  display windows fail).
- originalMaps no longer uses closure: seats.place_square is its own copy.
  The frozen and zipper areas are now built by place_square +
  fill_open_seats instead of do_closure - states checked identical.
- New: SquarePlacement/new_closure.py, the new algorithm in do_closure's
  shape. close(states, shape, pos) works in three steps:
  1. pos is checked by Pyramid.nary_step1 (pos's tile as the placement
     tile); if it is ineligible it is rejected, otherwise its aliases are
     chosen;
  2. Pyramid.fill_seats;
  3. Pyramid.block_explicit_pass.
  Uncompletable or a forced contradiction raises InvalidTilingError.
  forced(states, shape, pos) gives the cells pos forces.
- Rewritten in SquarePlacement (same file names, 21 tests): the six
  scenario files above. They assert the observable facts (cells forced,
  cells chosen per placement, rejections, the cells refuted, full cover),
  with the old pipeline's results as literals.
- Old vs new on all 23 scenarios: same final maps, rejections at the same
  step. In two_forced the old pipeline blocked six cells via
  dissolve_blocked_paths; the new one reaches the same map with three
  seats + three refuted cells.
- Not rewritten: test_closure_refactor (old internals: window radius,
  5x5 edge subsets) and tests_generated (generated duplicates of the
  others).
- Still in SquarePlacement: representation.py (map builders and
  real_space_map, which new code uses, plus the old pipeline's displays).

**Open - to decide before building:**
- What a compound looks like in `.links`: as id_in of a triple (a
  `("compound", n)` id, as `get_or_create_compound` mints them)? What
  `is_candidate` says for it?
- How DUMMY is processed - a dying in is exactly a chain whose cells may
  complete an n-ary condition together with another candidate's.
- Whether a compound can itself become a member of a further compound
  (item 4 recommends NO, to avoid compute_eligibility's blow-up).

**Testing idea (proposed):** an independent oracle instead of
hand-enumerating situations - brute-force forward propagation on the whole
map: choose a set S of candidates (one per placement tile), mark them
chosen, apply every condition (single, pair, triple) to a fixed point, and
record the forced cells F(S). Then:
- soundness: every link the algorithm generates for a compound S forces
  only cells in F(S);
- completeness (small maps): for every small S (pairs, triples of
  candidates from different placement tiles), every cell in F(S) that no
  single member of S forces alone is explained by some generated link.
Run it on the hand-built scenarios first, then on swept maps.

**After n-ary links: blocking and unblocking (Ivo, 2026-11-08)** - the
next stage once item 5's link generation works. Blocking paths alone can
lead to situations where the placement options run out; then the
unblocking procedure has to step in. Blocking and unblocking are two more
sources of complexity - another reason for option 2: each up/down step is
followed by a full, easy-to-follow round trip to base level, into which
blocking and unblocking can later be hooked the same way as n-ary link
generation. Existing pieces to revisit then: `bruteforce.block_explicit_path`
(blocks a self-blocking cell, recomputes conditions), the old pipeline's
`closure.get_blocked_links` / `dissolve_blocked_paths`, the paused
kernel-style blocked-paths prototype in closure.py (memory note
c0-blocked-paths-mechanism-paused), and the CoreItem `.blocked` field
removed 2026-11-07 (item 3a, "Blocking - postponed").

## 6. Block-explicit misses cells that are ineligible only through a case split (found 2026-11-29)

Principle (Ivo, 2026-11-29): a cell is block-explicit if and only if it is
ineligible in all possible worlds - in no complete cover, for any future
sequence of cell selections. The block-explicit pass
(`Pyramid.block_explicit_pass`) and its map-global reference
(`test_block_explicit_pass.fairy_reference`) both find ineligible cells by
propagation only: place the cell, fill seats layer by layer, look for two
cells that block each other or a pixel with no square left. So only the
"if" direction holds - every blocked cell is ineligible
(`test_pass_blocks_are_sound`, `test_reference_blocks_are_sound`) - not the
"only if": a cell can be ineligible although propagation from it ends
without a contradiction. Showing it then takes a case split: a pixel left
uncovered, every square that could cover it tried in turn, each leading to
a contradiction.

Example (`test_block_explicit_pass.test_case_split_cells`, page
html_out/blocking/case_split.html): a 15x15 board made of 8 placements
only, (8,9) in no complete cover (checked with an ILP); propagation from it
ends without a contradiction; pixel (5,8) can only be covered by (4,8),
(5,7) or (5,8), and each fails. Not a margin effect: the same with 4 free
rows/columns added on every side.

How often: none of the 5 test maps (frozen area, swept seeds 1, 2, 4, 23)
has such a cell after the reference; random searches found them only
rarely. Consequence if left as is: the cell stays free, and a later
decision that picks it runs into a dead end (unless more placements first
turn the case split into propagation).

Open:
- accept the gap, or add a one-level case split to the pass: after
  propagating x, refute x if some uncovered pixel has only options that
  each fail by propagation (cost: one trial per option per pixel, on top
  of x's own trial). Deeper splits would be search.
- decide where a dead end is handled if the gap is accepted (backtracking
  in the CPU main?).

Related open points of the block-explicit pass (block_explicit_cases.html):
n-ary seats (case D4: a seat only two cells make together - the reference
finds it, a pass on single links does not); fan-out list only for cells that
split vs. every free cell (affects the per-round split between "refuted"
and "seat", not the final map); refuted cells outside the tile lattice are
not relayed down (clip off).

## 7. Block-explicit pass: n-ary seats not seen (implemented 2026-11-29)

The pass (`Pyramid.block_explicit_pass`, cores.py) is implemented: it
refutes, round by round, exactly the free cells whose chain of single links
holds two cells that block each other (`test_block_explicit_pass.
test_pass_rounds_equal_single_link_reference`, all maps), and every cell it
blocks is in no complete cover (ILP). Unit tests per case:
test_block_explicit_lists.py (pages block_explicit_fanout.html,
block_explicit_matching.html).

Gap against the fairy reference, which places every seat of a layer at
once: contradictions that need two cells together to make a seat (n-ary,
case D2 on block_explicit_cases.html). Round 1, cells the reference refutes
and the pass does not: swept seed 1: 3 of 7, seed 2: 3 of 16, seed 4: 6 of
21, seed 23: 2 of 20 (e.g. seed 1 (9,11), known to be refuted only through
n-ary facts). The fairy-reference comparisons are strict xfails on the swept
maps until an n-ary step closes the gap. Open: add the n-ary step to this
pass (the main pass has one: Base.nary_level in the round trips).

## 8. Pass 1a (fan-out blocking) never adds anything - understand why (2026-12-05)

Pass 1a (`Pyramid.fanout_blocking_pass`) finds a fan-out f with two
branches that end in cells a and b diagonal to each other, neither reaching
the other. Then f is ineligible, but f does not reach a diagonal neighbour
of its own along one branch, so pass 1b (self-blocking) does not find f
directly. This is a plausible scenario, and the hand-built maps in
test_fanout_blocking.py and test_self_blocking.
test_fanout_is_a_site_like_a_self_blocked_source show it does occur when
single links are set directly.

It never occurs on boards whose links come from geometry: on 3153 boards
(the swept maps and random 9x9..15x15 boards, the board before every fairy
round) 1a blocked 704 fan-outs on 442 boards, and every one of them was
already ineligible through 1b; the ineligible set with and without 1a was
the same on every board. The brute force agrees (`single_link_split`: 0 cells
pairwise-blocked but not self-blocked, also on the earlier 2985 boards).
Script: effect_1a.py (scratchpad, 2026-12-05).

So 1a is off: `Pyramid.single_link_phase1(mem, with_1a=False)` by default,
the code is kept, `with_1a=True` runs it again. Guard:
test_self_blocking.test_phase1_1a_adds_nothing (every round board).

Open:
- Understand why. Guess to check: a single link a -> b comes from a 2x2
  block whose other free corner is diagonal to a, so the geometry of two
  branches ending diagonal to each other may force one branch to reach a
  diagonal neighbour of a cell upstream on the other branch (self-blocking
  of a cell upstream of f, or of f itself).
- If it is a theorem, prove it (Wolfgang) and delete 1a; if not, find a
  geometric counterexample and switch 1a back on.
