"""The oracle: map-global reference computations, outside the pyramid
(collected here 2026-12-17, Ivo: "Put the "oracle" into an oracle folder").
They read the whole map at once and serve as ground truth for the pyramid
passes, and - for now - as the placement loop's lookahead.

- forcing: place a set of cells, apply every condition of the map
  (.forced_by: single, pair, triple) layer by layer, stop at the first
  layer with two cells that block each other (diagonal neighbours) or when
  nothing new is forced. forced_closure (layers, reports the first pair),
  forced_set (None at a contradiction), ConditionIndex (the same closure as
  a worklist, fast, for many calls on one map).
- blocks: the 2x2 blocks that need covering (real_blocks, open_real_blocks)
  and the dead-block check (dead_block_checker): a one-level case split
  over the corners of every open block.
- exact: exact completability (solve), a small DPLL - every real block
  gets a chosen corner, no two chosen cells diagonal neighbours.

Not here (yet): the "fairy" (test_block_explicit_pass.fairy_reference,
first_contradiction) - the older trial-blocking reference, which also fills
seats and checks for uncoverable blocks.
"""
from oracle.forcing import forced_closure, forced_set, ConditionIndex
from oracle.blocks import real_blocks, open_real_blocks, dead_block_checker
from oracle.exact import solve

__all__ = ["forced_closure", "forced_set", "ConditionIndex", "real_blocks", "open_real_blocks",
           "dead_block_checker", "solve"]
