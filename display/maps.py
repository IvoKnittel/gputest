"""One map of squares on screen: the map panel (.state only) and the real-space
panel. Copied from SquarePlacement/representation.py (2026-12-17) and cut down
to what the new algorithm has: .state - no alerts, links or rectangles.

A map here is a numpy array of items with a .state (StateEnum), e.g.
SquareItem; map_from_states builds one from a {cell: state} dict (the
new_closure / oracle form).
"""
import colorsys
import random
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from algo.map_of_squares import SquareItem, StateEnum

DIAGONAL_OFFSETS = ((-1, -1), (-1, 1), (1, -1), (1, 1))

# free=white, chosen=cyan, blocked=gray; grid lines black; margin=light grey
# (the space around a panel's cells, and the background of a cropped panel)
FREE_COLOR = (1, 1, 1)
CHOSEN_COLOR = (0, 1, 1)
BLOCKED_COLOR = (0.5, 0.5, 0.5)
MARGIN_COLOR = (0.9, 0.9, 0.9)


def map_from_states(states, shape):
    """A map of SquareItem with the given {cell: state}."""
    m = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        m[idx] = SquareItem()
        m[idx].state = states[idx]
    return m


def real_space_map(m):
    """The (n+1) x (m+1) real-space grid of an n x m map: a chosen cell (i, j)
    covers the real cells (i..i+1, j..j+1), set to 1; 0 is uncovered.

    Returns (real_space, error): error is True as soon as two chosen cells
    are diagonal neighbours - they would share a single real corner, which
    no tiling allows; the scan stops there."""
    rows, cols = m.shape
    real_space = np.zeros((rows + 1, cols + 1), dtype=int)
    for i in range(rows):
        for j in range(cols):
            if m[i, j].state != StateEnum.chosen:
                continue
            real_space[i:i + 2, j:j + 2] = 1
            for di, dj in DIAGONAL_OFFSETS:
                ni, nj = i + di, j + dj
                if 0 <= ni < rows and 0 <= nj < cols and m[ni, nj].state == StateEnum.chosen:
                    return real_space, True
    return real_space, False


def is_realmap_cover_complete(m, margin=0):
    """True if every real cell is covered by a chosen cell, margin real
    rings trimmed off each side first (a blocked border is never covered).
    False on a diagonal conflict (real_space_map's error)."""
    real_space, error = real_space_map(m)
    if error:
        return False
    if margin:
        real_space = real_space[margin:-margin, margin:-margin]
    return bool((real_space != 0).all())


@dataclass
class RealSpaceMargin:
    """How the real-space panel treats a permanently blocked border (e.g.
    originalMaps.build_margin_free_map): width real cells on every side,
    painted color (crop=False) or cut off (crop=True, the trim
    is_realmap_cover_complete(margin=width) does). Pass none for a board
    without such a border."""
    width: int = 1
    color: tuple = BLOCKED_COLOR
    crop: bool = False


# chosen cells get slightly different shades of cyan in real space, so
# neighbouring squares stay distinguishable: NUM_CYAN_SHADES hues within
# +/- CYAN_HUE_SPREAD of CHOSEN_COLOR's hue
CYAN_HUE_SPREAD = 0.1
NUM_CYAN_SHADES = 16
_CHOSEN_HUE, _CHOSEN_SATURATION, _CHOSEN_VALUE = colorsys.rgb_to_hsv(*CHOSEN_COLOR)
_CYAN_SHADE_HUES = [_CHOSEN_HUE + (k / (NUM_CYAN_SHADES - 1) - 0.5) * 2 * CYAN_HUE_SPREAD
                    for k in range(NUM_CYAN_SHADES)]


def _shade_of_cyan(pos, colormap):
    """The shade of chosen cell pos, drawn once (global random module) and
    memoised in colormap (black = not drawn yet)."""
    if not colormap[pos].any():
        hue = _CYAN_SHADE_HUES[random.randrange(NUM_CYAN_SHADES)] % 1.0
        colormap[pos] = colorsys.hsv_to_rgb(hue, _CHOSEN_SATURATION, _CHOSEN_VALUE)
    return colormap[pos]


def _state_rgb(m):
    rgb = np.empty((*m.shape, 3))
    colour = {StateEnum.free: FREE_COLOR, StateEnum.chosen: CHOSEN_COLOR, StateEnum.blocked: BLOCKED_COLOR}
    for idx in np.ndindex(m.shape):
        rgb[idx] = colour[m[idx].state]
    return rgb


def _grid_on(ax, rows, cols, offset=-0.5):
    """A black line at every cell boundary of a rows x cols imshow."""
    x_lines = np.arange(offset, cols + offset + 1, 1)
    y_lines = np.arange(offset, rows + offset + 1, 1)
    ax.vlines(x_lines, y_lines[0], y_lines[-1], color='black', linewidth=1)
    ax.hlines(y_lines, x_lines[0], x_lines[-1], color='black', linewidth=1)


def _frame(ax, cells, w, rows, cols, color, zorder):
    for i, j in cells:
        if w <= i < rows - w and w <= j < cols - w:
            ax.add_patch(Rectangle((j - w - 0.5, i - w - 0.5), 1, 1, linewidth=2,
                                   edgecolor=color, facecolor='none', zorder=zorder))


def display_closure_step(m, pos=None, title="", show_real=False, ax=None, colormap=None,
                         margin=None, roi_margin=0, newly_blocked=None, newly_chosen=None,
                         title_color=None):
    """Show map m: free/chosen/blocked, a black grid.

    pos: a cell, or a list of cells, framed red (the placement).
    newly_blocked / newly_chosen: cells framed yellow (what the step
      changed). If either is given and both are empty, and pos is None,
      nothing is drawn and False returned - the step changed nothing.
    show_real: a second panel with the real space, each chosen square in its
      own shade of cyan (colormap: (rows, cols, 3) array memoising the
      shades, black = not drawn yet; a fresh one if None). A diagonal
      conflict leaves this panel empty and returns True.
    margin: a RealSpaceMargin for the real-space panel.
    roi_margin: outer rings of m left out of the map panel (and their
      squares out of the real-space panel) - e.g. the outer chosen ring of
      build_margin_free_map, a construction detail.
    ax: draw the map panel into this axes, no figure, no plt.show (only
      with show_real=False). Otherwise a new figure, shown with plt.show().
    title_color: colour of the title (e.g. 'red' for a rejection).

    Returns error: True on a diagonal conflict in the real-space panel."""
    if (newly_blocked is not None or newly_chosen is not None) \
            and not (newly_blocked or newly_chosen) and pos is None:
        return False
    rows, cols = m.shape
    if colormap is None:
        colormap = np.zeros((rows, cols, 3))
    error = False
    if show_real:
        fig, (ax, ax_real) = plt.subplots(1, 2, figsize=(10, 5))
        standalone = True
    else:
        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(5, 5))
    w = roi_margin
    ax.set_facecolor(MARGIN_COLOR)
    rgb = _state_rgb(m)
    if w:
        rgb = rgb[w:rows - w, w:cols - w]
    ax.imshow(rgb)
    if title_color is None:
        ax.set_title(title)
    else:
        ax.set_title(title, color=title_color)
    ax.axis('on')
    _grid_on(ax, rows - 2 * w, cols - 2 * w)

    _frame(ax, (newly_blocked or []) + (newly_chosen or []), w, rows, cols, 'yellow', 6)
    if pos is not None:
        _frame(ax, pos if isinstance(pos, list) else [pos], w, rows, cols, 'red', 7)

    if show_real:
        real_display, error = real_space_map(m)
        if error:
            ax_real.set_title('real space (corrupt - skipped)')
            ax_real.axis('off')
        else:
            real_rgb = np.ones((*real_display.shape, 3))
            if margin is not None and not margin.crop:
                mw = margin.width
                real_rgb[:mw, :] = margin.color
                real_rgb[-mw:, :] = margin.color
                real_rgb[:, :mw] = margin.color
                real_rgb[:, -mw:] = margin.color
            for i in range(w, rows - w):
                for j in range(w, cols - w):
                    if m[i, j].state == StateEnum.chosen:
                        real_rgb[i:i + 2, j:j + 2] = _shade_of_cyan((i, j), colormap)
            if margin is not None and margin.crop:
                mw = margin.width
                real_display = real_display[mw:-mw, mw:-mw]
                real_rgb = real_rgb[mw:-mw, mw:-mw]
            ax_real.imshow(real_rgb)
            ax_real.set_title('real space')
            ax_real.axis('on')
            _grid_on(ax_real, *real_display.shape)

    if standalone:
        plt.tight_layout()
        plt.show()
    return error
