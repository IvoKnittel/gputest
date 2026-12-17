"""Builds block_explicit.tex - "Block-explicit", draft 2 (2026-11-18): the rule as
implemented (the clean split) against suspending and against block-explicit
inside the pass, every step in three views - real space, the map of
squares, .conditions. The figures are computed: swept map seed 1
(superlattice placement tiles), one pass, then the CPU's block-explicit step
(Pyramid.analyse_and_block_explicit). Run: python make_block_explicit_tex.py, then
pdflatex block_explicit.tex (twice)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "foundation"))

from algo.cores import DeviceMemory, Pyramid, Base                    # noqa: E402
from algo.map_of_squares import StateEnum                             # noqa: E402
from test_nary_superlattice import completable_swept_map, superlattice_tiles   # noqa: E402
from test_nary_isolation import _state_only                      # noqa: E402
from tikz_maps import tikz_map, tikz_real                        # noqa: E402
from make_foundation_tex import PREAMBLE                         # noqa: E402

CODE = {StateEnum.free: 0, StateEnum.chosen: 1, StateEnum.blocked: 2}
ROWS, COLS = [5, 13], [8, 18]


def key(p):
    return f"{p[0]},{p[1]}"


def grid(states, shape):
    return [[CODE[states[(r, c)]] for c in range(shape[1])] for r in range(shape[0])]


def fig(st, **kw):
    d = dict(st=st, rows=ROWS, cols=COLS, cells={}, labels={}, arrows=[], rings=[], pixels=[], blocks=[])
    d.update(kw)
    return d


def mark(d, cells, cls):
    for p in cells:
        d["cells"].setdefault(key(p), []).append(cls)


def seat_pixels(before, refuted, seats):
    """For each seat the CPU step filled: the pixel (and its 2x2 block) that
    has only that square left once the refuted cells are blocked."""
    st = dict(before)
    for c in refuted:
        st[c] = StateEnum.blocked
    out = {}
    for x in seats:
        for p in (x[0] - 1, x[0]):
            for q in (x[1] - 1, x[1]):
                others = [k for k in ((p, q), (p, q + 1), (p + 1, q), (p + 1, q + 1)) if k != x]
                if all(st.get(k) == StateEnum.blocked for k in others):
                    out[x] = ((p, q), [k for k in others if k in refuted])
    return out


def build():
    raw, _filled = completable_swept_map(7, 3, 1)
    Pyramid.set_placement_tiles(superlattice_tiles(7, 7, (1, 1)), 3, 0)
    mem = DeviceMemory(_state_only(raw), 3)
    Pyramid.onepass(mem)
    report = {c: Base.test.refutation(mem, c) for c in mem.refuted}
    mem2 = DeviceMemory(_state_only(raw), 3)
    rounds = Pyramid.analyse_and_block_explicit(mem2)
    (before, refuted, seats), = mem2.block_explicit_rounds
    shape = raw.shape
    st0 = grid(before, shape)
    after = {idx: mem2.map[idx].state for idx in before}
    st1 = grid(after, shape)
    sp = seat_pixels(before, refuted, seats)

    F = {}
    d = fig(st0)
    c915, p915 = report[(9, 15)]
    c1115, _p = report[(11, 15)]
    mark(d, [x for x in c915 | c1115 if x not in ((9, 15), (11, 15))], "alias")
    mark(d, [(9, 15), (11, 15)], "cand")
    d["labels"]["9,15"] = "Z"
    d["rings"] = [list(p) for p in p915]
    F["report"] = d
    d = fig(st0)
    c911, p911 = report[(9, 11)]
    mark(d, [x for x in c911 if x != (9, 11)], "alias")
    mark(d, [(9, 11)], "cand")
    d["rings"] = [list(p) for p in p911]
    F["report911"] = d
    d = fig(st1)
    mark(d, sorted(refuted), "newblocked")
    mark(d, seats, "focus")
    newly = [idx for idx in before if before[idx] == StateEnum.free and after[idx] == StateEnum.blocked
             and idx not in refuted]
    mark(d, newly, "ghost")
    for x, (blk, _r) in sp.items():
        d["blocks"].append([blk[0], blk[1], "seat"])
    F["after"] = d
    facts = dict(rounds=rounds, refuted=sorted(refuted), seats=seats, newly=sorted(newly), seat_pixels=sp,
                 report={c: (len(ch), sorted(p)) for c, (ch, p) in report.items()})
    return F, facts


TITLE = r"""
\title{\textsf{Block-explicit}\\[0.3em]\large the rule as implemented, against suspending and against block-explicit inside the pass\\[0.2em]\normalsize in real space, on the map of squares, and in .conditions; draft 2}
\date{18 November 2026}
\author{}
"""

BODY = r"""
\begin{document}
\maketitle
\thispagestyle{empty}

A candidate $Z$ is \emph{refuted} when choosing it would force two cells that block each other. This note describes what the algorithm now does with such a candidate, why that is sound, and how it compares with the two earlier approaches: suspending $Z$ for a pass (until 15 November), and block-explicit inside the pass (15 to 16 November). Every step is read three ways, as in \emph{Conditions and the Map} (\code{docs/foundation}, cited as F\,1 to F\,9): \emph{in real space} (pixels and the squares placed on them), \emph{on the map of squares} (one cell per square position, free, chosen or blocked), and \emph{in .conditions} (each free cell's terms). Figures show the map of squares on the left and real space on the right.

%------------------------------------------------------------------
\section{The situation}

\begin{figure}[H]\centering
@@PAIR:report@@\\[6pt]
@@PAIR:report911@@
\caption{Swept map seed 1, superlattice placement tiles, as one pass reports it. Top: $Z=(9,15)$ forces $(8,15)$ and $(7,16)$, whose squares would overlap in pixel $(8,16)$ (red); $(11,15)$ (also outlined) forces $(9,15)$'s cells and runs into the same pair. Bottom: $(9,11)$ is refuted only through its n-ary facts; its chain up to the first contradiction has @@n911@@ cells and two blocking pairs.}
\end{figure}

\inreal
Placing the square $Z=(9,15)$ leaves two pixels with one square each, $(8,15)$ and $(7,16)$. Those two squares would overlap in a single corner pixel, $(8,16)$; whichever is placed forbids the other, and the other's pixel becomes a hole. So the square $Z$ can never be part of a cover.

\onmap
$Z$ forces two cells that are diagonal neighbours: they block each other. One pass reports three refuted candidates: $(9,15)$, $(11,15)$ and $(9,11)$. The pyramid finds them during the pass: a candidate whose reach in the tiles holds two cells that block each other. Shown here is each chain up to its \emph{first} contradiction only (\code{Base.\allowbreak test.\allowbreak refutation}).

\interms
$Z$'s aliases contain two cells that block each other; in the defect-term reading of F\,9, a defect term whose remaining members are all aliases of $Z$: $\T{Z}\to\bot$. The code finds it by the diagonal pair in the chain, not by stored defect terms (those are a proposal, F\,4).

%------------------------------------------------------------------
\section{Why a refutation is permanent}

\inreal
Every later placement only takes squares away from pixels: a placed square forbids its four corner neighbours, and nothing ever gives a forbidden square back. A pixel that $Z$ leaves with one square keeps at most that one square in every later picture. So if placing $Z$ leaves a hole now, it does so in every later picture: \textbf{no complete cover contains the square $Z$}.

\onmap
States only go free $\to$ chosen and free $\to$ blocked. If $(8,15)$ is later chosen from elsewhere, it blocks $(7,16)$, which $Z$ still forces; if $(7,16)$ gets blocked, $Z$ forces a blocked cell. Either way it is the hole again. The earlier assumption that ``once one of the blocked cells is chosen, $Z$ becomes eligible again'' (12 November) is wrong.

\interms
Terms only shrink (a chosen member drops out) or die (a blocked member). A link $Z\to y$, once there, stays until $y$ is decided; the refutation, derived from such links, stays valid in every later state.

\paragraph{The block-explicit rule.} A refuted candidate is blocked: its square is forbidden. It stands beside the \textbf{seat rule} (a pixel with one square left gets that square). Both turn a fact that holds in every complete cover into a state, and both are applied by the CPU between passes.

\paragraph{No freedom is lost.} Blocking $Z$ removes no complete cover, since none contains $Z$. A seat that the block creates is in every complete cover too: with $Z$ out of every cover, that pixel's last square is its only cover. The set of complete covers is the same before and after a block-explicit step.

%------------------------------------------------------------------
\section{As implemented: the clean split}

The pass is \emph{analysis only}: it answers ``if $Z$ is placed, this will happen'' and never changes the picture. Acting on its findings is the CPU's placement step.

\begin{algebra}
\textbf{Pass} (\code{Pyramid.onepass}), on a fixed state:\\
\quad 1.\ \code{init\_map}: conditions from \code{.state}\\
\quad 2.\ suspend the candidates an earlier run found refuted (none at first; \code{Base.suspend\_contradictory})\\
\quad 3.\ up and down passes with round trips; every secondary pass finds, at base level, blocking pairs and self-blocking candidates $(Z,Z)$ from what it delivered to the tiles (\code{Base.blocked\_level})\\
\quad 4.\ refuted: $(Z,Z)$ in \code{.blocked}, or through n-ary facts (\code{Base.contradictory\_after\_nary}) $\Rightarrow$ pass rerun from 1 with them suspended\\
\quad 5.\ report: \code{mem.refuted}, the set of refuted candidates\\[0.4em]
\textbf{CPU placement step} (\code{Pyramid.block_explicit}):\\
\quad 6.\ block-explicit rule: every reported $Z$ gets \code{.state = blocked}\\
\quad 7.\ seat rule: fill seats to a fixed point (\code{Pyramid.fill\_seats}); a real pixel with all four squares forbidden raises \code{Uncompletable}\\
\quad 8.\ log the round in \code{mem.block\_explicit\_rounds}; next pass\\[0.4em]
\cmt{\code{Pyramid.analyse\_and\_block\_explicit} alternates the two until a pass refutes nothing.}
\end{algebra}

\begin{figure}[H]\centering
@@PAIR:after@@
\caption{After the CPU's block-explicit step. Red: the three refuted candidates, now blocked (forbidden). Blue: the seats this creates, $(10,12)$ and $(10,14)$, now placed, with the pixels they are the last square for, $(10,12)$ and $(10,15)$. Dashed: the position those seats forbid. The next pass on this state refutes nothing.}
\end{figure}

\inreal
Within the pass, nothing is drawn: the squares $(9,11)$, $(9,15)$ and $(11,15)$ are only left out of the candidates. In the CPU step their positions become forbidden for good. That takes the second-to-last square from two pixels: pixel $(10,15)$ had only $(9,15)$ and $(10,14)$ left, and pixel $(10,12)$ only $(9,11)$ and $(10,12)$. So $(10,14)$ and $(10,12)$ are placed, and they forbid their own corner neighbours.

\onmap
Within the pass a refuted candidate is \emph{suspended}: no candidate, no chain, its own \code{.blocked} entry is $(Z,Z)$, its state stays free. The CPU step sets it blocked; the blocks with $Z$ as a corner may become seats, which the seat rule fills.

\interms
The next \code{init\_map} needs nothing new. A blocked cell with no chosen cell behind it is already handled (\code{Base.blocked\_corner\_conditions}): every term naming $Z$ dies, and the blocks with $Z$ as a corner get terms for their remaining open corners. A seat is a term that came out empty.

\paragraph{Results.}
\begin{center}\small
\begin{tabular}{@{}>{\raggedright}p{0.25\linewidth}p{0.07\linewidth}>{\raggedright}p{0.3\linewidth}>{\raggedright\arraybackslash}p{0.28\linewidth}@{}}
\toprule
map & round & blocked & seats placed\\
\midrule
swept seed 1, superlattice & 1 & $(9,11)$, $(9,15)$, $(11,15)$ & $(10,12)$, $(10,14)$\\
swept seed 2, superlattice & 1 & $(10,11)$, $(11,3)$, $(16,15)$, $(16,17)$, $(17,11)$ & $(17,14)$, $(17,16)$, $(18,12)$, $(18,16)$\\
 & 2 & $(15,11)$ & --\\
swept seed 2, \code{build\_swept\_map} layout & 1 & $(16,15)$, $(16,17)$ & $(17,14)$, $(17,16)$, $(18,12)$, $(18,16)$\\
frozen area & -- & -- & --\\
\bottomrule
\end{tabular}
\end{center}
On seed 2 with superlattice tiles, $(15,11)$ is refuted only on the picture the first round leaves.

%------------------------------------------------------------------
\section{Approach 1: suspending (12 to 15 November)}

The refuted candidate was suspended for the pass, and nothing else happened. The idea was a ``harmless postponement'' until another placement resolved the blocking; section 2 shows that this never happens.

\inreal
The picture never changes. The square $Z$ stays available on paper although no complete cover uses it, and the pixels that depend on it, $(10,12)$ and $(10,15)$ here, are never seen to have a single square left.

\onmap
Every pass finds the same refutation again and suspends $Z$ again; the n-ary ones like $(9,11)$ cost a rerun of the whole pass each time. Nothing invalid is ever chosen, since a suspended $Z$ is never a decision: the same complete covers remain.

\interms
The terms naming $Z$ stay alive, and the blocks with $Z$ as a corner never get their reduced terms, so the seats that blocking $Z$ makes are never found to be forced.

%------------------------------------------------------------------
\section{Approach 2: block-explicit inside the pass (15 to 16 November)}

The first implementation applied the block-explicit rule \emph{inside} \code{onepass}: a refuted candidate was blocked at once, the seats that made were filled, and the pass restarted from \code{init\_map}, until a pass refuted nothing.

\inreal
The analysis drew squares into the picture. Placing $(10,14)$ is a placement, made in a step meant to answer ``if $Z$ is placed, this will happen''. Forced or not, the analysis then reported on a picture the caller had not handed it. On the raw swept map with seed 0, whose open seats cannot all be filled, the analysis itself ran into a hole and raised \code{Uncompletable}.

\onmap
Each refutation found before the up pass was blocked before the rest was analysed, so later findings used the blocks within the same call. On seed 1, $(9,15)$ and $(11,15)$ were blocked first; on that state $(9,11)$ was refuted by its single links alone (pair $(10,13)/(11,12)$), one round later: two rounds where the clean split needs one. On the GPU the device would have written \code{.state}, which the design leaves to the CPU.

\interms
Terms were rebuilt from a state that changed inside the call. A refutation found in a later round could rest on an earlier round's blocks, so every check had to replay each round on its own state.

%------------------------------------------------------------------
\section{Side by side}

\begin{center}\footnotesize
\begin{tabular}{@{}>{\raggedright}p{0.22\linewidth}>{\raggedright}p{0.22\linewidth}>{\raggedright}p{0.22\linewidth}>{\raggedright\arraybackslash}p{0.24\linewidth}@{}}
\toprule
 & suspending & block-explicit in the pass & clean split (implemented)\\
\midrule
\multicolumn{4}{@{}l}{\textit{real space}}\\
the picture & never changes & changed by the analysis & changed by the CPU step only\\
square $Z$ & stays available & forbidden at once & forbidden in the CPU step\\
pixels left with one square & never seen & filled by the analysis & filled by the CPU step\\
\midrule
\multicolumn{4}{@{}l}{\textit{map of squares}}\\
refuted $Z$ & suspended each pass & blocked & suspended in the pass, then blocked\\
refutation found again & every pass & no & no\\
seed 1 & 3 suspended each pass & 2 rounds & 1 round\\
\code{Uncompletable} raised in & nowhere & the analysis & the CPU step\\
\midrule
\multicolumn{4}{@{}l}{\textit{.conditions}}\\
terms naming $Z$ & stay alive & die from the next rebuild in the call & die from the next pass\\
terms of blocks with $Z$ as a corner & never reduced & reduced within the call & reduced from the next pass\\
\code{.blocked} after the pass & pairs and $(Z,Z)$ & pairs only & pairs and $(Z,Z)$\\
\midrule
same complete covers & yes & yes & yes\\
\bottomrule
\end{tabular}
\end{center}

%------------------------------------------------------------------
\section{Open points}
\begin{enumerate}[leftmargin=*,itemsep=0.3em]
\item \textbf{Blocking pairs are not blocked explicitly.} Two candidates from different placement tiles that block each other, like $(3,5)$ and $(5,9)$ on seed 1, are each possible alone; only together do they leave a hole. They stay in \code{.blocked} and constrain the decisions, not the picture.
\item \textbf{Cost of the split.} What a block teaches is used one pass later. Since the CPU step is cheap and the next pass is needed anyway after the decisions, this is expected to cost little; it has not been measured.
\item \textbf{The decisions.} \code{analyse\_and\_block\_explicit} has no decisions yet. In the full CPU main, the block-explicit and seat rules go into the same placement step as the chosen candidates, and the order within that step needs fixing: block refuted candidates before or after placing the decisions, which may refute more.
\end{enumerate}

\end{document}
"""


def pair(f, S=0.34, P=0.31):
    return (r"\begin{tabular}{@{}c@{\hspace{0.7cm}}c@{}}" + "\n" + tikz_map(f, S) + "\n&\n" + tikz_real(f, P)
            + r"\\[2pt]" + "\n" + r"\figlabel{map of squares} & \figlabel{real space}" + "\n" + r"\end{tabular}")


def main():
    F, facts = build()
    print(facts)
    body = BODY
    for name, f in F.items():
        body = body.replace(f"@@PAIR:{name}@@", pair(f))
    body = body.replace("@@n911@@", str(facts["report"][(9, 11)][0]))
    assert "@@" not in body
    open(os.path.join(HERE, "block_explicit.tex"), "w", encoding="utf-8").write(PREAMBLE + TITLE + body)
    print("written")


if __name__ == "__main__":
    main()
