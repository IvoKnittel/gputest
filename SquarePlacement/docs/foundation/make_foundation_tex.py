"""Builds foundation.tex - "Conditions and the Map", draft 2 (2026-11-18):
every notion in three views - real space, the map of squares, .conditions.
The figures are TikZ (tikz_maps.py), drawn from the same computed data as
foundation.html (make_foundation.build: examples.py / engine.py - vacuum
conditions and compute_conditions only). Run: python make_foundation_tex.py,
then pdflatex foundation.tex (twice)."""
import os

from make_foundation import build
from tikz_maps import tikz_map, tikz_graph, tikz_real

HERE = os.path.dirname(os.path.abspath(__file__))

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,left=34mm,right=34mm,top=34mm,bottom=38mm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,patterns}
\usepackage{float}
\usepackage[font=small,labelfont=bf,skip=6pt]{caption}
\usepackage{booktabs}
\usepackage{array}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.55em}
\setlength{\textfloatsep}{14pt}
\setlength{\intextsep}{14pt}

\definecolor{ink}{HTML}{1D2733}
\definecolor{inksoft}{HTML}{55606C}
\definecolor{gridc}{HTML}{BCC2BA}
\definecolor{chosen}{HTML}{24525F}
\definecolor{blockedc}{HTML}{C9CEC7}
\definecolor{hatch}{HTML}{8F978E}
\definecolor{candc}{HTML}{C27A12}
\definecolor{candtint}{HTML}{F6DFB6}
\definecolor{cand2c}{HTML}{6D55B3}
\definecolor{cand2tint}{HTML}{DDD5F3}
\definecolor{focus}{HTML}{2C7DA0}
\definecolor{focustint}{HTML}{CFE6EF}
\definecolor{bad}{HTML}{C0392B}
\definecolor{okc}{HTML}{3F7D4A}

\newcommand{\incode}{\textsf{\scriptsize\color{okc}[in code]}}
\newcommand{\proposed}{\textsf{\scriptsize\color{candc}[proposed]}}
\newcommand{\view}[1]{\par\medskip\textsf{\small\bfseries\color{inksoft}#1}\par}
\newcommand{\inreal}{\view{In real space}}
\newcommand{\onmap}{\view{On the map of squares}}
\newcommand{\interms}{\view{In .conditions}}
\newcommand{\code}[1]{\texttt{#1}}
\newcommand{\T}[1]{\ensuremath{\{#1\}}}
\newenvironment{algebra}{\begin{center}\begin{minipage}{0.92\linewidth}\raggedright\small\setlength{\parskip}{0.2em}}{\end{minipage}\end{center}}
\newcommand{\cmt}[1]{{\color{inksoft}\textit{#1}}}
\newcommand{\figlabel}[1]{{\footnotesize\textsf{\color{inksoft}#1}}}
"""

TITLE = r"""
\title{\textsf{Conditions and the Map}\\[0.3em]\large real space, the map of squares, and .conditions\\[0.2em]\normalsize SquarePlacement foundations, draft 2}
\date{18 November 2026}
\author{}
"""

LEGEND = r"""
\paragraph{Legend.} Every figure shows the same situation twice: on the map of squares (left) and in real space (right).

\smallskip
\begin{tabular}{@{}p{0.47\linewidth}p{0.47\linewidth}@{}}
\figlabel{map of squares: one box per square position} & \figlabel{real space: one box per pixel}\\[2pt]
\begin{tikzpicture}[x=0.38cm,y=0.38cm,baseline=-3pt]
\fill[white] (0,0) rectangle (1,-1); \draw[gridc] (0,0) rectangle (1,-1); \node[anchor=west,font=\footnotesize] at (1.2,-0.5) {free};
\fill[chosen] (4,0) rectangle (5,-1); \node[anchor=west,font=\footnotesize] at (5.2,-0.5) {chosen};
\fill[blockedc] (9.2,0) rectangle (10.2,-1); \fill[pattern=north east lines,pattern color=hatch] (9.2,0) rectangle (10.2,-1); \node[anchor=west,font=\footnotesize] at (10.4,-0.5) {blocked};
\end{tikzpicture}
&
\begin{tikzpicture}[x=0.38cm,y=0.38cm,baseline=-3pt]
\fill[chosen,fill opacity=0.32] (0,0.4) rectangle (2,-1.6); \draw[chosen,line width=0.9pt] (0.07,0.33) rectangle (1.93,-1.53); \node[anchor=west,font=\footnotesize] at (2.2,-0.5) {placed square};
\draw[hatch,line width=0.6pt] (8.37,-0.37) -- (8.63,-0.63) (8.37,-0.63) -- (8.63,-0.37); \node[anchor=west,font=\footnotesize] at (8.9,-0.5) {forbidden position};
\end{tikzpicture}\\[6pt]
\begin{tikzpicture}[x=0.38cm,y=0.38cm,baseline=-3pt]
\draw[candc,line width=1.4pt] (0.07,-0.07) rectangle (0.93,-0.93); \node[anchor=west,font=\footnotesize] at (1.2,-0.5) {candidate $Z$};
\fill[candtint] (6.4,0) rectangle (7.4,-1); \draw[gridc] (6.4,0) rectangle (7.4,-1); \node[anchor=west,font=\footnotesize] at (7.6,-0.5) {forced by $Z$};
\end{tikzpicture}
&
\begin{tikzpicture}[x=0.38cm,y=0.38cm,baseline=-3pt]
\draw[candc,line width=1.5pt] (0.04,0.36) rectangle (1.96,-1.56); \node[anchor=west,font=\footnotesize] at (2.2,-0.5) {$Z$};
\fill[candtint,fill opacity=0.55] (4.3,0.33) rectangle (6.16,-1.53); \draw[candc,densely dashed,line width=0.8pt] (4.3,0.33) rectangle (6.16,-1.53); \node[anchor=west,font=\footnotesize] at (6.4,-0.5) {forced square};
\end{tikzpicture}\\[6pt]
\begin{tikzpicture}[x=0.38cm,y=0.38cm,baseline=-3pt]
\draw[ink,line width=0.9pt] (0.5,-0.5) circle (0.3); \node[anchor=west,font=\footnotesize] at (1.1,-0.5) {term member};
\draw[-{Stealth[length=3.2pt]},ink,line width=0.8pt] (6.6,-0.5) -- (8,-0.5); \node[anchor=west,font=\footnotesize] at (8.2,-0.5) {link};
\draw[-{Stealth[length=3.2pt]},inksoft,densely dashed,line width=0.6pt] (10.6,-0.5) -- (12,-0.5); \node[anchor=west,font=\footnotesize] at (12.2,-0.5) {blocks};
\end{tikzpicture}
&
\begin{tikzpicture}[x=0.38cm,y=0.38cm,baseline=-3pt]
\fill[bad!25] (0,0) rectangle (1,-1); \draw[bad,line width=1pt] (0.25,-0.25) -- (0.75,-0.75) (0.25,-0.75) -- (0.75,-0.25); \node[anchor=west,font=\footnotesize] at (1.2,-0.5) {uncovered pixel};
\fill[bad] (8.15,-0.15) rectangle (8.85,-0.85); \node[anchor=west,font=\footnotesize] at (9.1,-0.5) {corner overlap};
\end{tikzpicture}\\[6pt]
\begin{tikzpicture}[x=0.38cm,y=0.38cm,baseline=-3pt]
\filldraw[fill=white,draw=ink,line width=0.7pt] (0.5,-0.5) circle (0.13); \node[anchor=west,font=\footnotesize] at (0.9,-0.5) {pixel};
\draw[bad,line width=1pt] (6.5,-0.5) circle (0.4); \node[anchor=west,font=\footnotesize] at (7.1,-0.5) {blocking each other};
\end{tikzpicture}
&
\begin{tikzpicture}[x=0.38cm,y=0.38cm,baseline=-3pt]
\draw[focus,line width=1.1pt] (0,0) rectangle (1,-1); \node[anchor=west,font=\footnotesize] at (1.2,-0.5) {the pixel of a 2$\times$2 block};
\end{tikzpicture}
\end{tabular}
"""

BODY = r"""
\begin{document}
\maketitle
\thispagestyle{empty}

The algorithm describes one situation in three ways: \emph{real space} (the pixels to be covered and the squares placed on them), the \emph{map of squares} (one cell per possible square position, free, chosen or blocked), and the \emph{.conditions algebra} (each free cell's set of terms). This draft puts the three side by side for every notion, from a single condition up to a refutation. The n-ary step is left out.

Every figure and every term below is computed from the code (\code{conditions.initial\_map} and \code{bruteforce.compute\_conditions}) by \code{docs/foundation/examples.py}. Statements are marked \incode{} when the code does this today and \proposed{} when it is a design step still to be made.

%------------------------------------------------------------------
\section*{Three views}

\inreal
The real map is a grid of pixels. A square covers 2$\times$2 pixels. Two squares may overlap along a whole edge (two pixels), which makes a 3$\times$2 or 2$\times$3 tile; they may not overlap in a single corner pixel. The goal is to cover every pixel of the real map.

\onmap
One cell per square position: cell $(r,c)$ is the square on pixels $(r..r{+}1,\ c..c{+}1)$. An $n\times m$ map of squares stands for an $(n{+}1)\times(m{+}1)$ real-space grid (\code{representation.\allowbreak real\_space\_map}). A pixel $(r,c)$ can be covered by exactly four squares, the cells $(r{-}1..r,\ c{-}1..c)$: a \textbf{2$\times$2 block} of cells. In the map figures, pixels are the grid points: a cell covers the four grid points at its corners.

\interms
Terms over cell ids, attached to the cells they can force (section 1).

The two grids are dual: a pixel is a box in real space and a grid point on the map of squares; a square position is a box on the map of squares and a grid point in real space (the centre of its square). Direct neighbours on the map are squares sharing an edge; diagonal neighbours are squares sharing one corner pixel.

@@LEGEND@@

%------------------------------------------------------------------
\section{What are .conditions?}

\begin{figure}[H]\centering
@@PAIR:cond@@
\caption{Pixel $(3,3)$ and the four squares that can cover it, $(2,2),(2,3),(3,2)$ and $y=(3,3)$. Each of the first three gets a blocker, a square that would overlap it in one corner pixel (dashed arrows).}
\end{figure}

\inreal
Pixel $(3,3)$ can be covered by four squares. If three of them can no longer be placed, because each would overlap an already placed square in a corner, then the fourth, $y$, is the only square left for that pixel: it must be placed, or the pixel stays uncovered.

\onmap
The four squares are the 2$\times$2 block of cells around the grid point $(3,3)$. Its three corners other than $y$ are blocked by chosen diagonal neighbours. Each corner gets one such blocker, and the blockers obey the rules a placement must obey anyway: no two are diagonal to each other, none sits in the block, and none is a diagonal neighbour of $y$ (it would block $y$ itself).

\interms
\begin{algebra}
$(3,3).\mathtt{forced\_by} \ni \T{(1,2),\,(3,1),\,(4,3)}$\\
\cmt{read: } $\mathrm{chosen}(1,2)\wedge\mathrm{chosen}(3,1)\wedge\mathrm{chosen}(4,3)\Rightarrow\mathrm{chosen}(3,3)$
\end{algebra}
\code{y.forced\_by} is a set of \textbf{terms}. A term is a set of member ids; when all members are chosen, $y$ must be chosen. Logically each term is a Horn clause with only positive literals $\mathrm{chosen}(\cdot)$. In the vacuum every interior cell has \textbf{@@n_terms@@ terms}: four blocks around it, every admissible choice of blockers, a triple serving two blocks counted once. Terms with an off-board member are dropped.

A term names the \textbf{blockers}, never the corners, and not the pixel. Which corner a member blocks, and which pixel the term protects, is not stored.

%------------------------------------------------------------------
\section{Placing (choosing) a cell}

\begin{figure}[H]\centering
@@PAIR:place@@
\caption{$p=(4,4)$ chosen on a 9$\times$9 vacuum board. Its square covers four pixels; the four squares that would overlap it in a corner are forbidden.}
\end{figure}

\inreal
A square is placed on pixels $(4..5,\ 4..5)$. A square sharing an edge with it may still be placed (the four direct neighbours). A square sharing only a corner pixel may not: the four diagonal positions are now forbidden.

\onmap
$p$ is chosen; its four diagonal neighbours are blocked (section 3).

\interms
\begin{algebra}
$(2,5):\ \T{(1,3),\,(2,3),\,(4,4)} \;\longrightarrow\; \T{(1,3),\,(2,3)}$\\
\cmt{a member that is chosen drops out; the term survives, one shorter}
\end{algebra}
Wherever $p$ is a member, it drops out. On this board \textbf{@@with_p@@ terms} contain $(4,4)$; after the choice all of them are pairs. Chosen means \textbf{member satisfied}. $p$'s own terms are cleared. A term that loses its last member is true: its cell is forced (section 5). \incode{} \code{compute\_conditions}.

%------------------------------------------------------------------
\section{The four blocked cells of a placed cell}

\begin{figure}[H]\centering
@@PAIR:blocked@@
\caption{After $p=(4,4)$: $q=(3,3)$ is one of its four blocked cells. The vacuum term $\T{(0,0),(1,0),(3,3)}$ of $v=(1,2)$ needed $q$ chosen. It is gone.}
\end{figure}

\inreal
A forbidden position is a square that would overlap a placed square in exactly one corner pixel. It can never be placed while $p$ stays, and placements are not undone. Its pixels can still be covered by other squares; only this one square is gone.

\onmap
$q$ is blocked, for good.

\interms
\begin{algebra}
$(1,2):\ \T{(0,0),\,(1,0),\,(3,3)} \;\longrightarrow\;$ {\color{bad}dropped}\\
\cmt{a member that is blocked can never be chosen: the term can never become true}
\end{algebra}
Wherever a blocked cell is a member, the term is \textbf{dead} and dropped: on this board \textbf{@@with_diag@@ terms} have one of $p$'s four diagonals as a member. The blocked cells' own terms are cleared as well (@@own@@ terms, together with $p$'s). Blocked means \textbf{member impossible}. Chosen and blocked are the two ways a member leaves a term: chosen, and the term shrinks; blocked, and the term dies.

After that, a blocked cell is never named in any term. As a member it has removed terms; as a corner it was never named at all (section 1). So a blocked cell has \textbf{no id in the algebra}, just as a forbidden position leaves no mark in real space: it exists only through what it prevents.

%------------------------------------------------------------------
\section{A blocked 2$\times$2 block, and why it is impossible}

\begin{figure}[H]\centering
@@PAIR:hole@@\\[6pt]
@@PAIR:hole_legal@@
\caption{Top, hypothetical: the pinwheel $(3,1),(1,2),(2,4),(4,3)$ forbids all four squares that could cover pixel $(3,3)$. Bottom, what actually happens: after three of the four, $(3,3)$ is a seat and is placed (section 5), which forbids the fourth, $(2,4)$.}
\end{figure}

\inreal
Four placed squares turn around pixel $(3,3)$ like a pinwheel; each forbids one of the four squares that could cover it. The pixel can never be covered: a hole one pixel in size, the 1$\times$1 defect. The cover can never be completed, so this state must never be reached.

\onmap
All four cells of the block around grid point $(3,3)$ are blocked. Legal play does not walk into it: once three corners are blocked, the fourth is a seat and gets chosen, and that blocks the fourth blocker. The seat rule exists to avoid the hole.

\interms
There is \textbf{no term} for this outcome today. A term always ends in a cell to choose; a hole has no cell. When a forced cell gets blocked, \code{compute\_conditions} clears that cell's terms, including the one that had just become true: the evidence is dropped.
\begin{algebra}
\cmt{defect term of the block around pixel (3,3):}\\
$\T{(3,1),\,(1,2),\,(4,3),\,(2,4)} \;\longrightarrow\; \bot$\\
\cmt{one blocker per corner, no two diagonal to each other}
\end{algebra}
\proposed{} The \textbf{defect term} $\T{m_1,m_2,m_3,m_4}\to\bot$ describes the hole: when all four members are chosen, the state is impossible. In the vacuum each block has \textbf{@@defects@@} of them. It belongs to the pixel, not to a cell. It is the other half of a seat term: if $\T{m_1,m_2,m_3}\to y$ holds and $m_4$ blocks $y$, then $\T{m_1,m_2,m_3,m_4}\to\bot$.

%------------------------------------------------------------------
\section{Seat rule and forcing, versus collapse and links}

\begin{figure}[H]\centering
@@SEATS@@
\caption{One condition of $y=(3,3)$ collapsing, map of squares above, real space below. In the third frame a second term of $y$ gives the link $(4,1)\to y$ as well.}
\end{figure}

\inreal
A pixel with only one square left that can cover it: that square must be placed. Before that, the pixel has two, three or four squares left; each placement nearby can take one away.

\onmap
\textbf{Seat rule:} a block with three corners blocked and one free: the free cell must be chosen. It acts on the present state, when the third corner gets blocked.

\interms
\begin{center}\small
\begin{tabular}{@{}lll@{}}
\toprule
size & name & meaning\\
\midrule
3 & vacuum term & three placements leave pixel $(3,3)$ to $y$ alone\\
2 & pair & two placements do\\
1 & \textbf{link} $a\to y$ & placing $a$ does: $a$ forces $y$\\
0 & forced & the pixel has only $y$ left: the seat rule\\
\bottomrule
\end{tabular}
\end{center}
A link is a term collapsed to one member: the seat one placement in advance, the pixel one square away from depending on $y$ alone. It is the single-member case of the old pipeline's \code{forced\_by1}. \incode{}

%------------------------------------------------------------------
\section{Paths and aliasing}

\begin{figure}[H]\centering
@@PAIR:path@@\\[6pt]
@@PAIR:path_seat@@
\caption{Top: placed $(2,7),(5,7),(8,6)$; the links leaving $Z=(5,4)$: $Z\to(3,5)$, $Z\to(7,6)$, and $(7,6)\rightleftarrows(7,8)$. Bottom: why $Z\to(3,5)$: pixel $(4,6)$ can be covered by $(3,5),(3,6),(4,5),(4,6)$; $(2,7)$ forbids $(3,6)$, $(5,7)$ forbids $(4,6)$, and $Z$ would forbid $(4,5)$.}
\end{figure}

\inreal
Placing $Z$ leaves pixel $(4,6)$ with one square, $(3,5)$, and another pixel with one square, $(7,6)$; placing $(7,6)$ leaves a pixel to $(7,8)$ alone, and the other way round. These squares come with $Z$: they are placed whenever $Z$ is.

\onmap
A \textbf{path} is a set of cells connected by links.

\interms
\begin{figure}[H]\centering
@@FIG:path_graph@@
\caption{The links as a graph, by distance from $Z$.}
\end{figure}
The \textbf{aliases} of $Z$ are $Z$ and every cell reachable from $Z$ over links; whenever $Z$ is chosen, so is every alias. Here: $\{(5,4),$ $(3,5),$ $(7,6),$ $(7,8)\}$. Aliasing is one-way: $(3,5)$ chosen does not force $Z$. A mutual link, like $(7,6)\rightleftarrows(7,8)$, makes two cells equivalent. A path can fan out and contain cycles.

%------------------------------------------------------------------
\section{Candidate placement and its consequence}

\begin{figure}[H]\centering
@@PAIR:cand_after@@
\caption{$Z=(5,4)$ placed and settled: $Z$ and its forced squares are placed, and @@n_newly_blocked@@ more positions are forbidden (red).}
\end{figure}

\inreal
The picture after placing $Z$: $Z$ and the squares that come with it, and around them the positions that would now overlap one of them in a corner.

\onmap
A \textbf{candidate} is a free cell considered as a decision; in the pyramid, a free cell of a placement tile, one decision per tile. Its consequence: $Z$ and all its aliases are chosen, and their diagonal neighbours are blocked. Here, settling after choosing $Z$ places exactly the aliases $(3,5),(7,6),(7,8)$, nothing more.

\interms
Two lists: the alias set (members that drop out of terms) and the ring of cells they block (members whose terms die). The map's links change: @@n_links_before@@ before, @@n_links_after@@ after; the new ones are the candidate's consequences for others. In general settling can force more than the aliases (two aliases completing a pair term together); that is the n-ary step, outside this document.

%------------------------------------------------------------------
\section{Blocked pairs}

\begin{figure}[H]\centering
@@PAIR:pair@@\\[6pt]
@@PAIR:pair_defect@@
\caption{Top: placed $(4,5),(7,5),(8,7)$. $Z_1=(4,2)$ forces $(6,3)$; $Z_2=(7,2)$ forces $(5,3)$. Each forced square would overlap the other candidate in a corner (red). Bottom: pixel $(6,4)$ can be covered by $(5,3),(5,4),(6,3),(6,4)$; $(4,5)$ and $(7,5)$ forbid two of them, $Z_1$ forbids $(5,3)$ and $Z_2$ forbids $(6,3)$.}
\end{figure}

\inreal
Pixel $(6,4)$ has two squares left, $(5,3)$ and $(6,3)$. $Z_1$ takes away $(5,3)$, so $(6,3)$ must cover the pixel; $Z_2$ takes away $(6,3)$, so $(5,3)$ must. Each candidate alone is fine; with both, the pixel is a hole.

\onmap
$Z_1$ and $Z_2$ are a \textbf{blocked pair}: like two diagonal neighbours, but at a distance.

\interms
No .conditions term says this today. The pair is recorded in the tiles' \code{.blocked} lists as $(Z_1,Z_2)$. \incode{} \code{Base.update\_blocked}.
\begin{algebra}
\cmt{defect term of pixel (6,4):}\\
$\T{(4,2),\,(4,5),\,(7,5),\,(7,2)} \;\longrightarrow\; \bot$\\
\cmt{(4,5), (7,5) chosen: they drop out}\\
$\T{(4,2),\,(7,2)} = \T{Z_1,Z_2} \;\longrightarrow\; \bot$
\end{algebra}
\proposed{} The blocked pair is that defect term reduced to two members, both candidates: $\neg(\mathrm{chosen}(Z_1)\wedge\mathrm{chosen}(Z_2))$.

%------------------------------------------------------------------
\section{Refutation}

\begin{figure}[H]\centering
@@PAIR:refute@@\\[6pt]
@@PAIR:refute_defect@@
\caption{Top: placed $(2,4),(2,7),(5,2)$. $Z=(5,5)$ forces $(3,4)$ and $(4,5)$, whose squares would overlap in pixel $(4,5)$ (red). Dotted: what the links go on to derive, including $(4,4)$ and $(4,6)$, the squares $Z$ itself forbids. Bottom: pixel $(4,6)$: $(2,4)$ and $(2,7)$ forbid two of its squares, $Z$ forbids $(4,6)$, and $(3,4)$, forced by $Z$, forbids $(4,5)$: the hole.}
\end{figure}

\inreal
Placing $Z$ leaves pixel $(4,4)$ to $(3,4)$ alone and pixel $(4,6)$ to $(4,5)$ alone. But the squares $(3,4)$ and $(4,5)$ would overlap in a corner: whichever is placed, the other's pixel becomes a hole. $Z$ can never be placed. Everything the links derive past this point assumes both squares placed, and is worthless. \incode{} chains stop at their first contradiction (\code{Base.\allowbreak chain\_until\_contradiction}, and the n-ary step).

\onmap
$Z$ forces two cells that block each other: $Z$ is \textbf{refuted}.

\interms
\begin{algebra}
$\T{(2,4),\,(2,7),\,(5,5),\,(3,4)} \;\longrightarrow\; \bot$\\
\cmt{(2,4), (2,7) chosen: they drop out}\\
$\T{(5,5),\,(3,4)} \;\longrightarrow\; \bot$\\
\cmt{(3,4) is an alias of $Z=(5,5)$}\\
$\T{Z} \;\longrightarrow\; \bot$: \ $Z$ is refuted
\end{algebra}
\proposed{} A \textbf{refutation} of $Z$ is a defect term all of whose remaining members are aliases of $Z$. Pixel $(4,4)$ gives a second one: $\T{(2,4),(5,2),Z,(4,5)}$.

\textbf{It is permanent.} More placements only shrink and kill terms, and only take squares away from pixels. If $(3,4)$ is later placed from elsewhere, it forbids $(4,5)$, which $Z$ still forces; if one of them is forbidden, $Z$ forces a forbidden square. Either way it is the hole again. A refuted $Z$ stays refuted in every later state.

So a refuted $Z$ is \textbf{blocked}, its square forbidden: a defect term reduced to $\T{Z}$ has exactly the effect a placed square overlapping $Z$ in a corner has. This is the block-explicit rule, implemented as a CPU placement step (see \emph{Block-explicit}, \code{docs/block_explicit}). Blocked cells have two origins:
\begin{center}\small
\begin{tabular}{@{}l>{\raggedright}p{0.27\linewidth}>{\raggedright}p{0.25\linewidth}>{\raggedright\arraybackslash}p{0.2\linewidth}@{}}
\toprule
origin & in real space & on the map of squares & in .conditions\\
\midrule
exclusion & would overlap a placed square in a corner & a chosen diagonal neighbour & primitive rule\\
refutation & placing it leaves a hole & forces two cells that block each other & defect term collapsed to $\T{Z}$\\
\bottomrule
\end{tabular}
\end{center}

%------------------------------------------------------------------
\section*{Side by side}
\begin{center}\footnotesize
\begin{tabular}{@{}>{\raggedright}p{0.15\linewidth}>{\raggedright}p{0.25\linewidth}>{\raggedright}p{0.25\linewidth}>{\raggedright\arraybackslash}p{0.25\linewidth}@{}}
\toprule
notion & in real space & on the map of squares & in .conditions\\
\midrule
cell & a 2$\times$2 square position & a cell, free, chosen or blocked & an id; member of terms, head of its own\\
pixel & a pixel & a grid point; its 2$\times$2 block of cells & not represented; \proposed{} defect terms\\
condition & a pixel and blockers for three of its four squares & a block around $y$ with a blocker per other corner & a term $\T{a,b,c}\to y$\\
chosen & square placed & chosen; diagonal neighbours blocked & member satisfied: drops out\\
blocked & square would overlap a placed one in a corner & blocked & member impossible: term dies; never named\\
hole & an uncovered pixel & a block of four blocked cells & none; \proposed{} defect term $\to\bot$\\
seat & a pixel with one square left & 3 corners blocked, 1 free & a term of size 0\\
link & one placement from such a pixel & one placement from a seat & a term of size 1: $a\to y$\\
path, aliases & squares placed together with $Z$ & cells chosen together with $Z$ & closure of $Z$ over links\\
blocked pair & $Z_1$ and $Z_2$ together leave a hole & .blocked entry & \proposed{} defect term reduced to $\T{Z_1,Z_2}$\\
refutation & $Z$ alone leaves a hole & $Z$ forces two cells blocking each other & \proposed{} defect term reduced to $\T{Z}$: $Z$ blocked\\
\bottomrule
\end{tabular}
\end{center}

\section*{Open questions}
\begin{enumerate}[leftmargin=*,itemsep=0.3em]
\item Where defect terms live (per pixel), and how \code{compute\_conditions} reduces them: the same rules as for conditions, with $\bot$ in place of a cell.
\item Pixels outside the real map need no cover, so they get no defect terms. The margin's half- and quarter-cells need the same care as in \code{Base.restrict\_to\_real\_map}.
\item Blocked pairs: whether a defect term reduced to two candidates should be stored as a term or stay a \code{.blocked} entry.
\end{enumerate}

\end{document}
"""


def pair(f, S=None, P=None):
    n = f["cols"][1] - f["cols"][0] + 1
    S = S or min(0.4, 3.6 / n)              # both maps of a pair fit the text width
    P = P or min(0.36, 3.3 / (n + 1))
    return (r"\begin{tabular}{@{}c@{\hspace{0.9cm}}c@{}}" + "\n" + tikz_map(f, S) + "\n&\n" + tikz_real(f, P)
            + r"\\[2pt]" + "\n" + r"\figlabel{map of squares} & \figlabel{real space}" + "\n" + r"\end{tabular}")


def seats(frames):
    terms = [r"$\T{(1,2),(3,1),(4,3)}\to y$", r"$\T{(3,1),(4,3)}\to y$", r"$\T{(4,3)}\to y$", r"$\T{\,}\to y$: forced"]
    notes = ["vacuum: a triple", "(1,2) placed: a pair", "(3,1) placed: a link", "(4,3) placed: a seat"]
    row = lambda cells: " & ".join(cells) + r"\\"
    return "\n".join([
        r"\begin{tabular}{@{}cccc@{}}",
        row([tikz_map(f, 0.29) for f in frames]) + "[4pt]",
        row([r"\footnotesize " + t for t in terms]),
        row([r"\footnotesize " + n for n in notes]) + "[6pt]",
        row([tikz_real(f, 0.26) for f in frames]),
        r"\end{tabular}"])


def main():
    F, facts = build()
    body = BODY.replace("@@LEGEND@@", LEGEND).replace("@@SEATS@@", seats(F["seat"]))
    body = body.replace("@@FIG:path_graph@@", tikz_graph(F["path_graph"]))
    for name, f in F.items():
        if name not in ("seat", "path_graph"):
            body = body.replace(f"@@PAIR:{name}@@", pair(f))
    for k, v in facts.items():
        body = body.replace(f"@@{k}@@", str(v))
    assert "@@" not in body, body[body.index("@@") - 40: body.index("@@") + 40]
    path = os.path.join(HERE, "foundation.tex")
    open(path, "w", encoding="utf-8").write(PREAMBLE + TITLE + body)
    print("written", path)


if __name__ == "__main__":
    main()
