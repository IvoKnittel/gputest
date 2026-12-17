"""TikZ renderers for the foundation and block-explicit documents: tikz_map
(the map of squares), tikz_graph (a link graph), tikz_real (real space)."""


def fmt(x):
    return f"{x:.3f}".rstrip("0").rstrip(".")


def label_tex(s):
    return {"Z₁": "$Z_1$", "Z₂": "$Z_2$"}.get(s, f"${s}$" if len(s) == 1 else s)


def tikz_map(f, S=0.42):
    r0, r1 = f["rows"]
    c0, c1 = f["cols"]
    nr, nc = r1 - r0 + 1, c1 - c0 + 1
    out = [rf"\begin{{tikzpicture}}[x={S}cm,y={S}cm,baseline=(current bounding box.north)]"]
    X = lambda c: c - c0
    Y = lambda r: -(r - r0)
    cen = lambda p: (X(p[1]) + 0.5, Y(p[0]) - 0.5)
    add = out.append
    for c in range(c0, c1 + 1):
        add(rf"\node[font=\tiny,text=inksoft] at ({fmt(X(c) + 0.5)},0.45) {{{c}}};")
    for r in range(r0, r1 + 1):
        add(rf"\node[font=\tiny,text=inksoft,anchor=east] at (-0.1,{fmt(Y(r) - 0.5)}) {{{r}}};")
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            s, cls = f["st"][r][c], f["cells"].get(f"{r},{c}", [])
            x, y = X(c), Y(r)
            box = f"({x},{y}) rectangle ({x + 1},{y - 1})"
            fill = None
            if s == 1:
                fill = "candc" if "alias" in cls else "chosen"
            elif s == 0:
                for k, col in (("alias", "candtint"), ("alias2", "cand2tint"), ("focus", "focustint"), ("head", "focustint")):
                    if k in cls:
                        fill = col
            if s == 2:
                add(rf"\fill[blockedc] {box};")
                add(rf"\fill[pattern=north east lines,pattern color=hatch] {box};")
            elif fill:
                add(rf"\fill[{fill}] {box};")
    add(rf"\draw[gridc,line width=0.3pt,step=1] (0,{-nr}) grid ({nc},0);")
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            cls = f["cells"].get(f"{r},{c}", [])
            x, y = X(c), Y(r)
            cx, cy = x + 0.5, y - 0.5
            if "faded" in cls:
                add(rf"\draw[inksoft,dashed,line width=0.5pt] ({x + 0.12},{y - 0.12}) rectangle ({x + 0.88},{y - 0.88});")
            if "newblocked" in cls:
                add(rf"\draw[bad,line width=0.7pt] ({x + 0.06},{y - 0.06}) rectangle ({x + 0.94},{y - 0.94});")
            if "ghost" in cls:
                add(rf"\draw[ink,densely dashed,line width=0.6pt] ({x + 0.12},{y - 0.12}) rectangle ({x + 0.88},{y - 0.88});")
            if "member" in cls:
                add(rf"\draw[ink,line width=0.9pt] ({cx},{cy}) circle (0.3);")
            if "corner" in cls:
                add(rf"\draw[focus,line width=0.8pt] ({x + 0.09},{y - 0.09}) rectangle ({x + 0.91},{y - 0.91});")
    for r, c, kind in f["blocks"]:
        col = {"dead": "bad", "seat": "focus"}.get(kind, "inksoft")
        dash = ",densely dashed" if kind == "plain" else ""
        add(rf"\draw[{col},line width=0.9pt,rounded corners=1.5pt{dash}] ({X(c) - 0.1},{Y(r) + 0.1}) rectangle ({X(c) + 2.1},{Y(r) - 2.1});")
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            cls = f["cells"].get(f"{r},{c}", [])
            x, y = X(c), Y(r)
            for k, col in (("cand", "candc"), ("cand2", "cand2c")):
                if k in cls:
                    add(rf"\draw[{col},line width=1.4pt] ({x + 0.07},{y - 0.07}) rectangle ({x + 0.93},{y - 0.93});")
            if "focus" in cls and f["st"][r][c] == 1:
                add(rf"\draw[focus,line width=1.4pt] ({x + 0.07},{y - 0.07}) rectangle ({x + 0.93},{y - 0.93});")
    for r, c, kind in f["pixels"]:
        x, y = X(c), Y(r)
        if kind == "dead":
            add(rf"\filldraw[fill=white,draw=bad,line width=0.9pt] ({x},{y}) circle (0.26);")
            add(rf"\draw[bad,line width=1pt] ({x - 0.17},{y + 0.17}) -- ({x + 0.17},{y - 0.17}) ({x - 0.17},{y - 0.17}) -- ({x + 0.17},{y + 0.17});")
        elif kind == "focus":
            add(rf"\filldraw[fill=white,draw=focus,line width=1.1pt] ({x},{y}) circle (0.17);")
        else:
            add(rf"\filldraw[fill=white,draw=ink,line width=0.7pt] ({x},{y}) circle (0.13);")
    pairs = {(tuple(a), tuple(b)) for a, b, _k in f["arrows"]}
    for a, b, kind in f["arrows"]:
        a, b = tuple(a), tuple(b)
        style = {"blocks": "inksoft,densely dashed,line width=0.6pt",
                 "blocks-z": "candc,densely dashed,line width=0.8pt",
                 "blocks-z2": "cand2c,densely dashed,line width=0.8pt",
                 "link-faded": "gridc,line width=0.7pt"}.get(kind, "ink,line width=0.8pt")
        bend = ",bend left=14" if (b, a) in pairs else ""
        (x1, y1), (x2, y2) = cen(a), cen(b)
        add(rf"\draw[-{{Stealth[length=3.2pt]}},{style},shorten <={fmt(0.28 * S)}cm,shorten >={fmt(0.34 * S)}cm] "
            rf"({x1},{y1}) to[{bend.lstrip(',') or 'out=0,in=180,relative'}] ({x2},{y2});"
            if bend else
            rf"\draw[-{{Stealth[length=3.2pt]}},{style},shorten <={fmt(0.28 * S)}cm,shorten >={fmt(0.34 * S)}cm] "
            rf"({x1},{y1}) -- ({x2},{y2});")
    for p, q in f["rings"]:
        (x1, y1), (x2, y2) = cen(tuple(p)), cen(tuple(q))
        add(rf"\draw[bad,line width=1pt] ({x1},{y1}) -- ({x2},{y2}) ({x1},{y1}) circle (0.4) ({x2},{y2}) circle (0.4);")
    for k, text in f["labels"].items():
        r, c = map(int, k.split(","))
        col = "white" if f["st"][r][c] == 1 else "ink"
        add(rf"\node[font=\scriptsize\bfseries,text={col}] at ({X(c) + 0.5},{Y(r) - 0.5}) {{{label_tex(text)}}};")
    add(r"\end{tikzpicture}")
    return "\n".join(out)


def tikz_graph(g):
    layers = {}
    for n in g["nodes"]:
        layers.setdefault(n["layer"], []).append(n)
    pos = {}
    for l, ns in layers.items():
        for i, n in enumerate(ns):
            pos[n["id"]] = (l * 2.3, -(i - (len(ns) - 1) / 2) * 1.0)
    out = [r"\begin{tikzpicture}"]
    for n in g["nodes"]:
        x, y = pos[n["id"]]
        style = "draw=candc,line width=1.2pt,fill=white" if n["cand"] else "draw=gridc,fill=candtint"
        out.append(rf"\node[{style},rounded corners=6pt,minimum width=1.4cm,minimum height=0.55cm,font=\small\ttfamily] "
                   rf"(n{n['id'].replace(',', '_')}) at ({fmt(x)},{fmt(y)}) {{{n['label']}}};")
    edges = {(a, b) for a, b in g["edges"]}
    for a, b in g["edges"]:
        bend = "[bend left=18]" if (b, a) in edges else ""
        out.append(rf"\draw[-{{Stealth[length=4pt]}},ink,line width=0.8pt] (n{a.replace(',', '_')}) to{bend} (n{b.replace(',', '_')});")
    out.append(r"\end{tikzpicture}")
    return "\n".join(out)


def tikz_real(f, P=0.38):
    """The same figure data as tikz_map, drawn in real space (2026-11-18):
    pixels are boxes, a cell (r, c) of the map of squares is the 2x2 square
    on pixels (r..r+1, c..c+1), drawn around its centre - the grid point
    (r+1, c+1) between pixels. Placed squares are filled (overlaps of direct
    neighbours show darker), forbidden (blocked) positions are a small cross
    at their centre, forced and candidate squares are outlined, a 2x2 block
    of cells is its one pixel, and two squares blocking each other overlap
    in one pixel, drawn red."""
    r0, r1 = f["rows"]
    c0, c1 = f["cols"]
    nr, nc = r1 - r0 + 2, c1 - c0 + 2           # pixel rows / cols shown
    rows, cols = len(f["st"]), len(f["st"][0])
    X = lambda c: c - c0
    Y = lambda r: -(r - r0)
    out = [rf"\begin{{tikzpicture}}[x={P}cm,y={P}cm,baseline=(current bounding box.north)]"]
    add = out.append
    for c in range(c0, c1 + 2):
        add(rf"\node[font=\tiny,text=inksoft] at ({fmt(X(c) + 0.5)},0.45) {{{c}}};")
    for r in range(r0, r1 + 2):
        add(rf"\node[font=\tiny,text=inksoft,anchor=east] at (-0.1,{fmt(Y(r) - 0.5)}) {{{r}}};")
    add(r"\begin{scope}")
    add(rf"\clip (0,{-nr}) rectangle ({nc},0);")
    sq = lambda r, c, d=0: f"({fmt(X(c) + d)},{fmt(Y(r) - d)}) rectangle ({fmt(X(c) + 2 - d)},{fmt(Y(r) - 2 + d)})"
    cells = [(r, c) for r in range(max(0, r0 - 1), min(rows, r1 + 1)) for c in range(max(0, c0 - 1), min(cols, c1 + 1))]
    cls_of = lambda p: f["cells"].get(f"{p[0]},{p[1]}", [])
    # pixels of 2x2 blocks and dead pixels (underneath)
    dead = {(r, c) for r, c, k in f["pixels"] if k == "dead"} | {(p + 1, q + 1) for p, q, k in f["blocks"] if k == "dead"}
    for r, c in dead:
        add(rf"\fill[bad!25] ({X(c)},{Y(r)}) rectangle ({X(c) + 1},{Y(r) - 1});")
    # placed squares
    for p in cells:
        if f["st"][p[0]][p[1]] == 1:
            col = "candc" if "alias" in cls_of(p) else "chosen"
            add(rf"\fill[{col},fill opacity=0.32] {sq(*p)};")
    add(rf"\draw[gridc,line width=0.3pt,step=1] (0,{-nr}) grid ({nc},0);")
    for p in cells:
        cls, s = cls_of(p), f["st"][p[0]][p[1]]
        if s == 1:
            col = "candc" if "alias" in cls else "chosen"
            add(rf"\draw[{col},line width=0.9pt] {sq(*p, 0.07)};")
        if s == 0 and "alias" in cls:
            add(rf"\fill[candtint,fill opacity=0.55] {sq(*p, 0.07)};")
            add(rf"\draw[candc,densely dashed,line width=0.8pt] {sq(*p, 0.07)};")
        if s == 0 and "alias2" in cls:
            add(rf"\fill[cand2tint,fill opacity=0.55] {sq(*p, 0.07)};")
            add(rf"\draw[cand2c,densely dashed,line width=0.8pt] {sq(*p, 0.07)};")
        if s == 0 and ("focus" in cls or "head" in cls):
            add(rf"\fill[focustint,fill opacity=0.5] {sq(*p, 0.07)};")
            add(rf"\draw[focus,densely dashed,line width=0.9pt] {sq(*p, 0.07)};")
        if "faded" in cls:
            add(rf"\draw[inksoft,densely dotted,line width=0.6pt] {sq(*p, 0.15)};")
        if "ghost" in cls:
            add(rf"\draw[ink,densely dashed,line width=0.6pt] {sq(*p, 0.15)};")
        if "corner" in cls:
            add(rf"\draw[focus,densely dotted,line width=0.6pt] {sq(*p, 0.2)};")
        cx, cy = X(p[1]) + 1, Y(p[0]) - 1
        if s == 2:
            col, w, k = ("bad", 0.9, 0.2) if "newblocked" in cls else ("hatch", 0.6, 0.13)
            add(rf"\draw[{col},line width={w}pt] ({fmt(cx - k)},{fmt(cy + k)}) -- ({fmt(cx + k)},{fmt(cy - k)}) "
                rf"({fmt(cx - k)},{fmt(cy - k)}) -- ({fmt(cx + k)},{fmt(cy + k)});")
        if "member" in cls:
            add(rf"\draw[ink,line width=0.9pt] ({cx},{cy}) circle (0.3);")
    for p in cells:
        cls = cls_of(p)
        for k, col in (("cand", "candc"), ("cand2", "cand2c")):
            if k in cls:
                add(rf"\draw[{col},line width=1.5pt] {sq(*p, 0.04)};")
        if "focus" in cls and f["st"][p[0]][p[1]] == 1:
            add(rf"\draw[focus,line width=1.5pt] {sq(*p, 0.04)};")
    # 2x2 blocks: their pixel
    for p, q, kind in f["blocks"]:
        col = {"dead": "bad", "seat": "focus"}.get(kind, "inksoft")
        r, c = p + 1, q + 1
        add(rf"\draw[{col},line width=1.1pt] ({X(c)},{Y(r)}) rectangle ({X(c) + 1},{Y(r) - 1});")
    for r, c, kind in f["pixels"]:
        if kind == "focus":
            add(rf"\draw[focus,line width=1.1pt] ({X(c)},{Y(r)}) rectangle ({X(c) + 1},{Y(r) - 1});")
    for r, c in dead:
        x, y = X(c) + 0.5, Y(r) - 0.5
        add(rf"\draw[bad,line width=1pt] ({x - 0.25},{y + 0.25}) -- ({x + 0.25},{y - 0.25}) ({x - 0.25},{y - 0.25}) -- ({x + 0.25},{y + 0.25});")
    # two squares blocking each other: both outlined, their one shared pixel red
    for a, b in f["rings"]:
        for t in (a, b):
            add(rf"\draw[bad,line width=1.1pt] {sq(*t, 0.1)};")
        r, c = max(a[0], b[0]), max(a[1], b[1])
        add(rf"\fill[bad] ({X(c) + 0.15},{Y(r) - 0.15}) rectangle ({X(c) + 0.85},{Y(r) - 0.85});")
    # arrows between square centres
    pairs = {(tuple(a), tuple(b)) for a, b, _k in f["arrows"]}
    for a, b, kind in f["arrows"]:
        a, b = tuple(a), tuple(b)
        style = {"blocks": "inksoft,densely dashed,line width=0.6pt",
                 "blocks-z": "candc,densely dashed,line width=0.8pt",
                 "blocks-z2": "cand2c,densely dashed,line width=0.8pt",
                 "link-faded": "gridc,line width=0.7pt"}.get(kind, "ink,line width=0.8pt")
        x1, y1, x2, y2 = X(a[1]) + 1, Y(a[0]) - 1, X(b[1]) + 1, Y(b[0]) - 1
        path = "to[bend left=14]" if (b, a) in pairs else "--"
        add(rf"\draw[-{{Stealth[length=3.2pt]}},{style},shorten <=0.12cm,shorten >=0.14cm] ({x1},{y1}) {path} ({x2},{y2});")
    add(r"\end{scope}")
    for k, text in f["labels"].items():
        r, c = map(int, k.split(","))
        add(rf"\node[font=\scriptsize\bfseries,text=ink,fill=white,fill opacity=0.8,text opacity=1,inner sep=1pt] "
            rf"at ({X(c) + 1},{Y(r) - 1}) {{{label_tex(text)}}};")
    add(r"\end{tikzpicture}")
    return "\n".join(out)
