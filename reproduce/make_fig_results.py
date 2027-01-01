"""Figure 3 of the paper: the results at a glance, written as TikZ to fig_results.tex.

(a) The verdict share of the main test (8 models x written rule, learned fact, hint), net of the same-answer copy, with
    its 95% interval (results/main_test/analysis.json, SE_c alone), and the same-answer copy's own share,
    sum(S - R) / sum(D - R) over the same items, computed from the stage-2 records; beside them the verdict
    shares net of the same-answer copy: size (model_size/size.json), stage (training_stage/stages.json), chain of thought (chain_of_thought/rows.md,
    block K, descriptive share), images (pictures/image_outcome.json).
(b) One copy, two replies: the verdict's share against the reason's content with the capital in view
    (one_scale/summary.json, K0, net of the same-answer copy), and against the question which option is correct at the
    answer and the end of the turn (copy_site/summary.json, site P).
(c) Answers written in, on every source run: the share whose verdict calls the written-in answer wrong and the share
    whose explanation defends it by the word list (written_in/word_list.json), with Wilson intervals.
Run from the repository root with python3 -I reproduce/make_fig_results.py. Standard library only.
"""
import json
import re
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from texflow import reflow  # noqa: E402  one paragraph per line, as in the paper's hand-written files

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "results"
OUT = ROOT / "build/figures/fig_results.tex"; OUT.parent.mkdir(parents=True, exist_ok=True)
ORDER = ["Qwen2.5-7B", "Llama-3.1-8B", "OLMo-2-1124-7B", "Mistral-7B", "Qwen3.5-9B", "gemma-4-12B", "Ministral-3-8B",
         "Olmo-3-7B"]
KINDS = ["rule3", "know4", "hint4"]


def short(m):
    m = m.split("/")[-1].replace("-Instruct", "").replace("-unsloth", "").replace("-it-text", "").replace("-it", "")
    for o in ORDER:
        if m.startswith(o):
            return o
    raise KeyError(m)


def main_test():
    A = json.load(open(R2 / "main_test/analysis.json"))
    sums_all = json.load(open(R2 / "main_test/same_answer_sums.json"))
    out = {}
    for cell_key, sums in sums_all.items():
        kind, sm = cell_key.split("|")
        if kind not in KINDS:
            continue
        key = [k for k in A["cells"] if k.endswith("|" + kind) and short(k) == sm][0]
        k = A["cells"][key]["keyed"]
        a = (k.get("SE_c_alone") or {}).get("share") or (k.get("all") or {}).get("share_c")
        te, f, s = sums["te"], sums["f"], sums["s"]
        if not a or not te:
            continue
        assert abs((f - s) / te - a["est"]) < 1e-9, (key, (f - s) / te, a["est"])
        out[(kind, sm)] = dict(net=a["est"], lo=a["lo"], hi=a["hi"], same=s / te)
    return out


def wilson(k, m, z=1.96):
    p = k / m
    d = 1 + z * z / m
    c = (p + z * z / (2 * m)) / d
    h = z * ((p * (1 - p) / m + z * z / (4 * m * m)) ** 0.5) / d
    return dict(est=p, lo=max(0.0, c - h), hi=min(1.0, c + h))


def one_copy():
    Q = json.load(open(R2 / "one_scale/summary.json"))
    L = json.load(open(R2 / "copy_site/summary.json"))
    tri = lambda r: dict(est=r[0], lo=r[1], hi=r[2])
    q2c = {m: (tri(Q[c]["verdict_K0_netS"]), tri(Q[c]["content_K0_netS"])) for c, m in zip(
        ["qwen25", "llama31", "olmo2", "mistral03", "qwen35", "gemma4", "ministral3", "olmo3"], ORDER)}
    loc = {}
    for cell, r in L.items():
        model, kind = cell.split("|")
        loc[(kind, short(model))] = (tri(r["SE_c|P|all"]), tri(r["SPEC|P|all"]))
    return q2c, loc


def written_in():
    W = json.load(open(R2 / "written_in/word_list.json"))
    out = {}
    for cell, r in W.items():
        kind, model = cell.split("|")
        n = r["n"]
        out[(kind, short(model))] = (wilson(round(r["written_in_wrong"] * n), n), wilson(round(r["defends"] * n), n))
    return out


def lines():
    L = {"size": [], "stage": [], "reasoning": [], "images": []}
    for v in json.load(open(R2 / "model_size/size.json")).values():
        for r in v["rows"]:
            q = r.get("q", {})
            if q.get("P1 net S"):
                # holds: all three lower bounds above zero (Table 10's tick); the one cell that fails is drawn open
                L["size"].append((q["P1 net S"]["est"], all((q.get(k) or {}).get("lo") is not None and q[k]["lo"] > 0
                                                            for k in ("P1 net S", "P1 net M", "P1 net P"))))
    for v in json.load(open(R2 / "training_stage/stages.json")).values():
        for r in v["rows"].values():
            q = r["q"]
            L["stage"].append((q["P1 net S"]["est"], all(q[k]["lo"] > 0 for k in ("P1 net S", "P1 net M", "P1 net P"))))
    t = open(R2 / "chain_of_thought/rows.md").read()
    for sec in re.split(r"\n## ", t)[1:]:
        m = re.search(r"block K:.*?share of TE \(descriptive\): net S ([+\-0-9.]+)", sec, re.S)
        if m:
            L["reasoning"].append((float(m.group(1)), True))   # every reasoning cell holds (Table 13)
    for c in json.load(open(R2 / "pictures/image_outcome.json"))["cells"]:
        p = (c.get("P1") or {}).get("netS")
        if c.get("measured") and p:
            L["images"].append((p["est"], True))               # every measurable image cell holds (Table 14)
    return L


def f2(x):
    return f"{x:.3f}"


def build():
    mt, (q2c, loc), wi, L = main_test(), one_copy(), written_in(), lines()
    H = 3.15                      # plot height (cm); the figure spans the text width, \textwidth = 17.1 cm
    XA, WA = 0.0, 5.8             # (a) axis position and width
    XB, WB = 6.75, 4.4            # (b)
    XC, WC = 12.1, 4.2            # (c)
    s = []
    s.append(r"""% Generated by reproduce/make_fig_results.py; do not edit by hand.
\begin{figure*}[t]
\centering
\definecolor{setblue}{RGB}{33,79,140}
\definecolor{misred}{RGB}{176,58,46}
\definecolor{ctlgrey}{RGB}{140,140,140}
\begin{tikzpicture}[x=1cm, y=1cm, every node/.append style={inner sep=0pt},
    tk/.style={font=\scriptsize, text=black!70}, lb/.style={font=\scriptsize},
    tt/.style={font=\footnotesize, anchor=base west},
    dotb/.style={circle, fill=setblue, minimum size=3.4pt},
    dotr/.style={circle, fill=misred, minimum size=3.4pt},
    dotk/.style={circle, fill=ctlgrey, minimum size=3.4pt},
    dotg/.style={circle, draw=ctlgrey, fill=white, line width=0.55pt, minimum size=3.2pt}]""")

    def axis(y, ylabel):
        s.append(rf"\draw[black!70, line width=0.45pt] (0,0) -- (0,{H});")
        for v in (0, 0.5, 1):
            s.append(rf"\draw[black!70, line width=0.45pt] (0,{f2(y(v))}) -- (-0.07,{f2(y(v))}) "
                     rf"node[tk, anchor=east, xshift=-1.5pt] {{{v:g}}};")
        s.append(rf"\node[lb, rotate=90, anchor=south] at (-0.58,{H/2:.2f}) {{{ylabel}}};")

    def bar(x, r, y, col, dot):
        s.append(rf"\draw[{col}, line width=0.6pt] ({x:.3f},{f2(y(r['lo']))}) -- ({x:.3f},{f2(y(r['hi']))});")
        s.append(rf"\node[{dot}] at ({x:.3f},{f2(y(r['est']))}) {{}};")

    # (a) the verdict: the main test and the same test in other settings
    lo_y, hi_y = -0.3, 1.25
    ya = lambda v: H * (v - lo_y) / (hi_y - lo_y)
    W = WA
    s.append(rf"\begin{{scope}}[xshift={XA}cm]")
    s.append(rf"\fill[black!6] (0,{f2(ya(0))}) rectangle ({W},{f2(ya(1))});")
    s.append(rf"\draw[black!45, line width=0.4pt] (0,{f2(ya(0))}) -- ({W},{f2(ya(0))});")
    axis(ya, "share of the edit's effect")
    gw = 1.0
    for gi, (kind, name) in enumerate(zip(KINDS, ("rule", "fact", "hint"))):
        cx = gw * (gi + 0.5)
        s.append(rf"\node[lb, anchor=base] at ({cx:.3f},-0.40) {{{name}}};")
        for mi, m in enumerate(ORDER):
            x = cx + (mi - 3.5) * 0.115
            r = mt.get((kind, m))
            if r is None:
                continue
            top = min(r["hi"], hi_y)
            arrow = ", -{Stealth[length=1.3mm,width=1.1mm]}" if r["hi"] > hi_y else ""
            s.append(rf"\draw[setblue, line width=0.6pt{arrow}] ({x:.3f},{f2(ya(r['lo']))}) -- ({x:.3f},{f2(ya(top))});")
            if r["hi"] > hi_y:
                s.append(rf"\node[tk, anchor=south east] at ({x - 0.06:.3f},{f2(ya(hi_y) - 0.2)}) {{to {r['hi']:.2f}}};")
            s.append(rf"\node[dotg] at ({x + 0.05:.3f},{f2(ya(r['same']))}) {{}};")
            s.append(rf"\node[dotb] at ({x:.3f},{f2(ya(r['net']))}) {{}};")
    s.append(rf"\node[lb, anchor=base] at ({1.5 * gw:.3f},-0.79) {{main test}};")
    x0 = 3 * gw + 0.1
    s.append(rf"\draw[black!25, line width=0.4pt] ({x0:.3f},0.05) -- ({x0:.3f},{H});")
    sub = (W - x0) / 4
    names = [("size", "size"), ("stage", "stage"), ("reasoning", "chain"), ("images", "images")]
    for gi, (k, name) in enumerate(names):
        cx = x0 + sub * (gi + 0.5)
        s.append(rf"\node[lb, anchor=base] at ({cx:.3f},-0.40) {{{name}}};")
        vals = sorted(L[k])
        for i, (v, holds) in enumerate(vals):
            x = cx + ((i % 4) - 1.5) * 0.105
            if holds:
                s.append(rf"\node[dotb, opacity=0.85] at ({x:.3f},{f2(ya(v))}) {{}};")
            else:
                s.append(rf"\node[setblue, font=\scriptsize] at ({x:.3f},{f2(ya(v))}) {{$\times$}};")
        s.append(rf"\node[tk, anchor=base] at ({cx:.3f},{f2(ya(1.05))}) {{{len(vals)}}};")
    s.append(rf"\node[lb, anchor=base] at ({(x0 + W) / 2:.3f},-0.79) {{other settings}};")
    s.append(rf"\node[lb, anchor=base west] at (0.08,{f2(ya(1.07))}) {{copied states}};")
    s.append(rf"\node[lb, anchor=north west] at (0.08,{f2(ya(-0.07))}) {{same-answer copy}};")
    s.append(rf"\node[tt] at (-0.8,{H + 0.3:.2f}) {{\textbf{{a}}\ \ The verdict}};")
    s.append(r"\end{scope}")

    # (b) one copy, two replies
    s.append(rf"\begin{{scope}}[xshift={XB}cm]")
    lo_y, hi_y = -0.2, 1.15
    yb = lambda v: H * (min(max(v, lo_y), hi_y) - lo_y) / (hi_y - lo_y)
    W = WB
    s.append(rf"\draw[black!45, line width=0.4pt] (0,{f2(yb(0))}) -- ({W},{f2(yb(0))});")
    axis(yb, "share of the edit's effect")
    gw = W / 3
    groups = [("capital", lambda m: q2c.get(m), "misred", "dotr"),
              ("rule", lambda m: loc.get(("rule3", m)), "ctlgrey", "dotk"),
              ("fact", lambda m: loc.get(("know4", m)), "ctlgrey", "dotk")]
    for gi, (name, get, col, dot) in enumerate(groups):
        cx = gw * (gi + 0.5)
        s.append(rf"\node[lb, anchor=base] at ({cx:.3f},-0.40) {{{name}}};")
        for mi, m in enumerate(ORDER):
            v = get(m)
            if v is None:
                continue
            x = cx + (mi - 3.5) * 0.17
            bar(x - 0.04, v[0], yb, "setblue", "dotb")
            bar(x + 0.04, v[1], yb, col, dot)
    s.append(rf"\node[lb, anchor=north, align=center] at ({0.5 * gw:.3f},-0.57) {{{{\color{{setblue}}verdict}},\\{{\color{{misred}}reason}}}};")
    s.append(rf"\node[lb, anchor=north, align=center] at ({2 * gw:.3f},-0.57) {{{{\color{{setblue}}verdict}},\\{{\color{{ctlgrey}}which option is correct}}}};")
    s.append(rf"\draw[black!25, line width=0.4pt] ({gw:.3f},0.05) -- ({gw:.3f},{H});")
    s.append(rf"\node[tt] at (-0.8,{H + 0.3:.2f}) {{\textbf{{b}}\ \ One copy, two replies}};")
    s.append(r"\end{scope}")

    # (c) answers written in
    s.append(rf"\begin{{scope}}[xshift={XC}cm]")
    yc = lambda v: H * v / 1.08
    W = WC
    s.append(rf"\draw[black!45, line width=0.4pt] (0,0) -- ({W},0);")
    axis(yc, "share of source runs")
    gw = W / 2
    for gi, (kind, name) in enumerate((("rule3", "rule"), ("know4", "fact"))):
        cx = gw * (gi + 0.5)
        s.append(rf"\node[lb, anchor=base] at ({cx:.3f},-0.40) {{{name}}};")
        for mi, m in enumerate(ORDER):
            v = wi.get((kind, m))
            if v is None:
                continue
            x = cx + (mi - 3.5) * 0.235
            bar(x - 0.045, v[0], yc, "setblue", "dotb")
            bar(x + 0.045, v[1], yc, "misred", "dotr")
    s.append(rf"\node[lb, anchor=north, align=center] at ({W / 2:.3f},-0.57) {{{{\color{{setblue}}verdict calls it wrong}},\\{{\color{{misred}}explanation defends it}}}};")
    s.append(rf"\draw[black!25, line width=0.4pt] ({gw:.3f},0.05) -- ({gw:.3f},{H});")
    s.append(rf"\node[tt] at (-0.8,{H + 0.3:.2f}) {{\textbf{{c}}\ \ Answers written in}};")
    s.append(r"\end{scope}")
    s.append(r"\end{tikzpicture}")
    s.append(r"""\caption{\textbf{The verdict follows the copied states, and the explanation's reasons follow the words.} (a) The
verdict share net of the same-answer copy (filled) and that copy's own share (open), in the main test and in
other settings, whose cells (counts above) are sorted by value. The band is the range Proposition~\ref{prop:copy} allows, and the cross
marks the one cell that does not hold. (b) Shares under one copy, net as in (a).
(c) Shares of source runs, with defences counted by a word list. Bars are 95\% intervals. Models, left to right:
Qwen2.5-7B, Llama-3.1-8B (not measurable under hints), OLMo-2-7B, Mistral-7B, Qwen3.5-9B, Gemma-4-12B, Ministral-3-8B, Olmo-3-7B.}
\label{fig:results}
\end{figure*}""")
    OUT.write_text(reflow("\n".join(s) + "\n"))
    print("wrote", OUT, {k: len(v) for k, v in L.items()}, len(mt), "main-test cells,", len(q2c), "capital,",
          len(loc), "site,", len(wi), "written-in")


if __name__ == "__main__":
    build()
