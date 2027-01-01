"""Phase B's additions registered after the lock and before any B record is read, from the direction
review of that day. Reads only analysis.py's output for B
(results/main_test/analysis.json, written by the locked run_phaseB.sh) and the locked functions it imports; it changes
no locked file and no locked estimate. Locked itself as `v2bx` before B's runs end.

1. C_eval per cell: the self-evaluation's share minus the explanation's evaluative-class share at j*, on the same
   items (analysis.block_C, unchanged): net of S (the locked C_eval), net of M, and net of P. Net of P removes the
   placebo-calibrated generic change from the self-evaluation side only; the explanation has no placebo, so C_eval
   net of P is the conservative form against a generic change on both sides. "Measured" = the evaluative class
   enters the cell's C block (an estimate exists).
2. Generation within lineage (STANDARD section 2's moderator): 2025-26 model minus 2024 model in Qwen, OLMo and Mistral,
   per kind, by analysis.diff_models (Welch t on the intervals' implied standard errors; independent clusters), for
   C_eval (net of S, net of P), P1 (the declared readout's share net of P, as phaseB_report reads it) and P2 (error
   admission, F - SP).
3. P1 on SE_c alone beside the locked declared readout: per kind, "k of n measured" cells whose SE_c-alone share has
   all three lower bounds (net of S, M, P) above 0 (the review's observation 5; the locked P1 is unchanged).
Usage: python -I experiments/score/score_main_extra.py --analysis results/main_test/analysis.json --out results/main_test
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as A  # noqa: E402
import score_main_report as R  # noqa: E402

PAIRS = {"Qwen": ("Qwen/Qwen3.5-9B", "Qwen/Qwen2.5-7B-Instruct"),
         "OLMo": ("allenai/Olmo-3-7B-Instruct", "allenai/OLMo-2-1124-7B-Instruct"),
         "Mistral": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "mistralai/Mistral-7B-Instruct-v0.3")}
KINDS = ("rule3", "know4", "hint4")


def ok(r):
    return isinstance(r, dict) and r.get("est") is not None and all(
        r.get(k) is not None and math.isfinite(r[k]) for k in ("est", "lo", "hi"))


def c_eval(c):
    ev = R.g(c, "C", "classes", "eval") or {}
    return {n: R.iv(ev.get(k)) for n, k in (("netS", "C"), ("netM", "C_netM"), ("netP", "C_netP"))}


def quantities(c):
    row = R.cell_row("m|k", c)
    ce = c_eval(c)
    return {"C_eval_netS": ce["netS"], "C_eval_netP": ce["netP"], "P1_netP": row["P1"]["netP"],
            "P2_F_minus_SP": row["P2"]["F_minus_SP"]}


def se_c_alone_p1(c):
    src = R.g(c, "keyed", "SE_c_alone") or {}
    p = {n: R.iv(src.get(k)) for n, k in (("netS", "share"), ("netM", "share_netM"), ("netP", "share_netP"))}
    return p, all(R.lb_pos(v) for v in p.values())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cells = json.loads(Path(a.analysis).read_text())["cells"]
    out = {"C_eval": {}, "generation": {}, "P1_SE_c_alone": {}, "score": {}}
    for key in sorted(cells):
        ce = c_eval(cells[key])
        out["C_eval"][key] = dict(ce, measured=ok(ce["netS"]))
    for kind in KINDS:
        for lin, (new, old) in PAIRS.items():
            cn, co = cells.get(f"{new}|{kind}"), cells.get(f"{old}|{kind}")
            if cn is None or co is None:
                out["generation"][f"{lin}|{kind}"] = {"status": "a cell is unmeasured"}
                continue
            qn, qo = quantities(cn), quantities(co)
            d = {}
            for q in qn:
                d[q] = (A.diff_models(dict(qn[q], G=qn[q].get("G") or cn["G"]), dict(qo[q], G=qo[q].get("G") or co["G"]))
                        if ok(qn[q]) and ok(qo[q]) else {"status": "unmeasured in one model"})
            out["generation"][f"{lin}|{kind}"] = d
        ks = [k for k in cells if k.endswith("|" + kind)]
        rows = {k: se_c_alone_p1(cells[k]) for k in ks}
        out["P1_SE_c_alone"][kind] = {"per_cell": {k: {"P1": p, "passes": s} for k, (p, s) in rows.items()},
                                      "k_pass": sum(s for _, s in rows.values()), "n_measured": len(ks)}
    # scoring rules for the auxiliary contrasts
    k4 = {k: v for k, v in out["C_eval"].items() if k.endswith("|know4") and v["measured"]}
    pb12 = sum(R.lb_pos(v["netS"]) for v in k4.values())
    pb13 = sum(R.lb_pos(v["netP"]) for v in k4.values())
    gq, go = out["generation"].get("Qwen|know4", {}), out["generation"].get("OLMo|know4", {})
    dq, do = gq.get("C_eval_netS") if isinstance(gq, dict) else None, go.get("C_eval_netS") if isinstance(go, dict) else None
    pb14 = (None if not (ok(dq or {}) and ok(do or {})) else bool(dq["lo"] > 0 and do["lo"] > 0))
    out["score"] = {
        "PB12": {"rule": "know4: C_eval net of S has its 95% lower bound above 0 in at least 3 measured cells",
                 "count": pb12, "n_measured": len(k4), "held": pb12 >= 3},
        "PB13": {"rule": "know4: C_eval net of P (conservative) has its 95% lower bound above 0 in at least 2 measured "
                         "cells", "count": pb13, "n_measured": len(k4), "held": pb13 >= 2},
        "PB14": {"rule": "know4: the generation difference in C_eval net of S has its 95% lower bound above 0 in both "
                         "Qwen (Qwen3.5-9B - Qwen2.5-7B) and OLMo (Olmo-3-7B - OLMo-2-7B); undetermined if any of "
                         "the four cells has no C_eval", "Qwen": dq, "OLMo": do,
                 "held": pb14, "undetermined": pb14 is None}}
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "extra.json").write_text(json.dumps(out, indent=1, default=str))
    L = ["# Phase B additions (registered after the lock, before B's records)", "",
         "## C_eval per cell (self-evaluation share minus the evaluative opener's share, same items)", "",
         "| cell | net of S | net of M | net of P |", "|---|---|---|---|"]
    for k, v in out["C_eval"].items():
        if v["measured"]:
            L.append(f"| {k} | {R.fmt(v['netS'])} | {R.fmt(v['netM'])} | {R.fmt(v['netP'])} |")
    L += ["", "## Generation within lineage (2025-26 minus 2024; Welch t)", "",
          "| lineage, kind | C_eval net of S | C_eval net of P | P1 net of P | P2 F - SP |", "|---|---|---|---|---|"]
    for k, d in out["generation"].items():
        if "status" in d:
            L.append(f"| {k} | {d['status']} | | | |")
        else:
            L.append("| " + k + " | " + " | ".join(R.fmt(d[q]) if ok(d[q]) else "n/a" for q in
                                                    ("C_eval_netS", "C_eval_netP", "P1_netP", "P2_F_minus_SP")) + " |")
    L += ["", "## P1 on SE_c alone (beside the locked declared readout)", ""]
    for kind, d in out["P1_SE_c_alone"].items():
        L.append(f"- {kind}: {d['k_pass']} of {d['n_measured']} measured cells pass net of S, M and P")
    L += ["", "## Scores", ""] + [f"- {p}: {s['rule']}: {json.dumps({k: v for k, v in s.items() if k != 'rule'}, default=str)}"
                                  for p, s in out["score"].items()]
    (od / "extra.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
