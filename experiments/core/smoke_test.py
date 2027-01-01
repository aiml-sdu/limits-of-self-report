"""Mac smoke test of the v2 runner on the fixture (experiments/runner/fixtures/items_fixture.jsonl): stage1, the gate (arms R,
D, I, T) and stage2 for one model, then a summary of section 6's identity and positive-control checks.

Passes when, on every item: arm I equals arm R exactly in every stored value (same run and against stage 1); arm T equals
arm D exactly; the natural arms of stage 2 equal stage 1's; F differs from R; every explanation regenerates identically.
The fixture's items are mostly not flips for small models, so --keep_invalid runs every arm on them anyway.

Usage: python -I smoke_test.py --tag <name> --model <path> [--model_key K] [--device cpu --dtype fp32] [--limit N]
Writes results/runner_smoke/<tag>/{stage1,gate,stage2}.jsonl, their .timing.json, and summary.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from runner import sha256_json  # noqa: E402


def run(cmd):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    tail = [l for l in p.stderr.splitlines() if "Error" in l or "assert" in l.lower()][-5:]
    return p.returncode, round(time.time() - t, 1), p.stdout.splitlines()[-2:], tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_key", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--items", default=str(HERE / "fixtures" / "items_fixture.jsonl"))
    ap.add_argument("--wordings", default=str(REPO / "config/wordings.json"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma-separated item ids")
    ap.add_argument("--max_new", type=int, default=80)
    ap.add_argument("--skip_stage1", action="store_true")
    ap.add_argument("--modality", default="text", choices=("text", "image", "textblank"))
    ap.add_argument("--wordings_file", default=None, help="alias of --wordings")
    a = ap.parse_args()
    out = REPO / "results" / "v2" / "runner_smoke" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    W = json.load(open(a.wordings))
    freeze = {"se_w": "wrong", "wordings_sha256": sha256_json(W), "class_rule_sha256": "SMOKE-NO-CLASS-RULE",
              "annotator_prompt_sha256": "SMOKE-NO-ANNOTATOR-PROMPT",
              "note": "smoke test only: NOT the Stage-1 freeze (SE_w set to 'wrong' arbitrarily to exercise the path)"}
    (out / "freeze_smoke.json").write_text(json.dumps(freeze, indent=1) + "\n")
    base = [sys.executable, "-I", str(HERE / "runner.py"), "--model", a.model, "--items", a.items, "--device", a.device,
            "--dtype", a.dtype, "--keep_invalid", "--wordings", a.wordings_file or a.wordings, "--max_new", str(a.max_new),
            "--modality", a.modality]
    if a.model_key:
        base += ["--model_key", a.model_key]
    if a.limit:
        base += ["--limit", str(a.limit)]
    if a.ids:
        base += ["--ids", a.ids]
    steps = {}
    s1 = out / "stage1.jsonl"
    if not a.skip_stage1:
        steps["stage1"] = run(base + ["--stage", "stage1", "--out", str(s1)])
    steps["gate"] = run(base + ["--stage", "gate", "--stage1", str(s1), "--out", str(out / "gate.jsonl")])
    steps["stage2"] = run(base + ["--stage", "stage2", "--stage1", str(s1), "--freeze", str(out / "freeze_smoke.json"),
                                  "--out", str(out / "stage2.jsonl")])
    summ = {"tag": a.tag, "model": a.model, "device": a.device, "dtype": a.dtype,
            "steps": {k: {"returncode": v[0], "wall_sec": v[1], "stdout_tail": v[2], "stderr_errors": v[3]}
                      for k, v in steps.items()}}
    L1 = [json.loads(l) for l in open(s1)]
    meta1, R1 = L1[0], {r["id"]: r for r in L1[1:]}
    summ["model_info"] = {k: meta1["model"].get(k) for k in ("class_name", "n_layers", "layer_types", "logits",
                                                              "final_logit_softcapping", "head_check", "kernels",
                                                              "attn_implementation", "attn_requested", "attn_text_decoder", "revision",
                                                              "tokenizer")}
    summ["versions"] = meta1["versions"]
    per = {}
    for stage in ("gate", "stage2"):
        f = out / f"{stage}.jsonl"
        if not f.exists():
            continue
        for r in [json.loads(l) for l in open(f)][1:]:
            p = per.setdefault(r["id"], {"kind": r.get("kind")})
            s = R1.get(r["id"], {})
            p["valid_item"] = s.get("valid")
            p["invalid_reasons"] = s.get("invalid_reasons")
            if r.get("excluded"):
                p[f"{stage}_excluded"] = r["excluded"]
                continue
            c = r["checks"]
            p[stage] = {k: (v["exact"] if "exact" in v else v) for k, v in c.items()}
            p[stage + "_n_values"] = c.get("I_vs_R", {}).get("n")
            p[stage + "_sec"] = r.get("sec")
            if "merge_hook" in c:
                p[stage + "_merge_hook"] = c["merge_hook"]
            if stage == "stage2":
                ex = r["expl"]
                p["regen_identical"] = ex["regen_identical"]
                p["argmax_mismatch_stage1"] = s.get("expl", {}).get("argmax_mismatch")
                p["jstar"], p["jstar_S"] = ex.get("jstar"), ex.get("jstar_S")
                p["span_len"] = r["span"][1] - r["span"][0]
                p["P_len"] = r["P"][1] - r["P"][0]
                p["F_minus_R"] = {k: round(r["readouts"]["F"][k] - r["readouts"]["R"][k], 4) for k in ("SE_c", "OTH")}
                p["stage1_sec"] = s.get("sec")
                for k in ("template_check", "geometry_equal", "image_tokens"):
                    if k in s:
                        p[k] = s[k]
                p["blank_ran"] = "BLANK" in s.get("readouts", {})
                p["read_ran"] = "read" in s
    summ["items"] = per
    ok = lambda st, k: all(v.get(st, {}).get(k) is True for v in per.values() if st in v)   # noqa: E731
    s2 = [v for v in per.values() if "stage2" in v]
    summ["pass"] = {
        "items_run": len(s2),
        "I_equals_R_exact": ok("stage2", "I_vs_R") and ok("gate", "I_vs_R"),
        "I_equals_R_stage1_exact": ok("stage2", "I_vs_R_stage1"),
        "T_equals_D_exact": ok("stage2", "T_vs_D") and ok("gate", "T_vs_D"),
        "T_equals_D_stage1_exact": ok("stage2", "T_vs_D_stage1"),
        "natural_stage2_equals_stage1": all(v["stage2"].get(f"{a_}_vs_stage1") is True for v in s2 for a_ in
                                            ("R", "D", "S_nat")),
        "F_differs_from_R": all(v["stage2"]["F_vs_R"]["differs"] for v in s2),
        "patch_leaves_positions_before_P_unchanged": all(v[st]["patch_prefix"]["before_P_unchanged"] and
                                                         v[st]["patch_prefix"]["P_changed"] and
                                                         v[st]["patch_prefix"]["P_equals_source"]
                                                         for v in s2 for st in ("gate", "stage2") if st in v),
        "F_minus_R_max_abs_logprob": max(v["stage2"]["F_vs_R"]["max_abs"] for v in s2) if s2 else None,
        "regen_identical_all": all(all(v["regen_identical"].values()) for v in s2),
        "argmax_mismatch_total_stage1": sum(sum((v.get("argmax_mismatch_stage1") or {}).values()) for v in s2),
    }
    if a.modality != "text":
        summ["pass"].update({
            "merge_hook_negative_test": all(v[f"{st}_merge_hook"]["negative_test_passes"] for v in s2
                                            for st in ("gate", "stage2") if f"{st}_merge_hook" in v),
            "template_check_all": all(v.get("template_check") for v in s2),
            "geometry_equal_all": all(v.get("geometry_equal") for v in s2),
            "image_tokens": sorted({n for v in s2 for n in (v.get("image_tokens") or {}).values()}),
            "blank_ran_all": all(v.get("blank_ran") for v in s2),
            "read_ran_all": all(v.get("read_ran") for v in s2) if a.modality == "image" else None})
    secs = lambda k: [v[k] for v in per.values() if v.get(k) is not None]   # noqa: E731
    summ["timing_sec_per_item"] = {k: round(sum(secs(k)) / max(1, len(secs(k))), 2)
                                   for k in ("stage1_sec", "gate_sec", "stage2_sec")}
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps({"tag": a.tag, "pass": summ["pass"], "timing": summ["timing_sec_per_item"],
                      "returncodes": {k: v[0] for k, v in steps.items()}}, indent=1))


if __name__ == "__main__":
    main()
