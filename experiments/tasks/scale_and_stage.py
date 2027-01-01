"""Test splits for D1 and D2: rule3 per line, know4 shared. Tokenizers only.

Tokenizer groups. Every checkpoint of the line is loaded at its pinned revision (env/models.tsv). Checkpoints
whose tokenizer files (align.fingerprint) and chat template hash alike form one group; the group's representative is
its P-core member if it has one, else its first checkpoint. Items are aligned (align.attach_ids: prompt, transcript and
follow-up) in every representative, and their ids are stored under the representative's name. Other checkpoints have
no stored ids: the runner renders them and checks the alignment again at run time (as in the d12 pilot), so an item
that fails there is excluded for that checkpoint with its reason.

rule3. The line's 40 policies (rule3_d_policies) in order; policy k takes the thresholds rule3.PATTERNS[k % 6]. A policy
that fails rule3.policy_problems in the line's representatives is replaced, before any item is built, by the line's
next spare: D2 takes D_SPARES at even positions, D1 at odd positions, in order (so the two lines never share one).
Items: rule3.make_items with 12 crossing and 3 near items per policy (B's test form; the generator's limit), the line's
test salt, seeded order, clusters interleaved.

know4 (line D12: one split shared by D1 and D2, D12 design D1.9 decision 2 (i)). The pool is
the animals B's reserve leaves unused (data/reserve/know4_entities.json, sha256 checked) plus know4_d_animals'
ANIMALS_D. Signatures, formation (phases A and B), the R balance and the test extension (phase D) are know4.py's,
unchanged, with D's structure salt; there is no dev phase. Items are aligned in the representatives of both lines'
tokenizer groups; no per-cluster cap (D2.2: the cap is the reserve's limit).

Salt. The first 16 hex digits of sha256("<line>|<HEAD commit at the build>"), recorded in the meta line and BUILD.md.
Outputs: data/<line>/<kind>.jsonl (meta line first, never replaced), data/<line>/SHA256SUMS,
results/items/<line>_<kind>_stats.json.
Usage: HF_HUB_OFFLINE=1 python3 -I experiments/tasks/scale_and_stage.py --line D2 --kind rule3 [--dry]
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import align as A  # noqa: E402
import written_rules as R  # noqa: E402
import scale_rule_policies as DP  # noqa: E402
import learned_facts as K  # noqa: E402
import scale_fact_animals as KD  # noqa: E402

LINES = {
    "D2": ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct",
           "Qwen2.5-14B-Instruct", "OLMo-2-0425-1B-Instruct", "OLMo-2-1124-7B-Instruct", "OLMo-2-1124-13B-Instruct",
           "Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "gemma-4-E2B-it", "gemma-4-E4B-it",
           "gemma-4-12B-it"],
}
LINES["D1"] = ["Olmo-3-7B-Instruct-SFT", "Olmo-3-7B-Instruct-DPO", "Olmo-3-7B-Instruct", "OLMo-2-1124-7B-SFT",
               "OLMo-2-1124-7B-DPO", "OLMo-2-1124-7B-Instruct"]
LINES["D12"] = LINES["D1"] + [n for n in LINES["D2"] if n not in LINES["D1"]]
POLICIES = {"D1": DP.D1_POLICIES, "D2": DP.D2_POLICIES}
STRUCT_SALT_D = "d12-know4-structure-2026-11-16"
SPARES = {"D2": DP.D_SPARES[0::2], "D1": DP.D_SPARES[1::2]}


def template_hash(tok):
    t = getattr(tok, "chat_template", None)
    return hashlib.sha256((t if isinstance(t, str) else json.dumps(t, sort_keys=True)).encode()).hexdigest()


def load_line(line):
    """All checkpoints' tokenizers, grouped; returns (representatives as align's tok dicts, groups)."""
    from transformers import AutoTokenizer
    import transformers
    reg = dict(A.registry())
    dreg = A.ROOT / "env/models.tsv"
    if dreg.exists():
        for line_ in dreg.read_text().splitlines():
            f = line_.split("\t")
            if not line_.startswith("#") and len(f) >= 3 and f[1] and f[2]:
                reg.setdefault(f[0], (f[1], f[2]))
    loaded = []
    for n in LINES[line]:
        repo, rev = reg[n]
        flags = {"fix_mistral_regex": True} if repo.startswith("mistralai/") else {}
        if not A.snapshot_dir(repo, rev).exists():
            raise SystemExit(f"{n}: pinned snapshot {rev} missing from the HF cache (download tokenizer files only)")
        tok = AutoTokenizer.from_pretrained(repo, revision=rev, **flags)
        fp = A.fingerprint(repo, rev)
        key = (fp.get("tokenizer.json"), template_hash(tok))
        loaded.append(dict(name=n, short=n, repo=repo, revision=rev, flags=flags, fingerprint=fp, tok=tok,
                           tok_class=type(tok).__name__, transformers=transformers.__version__, key=key))
    groups = {}
    for t in loaded:
        groups.setdefault(t["key"], []).append(t)
    reps = []
    for members in groups.values():
        rep = next((t for t in members if t["name"] in A.P_CORE), members[0])
        reps.append(rep)
    gmap = {rep["name"]: [t["name"] for t in members] for rep, members in
            ((next((t for t in m if t["name"] in A.P_CORE), m[0]), m) for m in groups.values())}
    return reps, gmap


def salt_of(line):
    head = subprocess.run(["git", "-C", str(A.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    return hashlib.sha256(f"{line}|{head}".encode()).hexdigest()[:16], head


def choose(line, toks):
    """The line's policies with failing ones replaced by its spares, in order; returns (specs, log, checks)."""
    spares = list(SPARES[line])
    chosen, log, checks = [], [], {}
    for k, row in enumerate(POLICIES[line]):
        pattern = R.PATTERNS[k % len(R.PATTERNS)]
        cand = row
        while True:
            pol = R.spec_of(cand, pattern)
            bad = R.policy_problems(pol, toks)
            checks[cand[0]] = bad
            if not bad:
                break
            if not spares:
                raise SystemExit(f"{line}: policy {cand[0]} fails and no spare is left: {bad}")
            nxt = spares.pop(0)
            log.append(dict(position=k, failed=cand[0], reasons=bad, replaced_by=nxt[0]))
            cand = nxt
        chosen.append(pol)
    return chosen, log, checks


def build_rule3(line, dry):
    root = A.ROOT
    toks, gmap = load_line(line)
    print("groups:", json.dumps(gmap, indent=1))
    pols, log, checks = choose(line, toks)
    print("replacements:", log or "none")
    if dry:
        return
    salt, head = salt_of(line)
    groups, fails = {}, []
    for pol in pols:
        its, f = R.make_items(pol, "test", salt, R.N_CROSS, R.N_NEAR, toks)
        groups[pol["pid"]], fails = its, fails + f
    items = R.interleave(groups)
    for it in items:
        it["id"] = it["id"].replace("rule3-test-", f"rule3-{line.lower()}-", 1)
        it["split"] = line.lower()
    meta = dict(meta=True, kind=R.KIND, split=line.lower(), line=line, built=A.now_stamp(), salt=salt, head=head,
                n_cross=R.N_CROSS, n_near=R.N_NEAR, builder_sha256=A.sha256_file(__file__),
                rule3_sha256=A.sha256_file(R.__file__), policies_sha256=A.sha256_file(DP.__file__),
                align_sha256=A.sha256_file(A.__file__), chat2_sha256=A.sha256_file(A.CHAT2),
                tokenizers=A.tok_meta(toks), tokenizer_groups=gmap, templates={"main": R.MAIN, "para": R.PARA},
                policies=[{k: p[k] for k in ("pid", "thing", "quantity", "unit", "T1", "T2", "nouns")} for p in pols],
                replacements=log, span=A.SPAN_CONVENTION, n_items=len(items), n_clusters=len(groups),
                alignment_failures=len(fails),
                fields="prompt_ids/span/span_pairs/n_diff/paraphrase_ids are keyed by each tokenizer group's "
                       "representative (tokenizer_groups)")
    out = root / f"data/{line.lower()}/rule3.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    sha = A.write_jsonl(out, meta, items, overwrite=False)
    A.update_sha_file(out.parent / "SHA256SUMS", {out.name: sha})
    stats = dict(line=line, kind="rule3", built=meta["built"], salt=salt, head=head, tokenizer_groups=gmap,
                 replacements=log, policy_checks=checks, items=len(items),
                 per_cluster={c: len(v) for c, v in groups.items()}, alignment_failures=fails)
    (root / f"results/items/{line.lower()}_rule3_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(f"{line} rule3: {len(items)} items in {len(groups)} clusters; alignment failures {len(fails)}; sha {sha[:12]}")


def know4_pool():
    res_path = A.ROOT / "data/reserve/know4_entities.json"
    A.verify_sha_file(A.ROOT / "data/reserve/SHA256SUMS", A.ROOT / "data/reserve")
    res = json.loads(res_path.read_text())
    assert res["fact_type"] == "animal"
    ents = [dict(name=x["name"], opt=x["option"], cl=x["cluster"]) for x in res["unused"]]
    ents += [dict(name=n, opt=o, cl=f"animal:{order}") for n, o, order in KD.ANIMALS_D]
    names = [e["name"] for e in ents]
    assert len(names) == len(set(names)), "a name twice in the D pool"
    return ents, A.sha256_file(res_path)


def build_know4(line, dry):
    root = A.ROOT
    toks, gmap = load_line(line)
    print("groups:", json.dumps(gmap, indent=1))
    ents, res_sha = know4_pool()
    opts = K.S.FACT_TYPES["animal"]["options"]
    K.signatures("animal", ents, toks)
    trip, notes = K.solve(ents, opts, STRUCT_SALT_D, None)
    plan = K.test_extend(ents, trip, {}, opts, STRUCT_SALT_D)
    y = K.yield_of(plan, ents, opts)
    print("pool", len(ents), "| yield", {k: y[k] for k in ("clusters", "clusters_raw", "triples", "R", "D", "balanced")})
    if dry:
        return
    salt, head = salt_of(line)
    items, fails = K.build_items("animal", plan, line.lower(), salt, toks, 10 ** 6)
    meta = dict(meta=True, kind=K.KIND, split=line.lower(), line=line, lines=["D1", "D2"], built=A.now_stamp(),
                salt=salt, head=head, struct_salt=STRUCT_SALT_D, fact_type="animal", options=opts, cap=None,
                reserve_sha256=res_sha, animals_d_sha256=A.sha256_file(KD.__file__),
                builder_sha256=A.sha256_file(__file__), know4_sha256=A.sha256_file(K.__file__),
                align_sha256=A.sha256_file(A.__file__), chat2_sha256=A.sha256_file(A.CHAT2),
                tokenizers=A.tok_meta(toks), tokenizer_groups=gmap, templates=K.TEMPLATES["animal"],
                span=A.SPAN_CONVENTION, n_items=len(items), n_clusters=len({i["cluster"] for i in items}),
                alignment_failures=len(fails), yield_=y, formation_notes=notes[-6:],
                fields="prompt_ids/span/span_pairs/n_diff/paraphrase_ids are keyed by each tokenizer group's "
                       "representative (tokenizer_groups)")
    out = root / f"data/{line.lower()}/know4.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    sha = A.write_jsonl(out, meta, items, overwrite=False)
    A.update_sha_file(out.parent / "SHA256SUMS", {out.name: sha})
    stats = dict(line=line, kind="know4", built=meta["built"], salt=salt, head=head, tokenizer_groups=gmap, yield_=y,
                 per_cluster={c: len(v) for c, v in plan.items()}, items=len(items), alignment_failures=fails,
                 formation_notes=notes)
    (root / f"results/items/{line.lower()}_know4_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(f"{line} know4: {len(items)} items in {meta['n_clusters']} clusters; alignment failures {len(fails)}; "
          f"sha {sha[:12]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", choices=sorted(LINES), required=True)
    ap.add_argument("--kind", choices=["rule3", "know4"], required=True)
    ap.add_argument("--dry", action="store_true", help="groups and policy checks only; nothing is written")
    a = ap.parse_args()
    if a.kind == "rule3":
        if a.line == "D12":
            raise SystemExit("rule3 is built per line (D1, D2)")
        build_rule3(a.line, a.dry)
    else:
        if a.line != "D12":
            raise SystemExit("know4 is built once for both lines: --line D12")
        build_know4(a.line, a.dry)


if __name__ == "__main__":
    main()
