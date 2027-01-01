"""Test items for LOC (the experimental specification). Tokenizers only. rule3: the 40 test policies of data/reserve with
new values and option orders (rule3.make_items, a new salt), crossing items only, 3 per policy. know4: the reserve's test
triples with new option orders, interleaved over clusters, the first 120. The policies and animals were met in the main
test; no cut by position or layer was ever made on any of them.
Usage: HF_HUB_OFFLINE=1 python -I experiments/suites/copy_site/build_site_items.py --salt <the registration commit's hash>"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/tasks"))
import align as A  # noqa: E402
import learned_facts as K  # noqa: E402
import written_rules as R  # noqa: E402

N = 120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salt", required=True)
    a = ap.parse_args()
    res, out = A.ROOT / "data/reserve", A.ROOT / "data/loc"
    toks = A.load_tokenizers()
    A.verify_sha_file(res / "SHA256SUMS", res)
    G = {}
    for pol in json.loads((res / "rule3_policies.json").read_text())["policies"]:
        its, _ = R.make_items(pol, "test", a.salt, R.N_CROSS, R.N_NEAR, toks)
        G[pol["pid"]] = [i for i in its if i["variant"] == "cross"]
    sets = {"rule3": R.interleave(G)}
    Z = json.loads((res / "know4_entities.json").read_text())
    f = lambda x: dict(name=x["name"], opt=x["option"], cl=x["cluster"])
    plan = {c: [tuple(f(t[k]) for k in ("base", "same", "source")) for t in v] for c, v in Z["test_triples"].items()}
    its, _ = K.build_items(Z["fact_type"], plan, "test", a.salt, toks, K.CAP)
    G = {}
    for i in its:
        G.setdefault(i["cluster"], []).append(i)
    sets["know4"] = R.interleave(G)
    sums = {}
    for kind, items in sets.items():
        items = items[:N]
        for i in items:
            i["id"], i["split"] = i["id"].replace("-test-", "-loc-", 1), "loc"
            i.pop("paraphrases", None), i.pop("paraphrase_ids", None)
        meta = dict(meta=True, kind=kind, split="loc", built=A.now_stamp(), salt=a.salt, tokenizers=A.tok_meta(toks),
                    builder_sha256=A.sha256_file(__file__), n_items=len(items), n_clusters=len({i["cluster"] for i in items}))
        sums[f"{kind}.jsonl"] = A.write_jsonl(out / f"{kind}.jsonl", meta, items, overwrite=False)
        print(kind, len(items), "items", meta["n_clusters"], "clusters")
    A.update_sha_file(out / "SHA256SUMS", sums)


if __name__ == "__main__":
    main()
