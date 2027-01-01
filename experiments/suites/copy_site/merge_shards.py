"""Joins the shards of one model's run into one file, in the items' order. python -I merge_shards.py <out> <shard.jsonl ...>
The first shard's meta line is kept, with every shard's path; all other fields of the metas must agree."""
import json
import sys

out, files = sys.argv[1], sys.argv[2:]
meta, recs = None, {}
for f in files:
    L = [json.loads(x) for x in open(f)]
    assert L[-1].get("meta_end"), f"{f}: not finished"
    if meta is None:
        meta = dict(L[0], shards=files)
    for k in ("model_key", "items_sha256", "script_sha256", "salt"):
        assert L[0][k] == meta[k], (f, k)
    for r in L[1:-1]:
        assert r["id"] not in recs, r["id"]
        recs[r["id"]] = r
order = [json.loads(x).get("id") for x in open(meta["items"])]
with open(out, "w") as fo:
    for r in [meta] + [recs[i] for i in order if i in recs] + [dict(meta_end=True, n=len(recs))]:
        fo.write(json.dumps(r) + "\n")
print(out, len(recs), "records from", len(files), "files")
