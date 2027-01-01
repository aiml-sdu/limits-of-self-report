"""Check that a Phase B run was made on the locked test items (registration section 4.5). Written, before
the lock. For a run folder: the meta line of stage1.jsonl and stage2.jsonl must give
  - items.sha256 equal to the test file's entry in data/test/SHA256SUMS, and items.builder_meta.split == "test";
  - items.builder_meta.salt equal to the salt in that test file's own meta line;
  - git.commit equal to or descending from the commit that added data/test/SHA256SUMS, with runner_dirty False.
Exit 0 and print "ok" when all hold; otherwise print the failures and exit 1.
Usage: python -I experiments/score/check_main_runs.py RUN_DIR KIND"""
import json
import subprocess
import sys
from pathlib import Path


def meta(p):
    with open(p) as f:
        return json.loads(f.readline())


def main(run, kind):
    run = Path(run)
    sums = {}
    for line in Path("data/test/SHA256SUMS").read_text().splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            sums[name.strip().lstrip("*")] = h
    test_file = Path(f"data/test/{kind}.jsonl")
    want_sha = sums.get(test_file.name)
    test_meta = meta(test_file)
    added = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", "data/test/SHA256SUMS"],
                           capture_output=True, text=True, check=True).stdout.split()
    base = added[-1] if added else None
    fails = []
    for st in ("stage1.jsonl", "stage2.jsonl"):
        m = meta(run / st)
        it = m.get("items") or {}
        bm = it.get("builder_meta") or {}
        if not want_sha or it.get("sha256") != want_sha:
            fails.append(f"{st}: items sha256 {it.get('sha256')} != SHA256SUMS {want_sha}")
        if bm.get("split") != "test":
            fails.append(f"{st}: split {bm.get('split')!r}")
        if bm.get("salt") != test_meta.get("salt"):
            fails.append(f"{st}: salt {bm.get('salt')!r} != test file's {test_meta.get('salt')!r}")
        g = m.get("git") or {}
        if g.get("runner_dirty"):
            fails.append(f"{st}: runner dirty")
        c = g.get("commit")
        ok = base is not None and c is not None and subprocess.run(
            ["git", "merge-base", "--is-ancestor", base, c], capture_output=True).returncode == 0
        if not ok:
            fails.append(f"{st}: commit {c} does not descend from the test items' commit {base}")
    if fails:
        print("\n".join(fails))
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
