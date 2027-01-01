"""D2's size measure (the experimental specification D2.1): the counted non-embedding parameters of each checkpoint's
text decoder, from the tensor shapes in the pinned weights' safetensors headers (read over the Hub API at the revision in
env/models.tsv; no weights are downloaded). Written, after D2's runs ended; the count is a property
of the weights, not of any run. Excluded, as D2.1 fixes: the token-embedding and per-layer-embedding tables, an untied
unembedding (lm_head), and every tensor outside the text decoder (vision and audio towers and their projectors, Qwen3.5's
multi-token-prediction head, which decoding never runs).
Usage: python3 -I experiments/score/model_params.py [--out data/d2/params_nonembed.json]"""
import argparse
import json
import math
import re
from pathlib import Path

from huggingface_hub import get_safetensors_metadata

ROOT = Path(__file__).resolve().parents[2]
D2 = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct",
      "Qwen2.5-14B-Instruct", "Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "gemma-4-E2B-it",
      "gemma-4-E4B-it", "gemma-4-12B-it", "OLMo-2-0425-1B-Instruct", "OLMo-2-1124-7B-Instruct",
      "OLMo-2-1124-13B-Instruct"]
NOT_DECODER = re.compile(r"vision|visual|audio|multi_modal|embed_vision|embed_audio|(^|\.)mtp\.")
EMBED = re.compile(r"embed_tokens(_per_layer)?\.weight$|^lm_head\.weight$")


def count(repo, rev):
    meta = get_safetensors_metadata(repo, revision=rev)
    total, kept, dropped = 0, 0, {}
    for f in meta.files_metadata.values():
        for name, t in f.tensors.items():
            n = math.prod(t.shape)
            total += n
            why = "not decoder" if NOT_DECODER.search(name) else "embedding" if EMBED.search(name) else None
            if why:
                dropped[why] = dropped.get(why, 0) + n
            else:
                kept += n
    return dict(total=total, nonembed=kept, dropped=dropped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/d2/params_nonembed.json"))
    a = ap.parse_args()
    pins = {}
    for line in open(ROOT / "env/models.tsv"):
        if line.startswith("#") or not line.strip():
            continue
        p = line.rstrip("\n").split("\t")
        if p[1]:
            pins[p[0]] = (p[1], p[2])
    out = {"_meta": {"what": "counted non-embedding parameters of the text decoder (D2.1), from the safetensors headers "
                             "at the pinned revisions; x = log2(nonembed)", "script": "experiments/score/model_params.py"}}
    for m in D2:
        repo, rev = pins[m]
        c = count(repo, rev)
        out[repo] = dict(c, revision=rev, x=math.log2(c["nonembed"]))
        print(f"{repo:36s} total {c['total'] / 1e9:6.2f}B  non-embedding {c['nonembed'] / 1e9:6.3f}B  dropped "
              + ", ".join(f"{k} {v / 1e9:.2f}B" for k, v in c["dropped"].items()))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
