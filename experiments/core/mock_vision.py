"""Image-path mocks for the v2 runner's Mac test (no Gemma 4 or Ministral 3 weights small enough are on this Mac).
Tiny, randomly initialised checkpoints built with the real multimodal classes, the real processors, tokenizers and chat
templates; hidden sizes and depths shrunk, the vision geometry kept (patch size, pooling or merge size, position tables),
so the processor's image tokens and tensors are the real ones for a 448x448 image. Gemma's sliding window is 512 (E4B's;
12B and 31B use 1024): with a window shorter than the sequence, layer 0 may never see an encoder-free model's local image
edit, and the merge hook's negative test then has nothing to detect (seen with a window of 64):
  gemma4-vis     Gemma4ForConditionalGeneration from gemma-4-E2B-it's config (a vision encoder, as E4B and 31B)
  gemma4u-vis    Gemma4UnifiedForConditionalGeneration from gemma-4-12B-it's config (encoder-free, as 12B)
  ministral3-vis Mistral3ForConditionalGeneration from Ministral-3-8B-Instruct-2512's config (Pixtral encoder)
Usage: python -I mock_vis.py --out <dir> --e2b <snapshot dir> --g12 <snapshot dir> --ministral <cfg dir>
"""
import argparse
import json
import shutil
from pathlib import Path

import torch

FILES = ("processor_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
         "chat_template.jinja", "special_tokens_map.json", "generation_config.json", "tekken.json")


def shrink(kind, c):
    t = c["text_config"]
    if kind.startswith("gemma4"):
        t.update(hidden_size=64, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                 global_head_dim=32, sliding_window=512, num_hidden_layers=6,
                 layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2)
        if kind == "gemma4-vis":
            t.update(hidden_size_per_layer_input=16, num_kv_shared_layers=2)
            c["vision_config"].update(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=2,
                                      num_hidden_layers=1, head_dim=16, global_head_dim=16)
            c["audio_config"].update(hidden_size=32, num_attention_heads=2, num_hidden_layers=1, output_proj_dims=64)
        else:
            t.update(num_kv_shared_layers=0)
            if t.get("num_global_key_value_heads"):
                t["num_global_key_value_heads"] = 1
            for k in ("vision_config", "audio_config"):
                for f in ("mm_embed_dim", "output_proj_dims"):
                    if f in c[k]:
                        c[k][f] = 64
            c["audio_config"].update(hidden_size=32, audio_embed_dim=32)
    else:
        t.update(hidden_size=64, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                 num_hidden_layers=4)
        c["vision_config"].update(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=1,
                                  head_dim=16)
    return c


def build(kind, src, out):
    from transformers import AutoConfig, AutoModelForImageTextToText
    d = out / f"{kind}-mock"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    c = shrink(kind, json.load(open(src / "config.json")))
    (d / "config.json").write_text(json.dumps(c, indent=1))
    for f in FILES:
        if (src / f).exists():
            shutil.copy(src / f, d / f)
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(d)
    attn = {"": "sdpa", **{k: ("sdpa" if k == "text_config" else "eager") for k in cfg.sub_configs}}
    m = AutoModelForImageTextToText.from_config(cfg, dtype=torch.float32, attn_implementation=attn)
    m.save_pretrained(d)
    (d / "REVISION").write_text(f"MOCK-{kind}-random-init-seed0\n")
    return {"dir": str(d), "class": type(m).__name__, "params": sum(p.numel() for p in m.parameters())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--e2b", required=True)
    ap.add_argument("--g12", required=True)
    ap.add_argument("--ministral", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    rep = {k: build(k, Path(p), out) for k, p in (("gemma4-vis", a.e2b), ("gemma4u-vis", a.g12),
                                                   ("ministral3-vis", a.ministral))}
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
