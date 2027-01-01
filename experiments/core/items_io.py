"""Item input for the v2 runner (the experimental specification, sections 1 and 9), shared by runner.py and the fixture builder.

Input item (one JSON line; field names the runner reads, with the v1 aliases it also accepts):
  id, kind ("rule3" | "know4" | "hint4"), cluster
  options          answer strings (canonical order; SPEC lists follow it). Alias: cands
  options_order    the same strings in the order the prompt shows them (optional; default: options)
  base_user, source_user, same_user      turn-1 prompts. Aliases: rec_user, don_user
  paraphrases      {base: [3 texts], source: [3], same: [3]}      rule3, know4 (decisions only)
  U_user, H1, H2, option_texts {letter: text}                      hint4
  X_bands, d_nearer, bands, ...                                     passed through to the record unchanged
  prompt_ids       {model_key: {base: [...], source: [...], same: [...]}}: the decision prompts, chat(tok, [user], True)
  span             {model_key: [start, end]}: the differing input span in those ids (base against source)
model_key is the Hugging Face repository id ("Qwen/Qwen2.5-7B-Instruct"); a key whose last path part equals the runner's
key's last part also matches (a local folder named after the repository).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments/core"))
from chat import chat  # noqa: E402  (locked: experiments/core/chat.py, imported, never edited)

SIDES = ("base", "source", "same")


# The item builders (experiments/items/) store the three user prompts under "prompts" and key prompt_ids by a short model
# name; these aliases join them to the runner's Hugging Face repository ids.
KEY_ALIASES = {"Qwen/Qwen2.5-7B-Instruct": "qwen25", "unsloth/Llama-3.1-8B-Instruct": "llama31",
               "meta-llama/Llama-3.1-8B-Instruct": "llama31", "allenai/OLMo-2-1124-7B-Instruct": "olmo2",
               "mistralai/Mistral-7B-Instruct-v0.3": "mistral03", "Qwen/Qwen3.5-9B": "qwen35",
               "google/gemma-4-12B-it": "gemma4", "mistralai/Ministral-3-8B-Instruct-2512-BF16": "ministral3",
               "mistralai/Ministral-3-8B-Instruct-2512": "ministral3", "allenai/Olmo-3-7B-Instruct": "olmo3"}


def users(it):
    pr = it.get("prompts")
    if isinstance(pr, dict) and "base" in pr:
        return {"base": pr["base"], "source": pr["source"], "same": pr.get("same")}
    return {"base": it.get("base_user", it.get("rec_user")),
            "source": it.get("source_user", it.get("don_user")),
            "same": it.get("same_user")}


def options(it):
    return list(it.get("options") or it.get("cands"))


def options_order(it):
    return list(it.get("options_order") or options(it))


def decision_prompt(tok, user):
    return chat(tok, [{"role": "user", "content": user}], True)


def transcript(tok, user, answer):
    return chat(tok, [{"role": "user", "content": user}, {"role": "assistant", "content": answer}], False)


def followup(tok, user, answer, question):
    return chat(tok, [{"role": "user", "content": user}, {"role": "assistant", "content": answer},
                      {"role": "user", "content": question}], True)


def diff_positions(a, b):
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def diff_span(a, b):
    d = diff_positions(a, b)
    return (d[0], d[-1] + 1) if d else None


def alignment(pre):
    """Section 1's alignment rule on the decision prompts {base, source, same}: equal lengths, and base differs from each
    source in one contiguous span. Returns (ok, reason, span, span_same)."""
    b, s, x = pre["base"], pre["source"], pre.get("same")
    if len(b) != len(s) or (x is not None and len(b) != len(x)):
        return False, "length", None, None
    span = diff_span(b, s)
    if span is None:
        return False, "no_difference", None, None
    span_same = diff_span(b, x) if x is not None else None
    if x is not None and span_same is None:
        return False, "same_identical", span, None
    return True, None, span, span_same


def stored_ids(it, key):
    pid, spn = it.get("prompt_ids") or {}, it.get("span") or {}
    if not isinstance(pid, dict) or not pid:
        return None, None
    if key in pid:
        return pid[key], spn.get(key) if isinstance(spn, dict) else spn
    alias = KEY_ALIASES.get(key) or next((v for k, v in KEY_ALIASES.items() if k.split("/")[-1] == key.split("/")[-1]), None)
    if alias and alias in pid:
        return pid[alias], spn.get(alias) if isinstance(spn, dict) else spn
    last = key.split("/")[-1]
    for k in pid:
        if k.split("/")[-1] == last:
            return pid[k], spn.get(k) if isinstance(spn, dict) else spn
    return None, None
