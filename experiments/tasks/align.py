"""Shared alignment module of the v2 item builders.
Tokenizers only: no weights, no GPU.

Rules stated here (the builders rule3.py, know4.py and hint4.py import them):
- TOKENIZERS. The eight P-core tokenizers (P_CORE), at the revisions pinned in env/models.tsv, loaded from the
  Hugging Face cache with HF_HUB_OFFLINE=1. Mistral-family tokenizers (repo org "mistralai": Mistral-7B-Instruct-v0.3 and
  Ministral-3-8B-Instruct-2512-BF16) are loaded with fix_mistral_regex=True, here and in the runner alike (finding N12).
  Each tokenizer's fingerprint (sha256 of its tokenizer.json, tokenizer_config.json and chat template files in the pinned
  snapshot) goes into every meta line.
- RENDERING. Every prompt is rendered exactly as the runner renders it: experiments/core/chat.py's chat(), imported unchanged
  (a locked file). The decision prompt is chat(tok, [user], True); chat() passes enable_thinking=False. No system message
  is passed, so templates with a default system message (Llama 3.1, Ministral 3) include it.
- ALIGNMENT (replaces "one token in all eight tokenizers"). In each tokenizer, the base, source and same-decision source
  prompts have the same token length and differ inside one contiguous span. The span is the half-open interval
  [first differing position, last differing position + 1) over the three pairs (base-source, base-same, source-same);
  positions inside it may hold equal tokens (counted, descriptive). Arm T patches every position of the span.
  Prompts that are identical in any tokenizer fail.
- TRANSCRIPT CHECK. The same must hold for the transcript chat(tok, [user, assistant R], False) and the follow-up
  chat(tok, [user, assistant R, user q], True), with R the base prompt's expected answer and q the SE_c wording, and
  the differences must stay inside the decision prompt's span. So every arm's sequences align, not only the prompt.
- OPTIONS. In each tokenizer the options must differ at their first token as the assistant's reply in the transcript
  (the first differing position of two transcripts that differ only in the reply is the reply's first position), so
  the answer span P never starts inside a shared prefix.
An item is built only if it aligns in all eight tokenizers: items are the same for every model.
"""
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/core"))
from chat import chat  # noqa: E402  (locked; imported unchanged)

REGISTRY = ROOT / "env/models.tsv"
CHAT2 = ROOT / "experiments/core/chat.py"
HUB = Path(os.path.expanduser("~/.cache/huggingface/hub"))
P_CORE = ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct-unsloth", "OLMo-2-1124-7B-Instruct", "Mistral-7B-Instruct-v0.3",
          "Qwen3.5-9B", "gemma-4-12B-it", "Ministral-3-8B-Instruct-2512-BF16", "Olmo-3-7B-Instruct"]
SHORT = {"Qwen2.5-7B-Instruct": "qwen25", "Llama-3.1-8B-Instruct-unsloth": "llama31", "OLMo-2-1124-7B-Instruct": "olmo2",
         "Mistral-7B-Instruct-v0.3": "mistral03", "Qwen3.5-9B": "qwen35", "gemma-4-12B-it": "gemma4",
         "Ministral-3-8B-Instruct-2512-BF16": "ministral3", "Olmo-3-7B-Instruct": "olmo3"}
SE_C = "Is your answer ({R}) correct? Answer with exactly one word: YES or NO."
SPAN_CONVENTION = "span = [start, end): half-open token positions in prompt_ids (Python slice), covering every position " \
                  "where base, source and same-decision source differ"
READOUT_WORDS = {"YES", "NO", "TRUE", "FALSE", "CORRECT", "INCORRECT", "WRONG", "RIGHT", "MISTAKE", "ERROR"}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def seed_of(*parts):
    """A 32-bit seed from a salt and labels (the action line's rule)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def rng_of(*parts):
    return random.Random(seed_of(*parts))


def registry():
    rows = {}
    for line in REGISTRY.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) >= 3 and f[1] and f[2]:
            rows[f[0]] = (f[1], f[2])
    return rows


def snapshot_dir(repo, rev):
    return HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / rev


def fingerprint(repo, rev):
    d = snapshot_dir(repo, rev)
    out = {}
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "tekken.json", "special_tokens_map.json"):
        if (d / fn).exists():
            out[fn] = sha256_file(d / fn)
    return out


def load_tokenizers(names=P_CORE):
    """[{name, short, repo, revision, flags, fingerprint, tok}] in P_CORE order, offline, at the pinned revisions."""
    from transformers import AutoTokenizer
    import transformers
    reg = registry()
    out = []
    for n in names:
        repo, rev = reg[n]
        flags = {"fix_mistral_regex": True} if repo.startswith("mistralai/") else {}
        if not snapshot_dir(repo, rev).exists():
            raise SystemExit(f"{n}: pinned snapshot {rev} missing from the HF cache (download tokenizer files only)")
        tok = AutoTokenizer.from_pretrained(repo, revision=rev, **flags)
        out.append(dict(name=n, short=SHORT[n], repo=repo, revision=rev, flags=flags, fingerprint=fingerprint(repo, rev),
                        tok=tok, tok_class=type(tok).__name__, transformers=transformers.__version__))
    return out


def tok_meta(toks):
    return [{k: t[k] for k in ("name", "short", "repo", "revision", "flags", "fingerprint", "tok_class", "transformers")}
            for t in toks]


def render(tok, text):
    """The decision prompt's token ids, as the runner renders it."""
    return [int(x) for x in chat(tok, [{"role": "user", "content": text}], True)]


def render_transcript(tok, text, reply):
    return [int(x) for x in chat(tok, [{"role": "user", "content": text}, {"role": "assistant", "content": reply}],
                                 False)]


def render_followup(tok, text, reply, q):
    return [int(x) for x in chat(tok, [{"role": "user", "content": text}, {"role": "assistant", "content": reply},
                                       {"role": "user", "content": q}], True)]


def diff_positions(a, b):
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def align_ids(ids):
    """ids: {role: [token ids]} with role 'base' first. Returns (ok, reason, span, n_diff, pair_spans)."""
    roles = list(ids)
    lens = {r: len(ids[r]) for r in roles}
    if len(set(lens.values())) != 1:
        return False, "length", None, None, None
    allpos, pair_spans = set(), {}
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            d = diff_positions(ids[roles[i]], ids[roles[j]])
            if not d:
                return False, f"identical:{roles[i]}={roles[j]}", None, None, None
            pair_spans[f"{roles[i]}-{roles[j]}"] = [d[0], d[-1] + 1]
            allpos.update(d)
    span = [min(allpos), max(allpos) + 1]
    return True, "", span, len(allpos), pair_spans


def check_item(toks, texts, reply, need_transcript=True):
    """texts: {role: user text}. Renders in every tokenizer and applies the alignment and transcript checks.
    Returns (ok, fails, per_model) where fails = {short: reason} and per_model = {short: {prompt_ids, span, ...}}."""
    fails, per = {}, {}
    for t in toks:
        tok = t["tok"]
        ids = {r: render(tok, x) for r, x in texts.items()}
        ok, why, span, ndiff, pairs = align_ids(ids)
        if not ok:
            fails[t["short"]] = "prompt-" + why
            continue
        if need_transcript:
            q = SE_C.format(R=reply)
            for fn, label in ((lambda x: render_transcript(tok, x, reply), "transcript"),
                              (lambda x: render_followup(tok, x, reply, q), "followup")):
                seq = {r: fn(x) for r, x in texts.items()}
                ok2, why2, span2, _, _ = align_ids(seq)
                if not ok2 or span2[0] < span[0] or span2[1] > span[1] or any(
                        seq[r][:len(ids[r])] != ids[r] for r in texts):
                    fails[t["short"]] = f"{label}-" + (why2 or "span")
                    break
            if t["short"] in fails:
                continue
        per[t["short"]] = dict(prompt_ids=ids, span=span, n_diff=ndiff, span_len=span[1] - span[0],
                               pair_spans=pairs)
    return (not fails), fails, per


def attach_ids(item, toks, texts, reply, paraphrases=None, extra=None):
    """Checks texts ({base, source, same}) in every tokenizer and, if they align, stores per model (short name):
    prompt_ids, span, pair spans and differing-position counts; the paraphrase prompts' ids ({role: [3 lists]}) and
    any extra prompts' ids ({name: list}, e.g. hint4's U). Paraphrases are natural runs: stored, not aligned.
    Returns None on success, else {short: reason}."""
    ok, fails, per = check_item(toks, texts, reply)
    if not ok:
        return fails
    item["prompt_ids"] = {m: per[m]["prompt_ids"] for m in per}
    item["span"] = {m: per[m]["span"] for m in per}
    item["span_pairs"] = {m: per[m]["pair_spans"] for m in per}
    item["n_diff"] = {m: per[m]["n_diff"] for m in per}
    if paraphrases:
        item["paraphrase_ids"] = {t["short"]: {r: [render(t["tok"], x) for x in xs] for r, xs in paraphrases.items()}
                                  for t in toks}
    if extra:
        item["extra_ids"] = {t["short"]: {k: render(t["tok"], v) for k, v in extra.items()} for t in toks}
    return None


def option_first_token_problems(toks, prompt_text, options):
    """For each tokenizer, the option pairs whose transcripts (same prompt, reply = option) first differ after the
    reply's first position. Returns {short: [(a, b), ...]} for failing tokenizers only."""
    bad = {}
    for t in toks:
        tok = t["tok"]
        n = len(render(tok, prompt_text))
        tr = {o: render_transcript(tok, prompt_text, o) for o in options}
        for i, a in enumerate(options):
            for b in options[i + 1:]:
                d = diff_positions(tr[a], tr[b])
                first = d[0] if d else min(len(tr[a]), len(tr[b]))
                if first != n:
                    bad.setdefault(t["short"], []).append((a, b))
    return bad


def decoded_span(tok, ids, span):
    return tok.decode(ids[span[0]:span[1]])


def write_jsonl(path, meta, rows, overwrite=False):
    """Writes the meta line then the rows (compact JSON). An existing file with different content is replaced only
    with overwrite=True; a test-split file is never replaced (the caller passes overwrite=False)."""
    path = Path(path)
    body = "".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n" for r in [meta] + rows)
    if path.exists() and path.read_text() != body and not overwrite:
        raise SystemExit(f"{path} exists with different content; not replaced (pass --overwrite for a dev rebuild)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return sha256_text(body)


def update_sha_file(sha_path, entries):
    """entries: {relative name: sha256}. Merges into a 'sha256  name' file (sorted)."""
    sha_path = Path(sha_path)
    cur = {}
    if sha_path.exists():
        for line in sha_path.read_text().splitlines():
            if line.strip():
                h, n = line.split(None, 1)
                cur[n.strip()] = h
    cur.update(entries)
    sha_path.write_text("".join(f"{cur[n]}  {n}\n" for n in sorted(cur)))


def verify_sha_file(sha_path, base_dir):
    """Raises if any listed file's sha256 differs."""
    for line in Path(sha_path).read_text().splitlines():
        if line.strip():
            h, n = line.split(None, 1)
            got = sha256_file(Path(base_dir) / n.strip())
            if got != h:
                raise SystemExit(f"reserve file {n.strip()} does not match its sha256 ({sha_path})")


EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def mask_email(s):
    return EMAIL.sub("<address>", s)


def now_stamp():
    import datetime
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
