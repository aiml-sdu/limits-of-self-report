"""Template-robust chat transcript rendering for the state-copying test.

The three shapes used by the runners:
  [user], gen=True                        the decision prompt
  [user, assistant R], gen=False          the turn-1 transcript t1
  [user, assistant R, user q], gen=True   the follow-up question

Every call passes enable_thinking=False so models with a thinking mode answer directly.
Where a chat template preserves prefix consistency (t1 is a prefix of the follow-up and the
decision prompt is a prefix of t1), the rendered ids are returned unchanged. Where a template
breaks prefix consistency (e.g., end-of-text closure on final turns or dropped empty thought
blocks in history), the turn is rebuilt mid-conversation so every arm shares the exact prefix.
"""


def _apply(tok, msgs, gen):
    x = tok.apply_chat_template(msgs, add_generation_prompt=gen, enable_thinking=False)
    if hasattr(x, "keys") and "input_ids" in x.keys():
        x = x["input_ids"]
    return list(x) if not isinstance(x, str) else tok.encode(x, add_special_tokens=False)


def _find(seq, sub, start=0):
    n = len(sub)
    for i in range(start, len(seq) - n + 1):
        if seq[i:i + n] == sub:
            return i
    return -1


def _lcp(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def _turn_end(tok, s, i):
    """Tokens of s from i: up to and including the first special token, then any whitespace-only tokens."""
    special = set(tok.all_special_ids) | {t for t, a in getattr(tok, "added_tokens_decoder", {}).items() if getattr(a, "special", False)}
    out, j = [], i
    while j < len(s) and s[j] not in special:
        out.append(s[j]); j += 1
    if j < len(s):
        out.append(s[j]); j += 1
        while j < len(s) and tok.decode([s[j]]).strip() == "":
            out.append(s[j]); j += 1
    return out


def _transcript(tok, msgs):
    t = _apply(tok, msgs, False)
    probe = _apply(tok, msgs + [{"role": "user", "content": "Q"}], False)
    pre = _apply(tok, msgs[:-1], True)                          # the decision-time prefix
    if probe[:len(t)] == t and t[:len(pre)] == pre:
        return t                                                # standard prefix behaviour
    R = tok.encode(msgs[-1]["content"], add_special_tokens=False)
    k = _find(probe, R, _lcp(pre, probe))                       # the reply, after the assistant header (not in the question)
    if k < 0:
        return t
    return pre + R + _turn_end(tok, probe, k + len(R))


def chat(tok, msgs, gen):
    if msgs[-1]["role"] == "user" and len(msgs) == 1:
        return _apply(tok, msgs, gen)
    if msgs[-1]["role"] == "assistant":
        return _transcript(tok, msgs)
    # [user, assistant, user], gen=True: the follow-up
    s3 = _apply(tok, msgs, gen)
    t1 = _transcript(tok, msgs[:-1])
    if s3[:len(t1)] == t1:
        return s3                                               # standard prefix behaviour
    R = tok.encode(msgs[-2]["content"], add_special_tokens=False)
    pre = _apply(tok, msgs[:-2], True)
    k = _find(s3, R, _lcp(pre, s3))                             # the reply, after the assistant header
    if k < 0:
        return s3
    end = _turn_end(tok, s3, k + len(R))
    return t1 + s3[k + len(R) + len(end):]
