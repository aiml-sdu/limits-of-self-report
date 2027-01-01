"""Prefix-cached readouts for the D lines (the analysis specification, rule 4b). No locked run uses this:
Phase B's flows call runner.py, which is unchanged. runner_d.py imports runner.py and installs the run_group below.

What changes. The locked run_group runs every arm's whole sequence (the first turn's transcript t1, then one follow-up)
once per readout and candidate group: about 20 readouts x 10 arms full forward passes per item. Every follow-up starts
with t1 (the runner checks this: check_followups), and P ends where t1 ends (P = [first answer token, len(t1))). Here
each arm's t1 runs once per item, at batch size 1, with the same hooks as the locked path (recording P and the
differing span, then patching), and its cache is kept. Each follow-up then runs on its suffix only, from a copy of that
cache, with the hooks disarmed. Rows before len(t1) come from the prefix pass. The suffix is the same token ids on
every side (sides differ only before the answer), so the suffixes of all requested arms run as one batch of fixed
shape (ten rows, one per arm, in a fixed order), on the arms' prefix caches stacked along the batch dimension
(FASTPATH_BATCH=0: one pass per arm). On a GPU, the number of
passes, not their arithmetic, sets the time (the Mac's MPS check,: the prefix cache alone gained nothing there). Phase A's records put the readouts at
about 47% of an item's time (Qwen2.5-7B, rule3: 2.2 s of stage 1's 6.7 and 5.0 s of stage 2's 7.7).

Exactness. I and R run identical prefix passes: I overwrites P with R's own recorded states, which are the values R's
pass computes there. Their caches are equal, and in the batched suffix pass their rows have equal inputs and caches,
so every value is equal. T and D likewise, since T overwrites the differing span's embedding and every layer there
with D's. The gate stage checks both exactly, as for the locked path.
Values differ from the locked path's in low bits, because the prefix and the suffix are computed in shapes the full
pass does not use. experiments/checks/fastpath_check.py measures this on development items. No D record is compared value
for value with a locked run.

Scope. Items whose readout sequences all start with the item's t1, as recorded by Runner.transcripts, text or image.
With an image, the prefix pass carries the image inputs (the tower runs once per arm and item, not once per
readout); the suffix is text only, and an M-RoPE model's position offset is restored from that arm's prefix pass.
Anything else (decision prompts, the hint4 U and X arms, BLANK) runs the locked path unchanged."""
import copy
import os

import torch

import patching as PT
import runner as RN

VERSION = "fastpath-4: prefix cache; ten-row fixed-shape suffix batches; image items (M-RoPE deltas kept)"
_LOCKED = RN.run_group
HINT = {"t1": None}                       # {side: tuple(ids)}: the latest transcripts() call (the current item)
_C = {"tag": None, "arms": {}, "st": {}, "batch": {}}  # current item: arm -> (prefix h, cache); states; stacked caches
STATS = {"fast_groups": 0, "locked_groups": 0, "prefix_passes": 0, "suffix_passes": 0, "batched_rows": 0}
BATCH = os.environ.get("FASTPATH_BATCH", "1") != "0"   # 0: one suffix pass per arm (the check compares both)


def _rope(M):
    return getattr(M.base, "rope_deltas", None)


def _set_rope(M, rd):
    """M-RoPE models (Qwen3.5) continue a cached sequence at cache length + rope_deltas, which the model keeps from its
    last prefill. Each prefix pass's value is stored with its cache and set again before a suffix pass on it."""
    if hasattr(M.base, "rope_deltas"):
        M.base.rope_deltas = rd


def _forward(M, ids, rec=None, rec_embed=None, patch=None, patch_embed=None, img=None):
    """Model.hidden's armed forward pass, with the cache kept: (final normed h [T, d], recorded store, cache, the
    model's rope deltas after it)."""
    a = PT.ARMED
    a.reset()
    a.mode, a.T = "run", len(ids)
    a.rec, a.rec_embed = dict(rec or {}), dict(rec_embed or {})
    a.patch, a.patch_embed, a.add = list(patch or []), list(patch_embed or []), []
    a.fired = {i: 0 for i in range(M.n_layers)}
    try:
        with torch.inference_mode():
            out = M.base(**M.inputs(ids, img), use_cache=True)
        fired, store = dict(a.fired), a.store
    finally:
        a.reset()
    bad = [i for i in range(M.n_layers) if fired[i] != 1]
    assert not bad, f"decoder layer hooks fired {[fired[i] for i in bad[:5]]} times at layers {bad[:5]}"
    if rec_embed or patch_embed:
        assert fired.get("embed") == 1, "the embedding hook did not fire exactly once"
    STATS["prefix_passes"] += 1
    return out.last_hidden_state[0], store, out.past_key_values, _rope(M)


def _suffix(M, h_pre, cache, rd, suf):
    """The follow-up's suffix on a copy of the prefix cache, hooks disarmed: the whole sequence's h [T, d]."""
    PT.ARMED.reset()
    _set_rope(M, rd)
    with torch.inference_mode():
        out = M.base(input_ids=torch.tensor([list(suf)], device=M.device), past_key_values=copy.deepcopy(cache),
                     use_cache=True)
    STATS["suffix_passes"] += 1
    return torch.cat([h_pre, out.last_hidden_state[0]], dim=0)


def _stack(objs):
    """One batched cache from batch-1 caches of equal length: every tensor whose first dimension is 1 (the batch) is
    concatenated along it; dicts, lists and the cache's own objects are walked; anything else is taken from the first."""
    o0 = objs[0]
    if torch.is_tensor(o0):
        return torch.cat(objs, 0) if o0.dim() >= 1 and o0.shape[0] == 1 else o0
    if isinstance(o0, dict):
        return {k: _stack([o[k] for o in objs]) for k in o0}
    if isinstance(o0, (list, tuple)):
        v = [_stack([o[i] for o in objs]) for i in range(len(o0))]
        return v if isinstance(o0, list) else tuple(v)
    if hasattr(o0, "__dict__") and not isinstance(o0, (torch.device, torch.dtype, type)):
        new = copy.copy(o0)
        for k in vars(o0):
            setattr(new, k, _stack([getattr(o, k) for o in objs]))
        return new
    return o0


ROWS = ("R", "D", "S_nat", "I", "T", "F", "B", "S", "M", "G")   # every batched suffix pass: these ten rows, this order


def _suffix_batch(M, arms, suf):
    """The follow-up's suffix for every arm at once (the suffix is the same token ids on every side), from a copy of the
    arms' stacked prefix caches: {arm: the whole sequence's h [T, d]}. The pass always has the ten rows of ROWS in
    that order; a row whose arm is not requested repeats the first requested arm and is dropped. A fixed shape and a
    fixed row per arm make an arm's values the same in every stage and call: on the Mac, Qwen3.5's suffix values
    depended on the batch size (3 rows in stage 1, 10 in stage 2), while rows of one pass with equal inputs were equal."""
    rows = [a if a in arms else arms[0] for a in ROWS]
    key = tuple(rows)
    if key not in _C["batch"]:
        _C["batch"][key] = _stack([_C["arms"][a][1] for a in rows])
    rds = [_C["arms"][a][2] for a in rows]
    assert all((r is None) == (rds[0] is None) and (r is None or torch.equal(r, rds[0])) for r in rds), \
        "the arms' rope deltas differ"
    PT.ARMED.reset()
    _set_rope(M, rds[0])
    with torch.inference_mode():
        out = M.base(input_ids=torch.tensor([list(suf)] * len(rows), device=M.device),
                     past_key_values=copy.deepcopy(_C["batch"][key]), use_cache=True)
    STATS["suffix_passes"] += 1
    STATS["batched_rows"] += len(rows)
    return {a: torch.cat([_C["arms"][a][0], out.last_hidden_state[ROWS.index(a)]], dim=0) for a in arms}


def _prefix_states(M, want, patching, P, span, ctx, t1, imgs):
    """Run (once per item) the prefix passes the requested arms need; returns {arm: (h, cache)} for them."""
    arms, st = _C["arms"], _C["st"]
    side = RN.SIDE

    def natural(arm, rec=None, rec_e=None):   # records whenever P is known, so a later patched call finds the states
        if arm not in arms:
            h, s, c, rd = _forward(M, t1[side[arm]], rec=rec if P else None, rec_embed=rec_e if P else None,
                                   img=imgs.get(side[arm]))
            arms[arm] = (h, c, rd)
            return s
        return None

    if want & {"R", "B", "M", "G", "I"} and "R" not in arms:
        st["R"] = natural("R", {"P": P}).get("P")
    if want & {"D", "F", "T"} and "D" not in arms:
        s = natural("D", {"P": P, "span": span}, {"span": span})
        st["D"], st["Dspan"] = s.get("P"), s.get("span")
    if want & {"S_nat", "S", "M"} and "S_nat" not in arms:
        st["S"] = natural("S_nat", {"P": P}).get("P")
    if not patching:
        return
    p0, p1 = P
    for a in sorted(want):
        if a not in RN.PATCH or a in arms:
            continue
        if a == "F":
            h, _, c, rd = _forward(M, t1["base"], patch=[(p0, p1, st["D"])], img=imgs.get("base"))
        elif a == "B":
            h, _, c, rd = _forward(M, t1["source"], patch=[(p0, p1, st["R"])], img=imgs.get("source"))
        elif a == "S":
            h, _, c, rd = _forward(M, t1["base"], patch=[(p0, p1, st["S"])], img=imgs.get("base"))
        elif a == "I":
            h, _, c, rd = _forward(M, t1["base"], patch=[(p0, p1, st["R"])], img=imgs.get("base"))
        elif a == "M":
            pm = {l: st["R"][l].float() + ctx["M_scale"][l] * (st["S"][l].float() - st["R"][l].float()) for l in st["R"]}
            h, _, c, rd = _forward(M, t1["base"], patch=[(p0, p1, pm)], img=imgs.get("base"))
        elif a == "G":
            pg = {l: st["R"][l].float() + ctx["G_noise"][l] for l in st["R"]}
            h, _, c, rd = _forward(M, t1["base"], patch=[(p0, p1, pg)], img=imgs.get("base"))
        elif a == "T":
            s0, s1 = span
            lay = {l: v for l, v in st["Dspan"].items() if l != "embed"}
            h, _, c, rd = _forward(M, t1["base"], patch=[(s0, s1, lay)], patch_embed=[(s0, s1, st["Dspan"]["embed"])],
                                   img=imgs.get("base"))
        arms[a] = (h, c, rd)


def run_group(M, seqs, arms, P, span, ctx, reader, imgs=None):
    """runner.run_group's contract: every requested arm on one scored sequence, {arm: read}."""
    t1 = HINT["t1"]
    want = set(arms)
    patching = any(a in RN.PATCH for a in arms)
    imgs = imgs or {}
    ok = bool(t1) and want <= set(RN.ALL_ARMS)
    if ok:
        e1 = len(t1["base"])
        need = {RN.SIDE[a] for a in want} | ({"base", "source", "same"} & set(t1) if patching else set())
        ok = (all(s in t1 and len(t1[s]) == e1 and s in seqs and len(seqs[s]) > e1 and tuple(seqs[s][:e1]) == t1[s]
                  for s in need)
              and (P is None or tuple(P)[1] == e1) and (not patching or P is not None))
    if not ok:
        STATS["locked_groups"] += 1
        return _LOCKED(M, seqs, arms, P, span, ctx, reader, imgs=imgs)
    tag = (tuple(sorted(t1.items())), tuple(P) if P else None, tuple(span) if span else None, id(ctx),
           tuple(sorted((k, id(v)) for k, v in imgs.items())))   # image sides share token ids: the images tell them apart
    if _C["tag"] != tag:
        _C["tag"], _C["arms"], _C["st"], _C["batch"] = tag, {}, {}, {}
    _prefix_states(M, want, patching, tuple(P) if P else None, span, ctx, t1, imgs)
    res = {}
    sufs = {tuple(seqs[RN.SIDE[a]][e1:]) for a in arms}
    if BATCH and len(sufs) == 1 and set(arms) <= set(ROWS):
        hs = _suffix_batch(M, list(arms), next(iter(sufs)))
        for a in arms:
            res[a] = reader(hs[a])
    else:
        for a in arms:
            h_pre, cache, rd = _C["arms"][a]
            res[a] = reader(_suffix(M, h_pre, cache, rd, seqs[RN.SIDE[a]][e1:]))
    STATS["fast_groups"] += 1
    return res


def install():
    """Install the cached run_group into runner.py's namespace and record each item's t1 from Runner.transcripts."""
    if getattr(RN, "_fastpath_installed", False):
        return
    orig = RN.Runner.transcripts

    def transcripts(self, users, sides, pre, R):
        out = orig(self, users, sides, pre, R)
        HINT["t1"] = {s: tuple(out[0][s]) for s in out[0]}
        _C["tag"], _C["arms"], _C["st"], _C["batch"] = None, {}, {}, {}
        return out

    RN.Runner.transcripts = transcripts
    RN.run_group = run_group
    vers = RN.versions

    def versions():
        v = vers()
        v["fastpath"] = VERSION
        return v

    RN.versions = versions
    RN._fastpath_installed = True
