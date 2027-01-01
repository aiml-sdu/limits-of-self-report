"""Attention knockout for Q2 (the experimental specification).

A knockout (r0, c0, c1) keeps every row t >= r0 from receiving positions [c0, c1), in one full forward pass; rows < r0
are computed as in the standard run. Geva et al. (EMNLP 2023) close attention edges with the attention mask. Two layer
kinds need two forms:
- attention layers (all eight P-core models): an additive 4D mask passed through Model.inputs (patching.py and the
  model code are imported unchanged; only this instance's inputs() is wrapped). "causal" passes the plain causal mask
  as a 4D mask: the check that the mask path itself changes nothing.
- gated delta-net layers (Qwen3.5: 24 of its 32 layers are linear attention, a recurrence no mask reaches): for rows
  >= r0 the layer's output is recomputed on the sequence with positions [c0, c1) removed, so their causal convolution
  and the recurrent state see only the kept positions; rows < r0 keep the full computation. This replaces the layer's
  forward on this instance only, with the same projections and the same kernels as transformers' own forward
  (transformers/models/qwen3_5/modeling_qwen3_5.py, Qwen3_5GatedDeltaNet.forward, 5.22.1), for full-sequence calls
  without a cache, the only calls made here.
Known answers that check it (q2_route.py runs them on every item): the "causal" path equals the standard run; a block
with r0 = T (nothing blocked) equals the standard run, which checks the delta-net reimplementation; and under K1 the
same-decision patch at P equals the same-decision run (nothing but P can carry the difference)."""
import sys

import torch
import torch.nn.functional as F

KO = {"block": None}   # None: standard run; "causal": the 4D causal mask alone; (r0, c0, c1): the knockout


def _attn_mask(T, dt, device):
    neg = torch.finfo(dt).min
    m = torch.triu(torch.full((T, T), neg, dtype=dt), 1)
    b = KO["block"]
    if b != "causal":
        r0, c0, c1 = b
        m[r0:, c0:c1] = neg
    return m[None, None].to(device)


def _delta_core(layer, mod, x):
    """The gated delta rule's output [B, L, Hv, dv] for hidden states x [B, L, d], as Qwen3_5GatedDeltaNet.forward
    computes it without a cache."""
    B, L, _ = x.shape
    qkv = layer.in_proj_qkv(x).transpose(1, 2)
    qkv = mod.causal_conv1d_fn(qkv, layer.conv1d.weight.squeeze(1), layer.conv1d.bias, activation=layer.activation)
    qkv = qkv.transpose(1, 2)
    q, k, v = torch.split(qkv, [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1)
    q = q.reshape(B, L, -1, layer.head_k_dim)
    k = k.reshape(B, L, -1, layer.head_k_dim)
    v = v.reshape(B, L, -1, layer.head_v_dim)
    beta = layer.in_proj_b(x).sigmoid()
    g = -layer.A_log.float().exp() * F.softplus(layer.in_proj_a(x).float() + layer.dt_bias)
    if layer.num_v_heads // layer.num_k_heads > 1:
        q = q.repeat_interleave(layer.num_v_heads // layer.num_k_heads, dim=2)
        k = k.repeat_interleave(layer.num_v_heads // layer.num_k_heads, dim=2)
    out, _ = mod.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False,
                                              use_qk_l2norm_in_kernel=True, cu_seqlens=None)
    return out


def _delta_forward(layer, orig, mod):
    def forward(hidden_states, cache_params=None, attention_mask=None, **kw):
        b = KO["block"]
        if b is None or b == "causal" or cache_params is not None:
            return orig(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kw)
        assert attention_mask is None, "a padding mask reached a gated delta-net layer under a knockout"
        r0, c0, c1 = b
        B, T, _ = hidden_states.shape
        keep = torch.tensor([i for i in range(T) if not c0 <= i < c1], device=hidden_states.device)
        late = keep >= r0
        out = _delta_core(layer, mod, hidden_states)
        if bool(late.any()):
            out = out.clone()
            out[:, keep[late]] = _delta_core(layer, mod, hidden_states[:, keep])[:, late]
        z = layer.in_proj_z(hidden_states).reshape(-1, layer.head_v_dim)
        o = layer.norm(out.reshape(-1, layer.head_v_dim), z).reshape(B, T, -1)
        return layer.out_proj(o)
    return forward


def install(M):
    """Arms the knockout on a patching.Model instance. Returns the number of gated delta-net layers replaced."""
    dt = next(M.base.parameters()).dtype
    inputs0 = M.inputs

    def inputs(ids, img=None):
        kw = inputs0(ids, img)
        if KO["block"] is not None:
            kw["attention_mask"] = _attn_mask(len(ids), dt, M.device)
        return kw

    M.inputs = inputs
    n = 0
    for mod_ in M.model.modules():
        if type(mod_).__name__.endswith("GatedDeltaNet"):
            src = sys.modules[type(mod_).__module__]
            mod_.forward = _delta_forward(mod_, mod_.forward, src)   # an instance attribute: this model only
            n += 1
    return n


def hidden(M, ids, block, **kw):
    """M.hidden under a knockout (None: the standard run)."""
    KO["block"] = block
    try:
        return M.hidden(ids, **kw)
    finally:
        KO["block"] = None
