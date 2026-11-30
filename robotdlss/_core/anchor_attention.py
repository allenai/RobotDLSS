from __future__ import annotations
import torch
import torch.nn.functional as F
from . import content_gate as CG

PROBE = None


def sdpa(q, k, v):
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)


def group_attention(query, key, value, n_txt: int, ctx: dict, layer: int):
    groups = list(ctx["groups"])
    store = ctx["store"]
    parts = [sdpa(query[:, :n_txt], key[:, :n_txt], value[:, :n_txt])] if n_txt else []
    start = n_txt
    for gi, size in enumerate(groups):
        sl = slice(start, start + size)
        k, v = (key[:, sl], value[:, sl])
        if not torch.is_grad_enabled():
            k, v = (k.clone(), v.clone())
        store[gi].setdefault("kv", {})[layer] = (k, v)
        parts.append(sdpa(query[:, sl], key[:, sl], value[:, sl]))
        start += size
    return torch.cat(parts, 1)


def gate_context(hidden, query, ctx: dict, layer: int, n_txt: int):
    out = _gate_groups(hidden, query, ctx, layer, n_txt)
    mem = ctx.get("mem")
    return out if mem is None else gate_memory(out, query, mem, layer)


def gate_memory(hidden, query, mem: dict, layer: int):
    k, v = mem["kv"][layer]
    m = sdpa(query, k.to(query.dtype), v.to(query.dtype))
    g = torch.tanh(mem["beta"][layer]).to(m.dtype).view(1, 1, -1, 1)
    row = mem.get("row")
    if row is not None:
        g = g * row.to(m.dtype).view(-1, 1, 1, 1)
    return hidden + m * g


def _gate_groups(hidden, query, ctx: dict, layer: int, n_txt: int):
    groups = [g["kv"][layer] for g in ctx["kv"] if layer in g.get("kv", {})]
    if not groups:
        return hidden
    k = torch.cat([kv[0] for kv in groups], 1).to(query.dtype)
    v = torch.cat([kv[1] for kv in groups], 1).to(query.dtype)
    c = sdpa(query, k, v)
    g = torch.tanh(ctx["alpha"][layer]).to(c.dtype)
    cg = ctx.get("cgate")
    if cg is None or CG.FLUX_OFF["on"]:
        gated = c * g.view(1, 1, -1, 1)
    else:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
    if PROBE is not None:
        _probe(hidden[:, n_txt:], c[:, n_txt:], g, layer)
    return hidden + gated


@torch.no_grad()
def _probe(own, c, g, layer: int) -> None:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _double_qkv(attn, hidden_states, encoder_hidden_states, image_rotary_emb):
    from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections, apply_rotary_emb

    query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
        attn, hidden_states, encoder_hidden_states
    )
    query = query.unflatten(-1, (attn.heads, -1))
    key = key.unflatten(-1, (attn.heads, -1))
    value = value.unflatten(-1, (attn.heads, -1))
    query = attn.norm_q(query)
    key = attn.norm_k(key)
    if attn.added_kv_proj_dim is not None:
        encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
        encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
        encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
        encoder_query = attn.norm_added_q(encoder_query)
        encoder_key = attn.norm_added_k(encoder_key)
        query = torch.cat([encoder_query, query], dim=1)
        key = torch.cat([encoder_key, key], dim=1)
        value = torch.cat([encoder_value, value], dim=1)
    if image_rotary_emb is not None:
        query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
        key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
    return (query, key, value)


def _base_attention(base, query, key, value, attention_mask):
    from diffusers.models.attention_dispatch import dispatch_attention_fn

    return dispatch_attention_fn(
        query,
        key,
        value,
        attn_mask=attention_mask,
        backend=base._attention_backend,
        parallel_config=base._parallel_config,
    )


class ContextAttnProcessor:
    def __init__(self, base, layer: int):
        if type(base).__name__ != "Flux2AttnProcessor":
            raise TypeError(
                f"stream_cfg context: a double block's processor is {type(base).__name__}, the code copies Flux2AttnProcessor"
            )
        self.base, self.layer = (base, layer)

    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None, ctx=None
    ):
        if ctx is None:
            return self.base(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)
        query, key, value = _double_qkv(attn, hidden_states, encoder_hidden_states, image_rotary_emb)
        n_txt = encoder_hidden_states.shape[1] if encoder_hidden_states is not None else 0
        if ctx["mode"] == "groups":
            hidden_states = group_attention(query, key, value, n_txt, ctx, self.layer)
        else:
            hidden_states = _base_attention(self.base, query, key, value, attention_mask)
            hidden_states = gate_context(hidden_states, query, ctx, self.layer, n_txt)
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)
        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1
            )
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if encoder_hidden_states is not None:
            return (hidden_states, encoder_hidden_states)
        return hidden_states


class ContextParallelAttnProcessor:
    def __init__(self, base, layer: int):
        if type(base).__name__ != "Flux2ParallelSelfAttnProcessor":
            raise TypeError(
                f"stream_cfg context: a single block's processor is {type(base).__name__}, the code copies Flux2ParallelSelfAttnProcessor"
            )
        self.base, self.layer = (base, layer)

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None, ctx=None):
        if ctx is None:
            return self.base(attn, hidden_states, attention_mask, image_rotary_emb)
        from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb

        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1
        )
        query, key, value = qkv.chunk(3, dim=-1)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        n_txt = int(ctx["n_txt"])
        if ctx["mode"] == "groups":
            hidden_states = group_attention(query, key, value, n_txt, ctx, self.layer)
        else:
            hidden_states = _base_attention(self.base, query, key, value, attention_mask)
            hidden_states = gate_context(hidden_states, query, ctx, self.layer, n_txt)
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)
        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        hidden_states = torch.cat([hidden_states, mlp_hidden_states], dim=-1)
        return attn.to_out(hidden_states)


def install(transformer) -> int:
    layer = 0
    for blocks, kind in (
        (transformer.transformer_blocks, ContextAttnProcessor),
        (transformer.single_transformer_blocks, ContextParallelAttnProcessor),
    ):
        for block in blocks:
            inner = getattr(block, "block", block)
            proc = inner.attn.processor
            if not isinstance(proc, (ContextAttnProcessor, ContextParallelAttnProcessor)):
                inner.attn.processor = kind(proc, layer)
            layer += 1
    return layer
