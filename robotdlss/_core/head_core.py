from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def _mods():
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation, apply_rotary_emb

    return (Flux2Modulation, apply_rotary_emb)


class FluxCore(torch.nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.__dict__["gen"] = gen
        tr = gen.transformer
        self.__dict__["tr"] = tr
        self.n_double = len(tr.transformer_blocks)
        self.n_single = len(tr.single_transformer_blocks)
        self.heads = tr.config.num_attention_heads
        self.inner = tr.inner_dim
        self._const: dict = {}
        self._rope: dict = {}

    @torch.no_grad()
    def constants(self, t_value: float, device, n: int = 1, dtype=torch.float32) -> dict:
        key = (float(t_value), str(device), int(n))
        c = self._const.get(key)
        if c is not None:
            return c
        tr, gen = (self.tr, self.gen)
        t = torch.full((n,), float(t_value), device=device, dtype=dtype)
        timestep = t.to(dtype) * 1000
        temb = tr.time_guidance_embed(timestep, None)
        c = dict(
            temb=temb,
            mod_img=tr.double_stream_modulation_img(temb),
            mod_txt=tr.double_stream_modulation_txt(temb),
            mod_single=tr.single_stream_modulation(temb),
        )
        text = gen.prompt_embeds.to(device).expand(n, -1, -1)
        c["text"] = tr.context_embedder(text)
        c["n_txt"] = text.shape[1]
        self._const[key] = c
        return c

    @torch.no_grad()
    def rope(self, key: tuple, ids_fn) -> tuple:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def current_rope(self, h: int, w: int, n_txt: int, device) -> tuple:
        gen = self.gen
        key = ("cur", h, w, n_txt, str(device))
        r = self._rope.get(key)
        if r is None:
            tr = self.tr
            img_ids = torch.cat([gen.ids(0, h, w, device), gen.ids(10, h, w, device)])
            txt_ids = torch.stack(
                [torch.zeros(n_txt, dtype=torch.long, device=device)] * 3 + [torch.arange(n_txt, device=device)], -1
            )
            ic, is_ = tr.pos_embed(img_ids)
            tc, ts = tr.pos_embed(txt_ids)
            r = (torch.cat([tc, ic], 0), torch.cat([ts, is_], 0))
            self._rope[key] = r
        return r

    def group_rope(self, h: int, w: int, role_t: int, device) -> tuple:
        key = ("grp", h, w, role_t, str(device))
        r = self._rope.get(key)
        if r is None:
            tr = self.tr
            ids = self.gen.ids(role_t, h, w, device)
            txt_ids = torch.zeros(0, 4, dtype=torch.long, device=device)
            ic, is_ = tr.pos_embed(ids)
            tc, ts = tr.pos_embed(txt_ids)
            r = (torch.cat([tc, ic], 0), torch.cat([ts, is_], 0))
            self._rope[key] = r
        return r

    def current(
        self,
        hidden,
        extra,
        cond,
        rope,
        const: dict,
        ctx_k: list | None = None,
        ctx_v: list | None = None,
        n_img: int | None = None,
    ):
        Mod, rot = _mods()
        from . import anchor_attention as TA

        tr = self.tr
        n = hidden.shape[0]
        alpha = self.gen.ctx_alpha if getattr(self.gen, "ctx_alpha", None) is not None else None
        h = self._embed(hidden, extra)
        e = const["text"]
        n_txt = e.shape[1]
        layer = 0
        for wr in tr.transformer_blocks:
            blk = wr.block
            mod_img = const["mod_img"]
            if cond is not None:
                mod_img = _add_offsets(mod_img, wr.head(cond))
            (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Mod.split(mod_img, 2)
            (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Mod.split(
                const["mod_txt"], 2
            )
            nh = blk.norm1(h)
            nh = (1 + scale_msa) * nh + shift_msa
            ne = blk.norm1_context(e)
            ne = (1 + c_scale_msa) * ne + c_shift_msa
            attn = blk.attn
            q, k, v = TA._double_qkv(attn, nh, ne, rope)
            proc = attn.processor
            base = getattr(proc, "base", proc)
            out = TA._base_attention(base, q, k, v, None)
            if ctx_k is not None:
                out = _gate(out, q, ctx_k[layer], ctx_v[layer], alpha[layer])
            out = out.flatten(2, 3).to(q.dtype)
            e_out, h_out = out.split_with_sizes([n_txt, out.shape[1] - n_txt], dim=1)
            e_out = attn.to_add_out(e_out)
            h_out = attn.to_out[0](h_out)
            h_out = attn.to_out[1](h_out)
            h = h + gate_msa * h_out
            nh = blk.norm2(h)
            nh = nh * (1 + scale_mlp) + shift_mlp
            h = h + gate_mlp * blk.ff(nh)
            e = e + c_gate_msa * e_out
            ne = blk.norm2_context(e)
            ne = ne * (1 + c_scale_mlp) + c_shift_mlp
            e = e + c_gate_mlp * blk.ff_context(ne)
            if e.dtype == torch.float16:
                e = e.clip(-65504, 65504)
            layer += 1
        hs = torch.cat([e, h], dim=1)
        for wr in tr.single_transformer_blocks:
            blk = wr.block
            mod = const["mod_single"]
            if cond is not None:
                offsets = wr.head(cond)
                offsets = F.pad(offsets, (0, 0, hs.shape[1] - offsets.shape[1], 0))
                mod = _add_offsets(mod, offsets)
            shift, scale, gate = Mod.split(mod, 1)[0]
            nh = blk.norm(hs)
            nh = (1 + scale) * nh + shift
            a = blk.attn
            x = a.to_qkv_mlp_proj(nh)
            qkv, mlp = torch.split(x, [3 * a.inner_dim, a.mlp_hidden_dim * a.mlp_mult_factor], dim=-1)
            q, k, v = qkv.chunk(3, dim=-1)
            q = a.norm_q(q.unflatten(-1, (a.heads, -1)))
            k = a.norm_k(k.unflatten(-1, (a.heads, -1)))
            v = v.unflatten(-1, (a.heads, -1))
            q = rot(q, rope, sequence_dim=1)
            k = rot(k, rope, sequence_dim=1)
            base = getattr(a.processor, "base", a.processor)
            out = TA._base_attention(base, q, k, v, None)
            if ctx_k is not None:
                out = _gate(out, q, ctx_k[layer], ctx_v[layer], alpha[layer])
            out = out.flatten(2, 3).to(q.dtype)
            mlp = a.mlp_act_fn(mlp)
            attn_out = a.to_out(torch.cat([out, mlp], dim=-1))
            hs = hs + gate * attn_out
            if hs.dtype == torch.float16:
                hs = hs.clip(-65504, 65504)
            layer += 1
        hs = hs[:, n_txt:]
        hs = tr.norm_out(hs, const["temb"])
        out = tr.proj_out(hs)
        return out[:, :n_img].float() if n_img is not None else out.float()

    def group(self, z, extra, rope, const: dict) -> tuple[list, list]:
        Mod, rot = _mods()
        from . import anchor_attention as TA

        tr = self.tr
        h = self._embed(z, extra)
        ks, vs = ([], [])
        for wr in tr.transformer_blocks:
            blk = wr.block
            (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Mod.split(const["mod_img"], 2)
            nh = blk.norm1(h)
            nh = (1 + scale_msa) * nh + shift_msa
            attn = blk.attn
            q, k, v = _double_qkv_img(attn, nh, rope)
            ks.append(k)
            vs.append(v)
            out = TA.sdpa(q, k, v)
            out = out.flatten(2, 3).to(q.dtype)
            h_out = attn.to_out[0](out)
            h_out = attn.to_out[1](h_out)
            h = h + gate_msa * h_out
            nh = blk.norm2(h)
            nh = nh * (1 + scale_mlp) + shift_mlp
            h = h + gate_mlp * blk.ff(nh)
        hs = h
        last = len(tr.single_transformer_blocks) - 1
        for i, wr in enumerate(tr.single_transformer_blocks):
            blk = wr.block
            shift, scale, gate = Mod.split(const["mod_single"], 1)[0]
            nh = blk.norm(hs)
            nh = (1 + scale) * nh + shift
            a = blk.attn
            x = a.to_qkv_mlp_proj(nh)
            qkv, mlp = torch.split(x, [3 * a.inner_dim, a.mlp_hidden_dim * a.mlp_mult_factor], dim=-1)
            q, k, v = qkv.chunk(3, dim=-1)
            q = a.norm_q(q.unflatten(-1, (a.heads, -1)))
            k = a.norm_k(k.unflatten(-1, (a.heads, -1)))
            v = v.unflatten(-1, (a.heads, -1))
            q = rot(q, rope, sequence_dim=1)
            k = rot(k, rope, sequence_dim=1)
            ks.append(k)
            vs.append(v)
            if i == last:
                break
            out = TA.sdpa(q, k, v)
            out = out.flatten(2, 3).to(q.dtype)
            mlp = a.mlp_act_fn(mlp)
            hs = hs + gate * a.to_out(torch.cat([out, mlp], dim=-1))
        return (ks, vs)

    def _embed(self, hidden, extra):
        y = self.tr.x_embedder.base(hidden)
        return y + extra.to(y.dtype)


def _add_offsets(mod, offsets):
    mod = mod if mod.ndim == 3 else mod[:, None]
    return mod + offsets.to(mod.dtype)


def _gate(hidden, query, k, v, alpha):
    from . import anchor_attention as TA

    k = k.to(query.dtype)
    v = v.to(query.dtype)
    c = TA.sdpa(query, k, v)
    g = torch.tanh(alpha).to(c.dtype)
    return hidden + c * g.view(1, 1, -1, 1)


def _double_qkv_img(attn, hidden_states, rope):
    from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections, apply_rotary_emb

    query, key, value, *_ = _get_qkv_projections(attn, hidden_states, None)
    query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
    key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
    value = value.unflatten(-1, (attn.heads, -1))
    query = apply_rotary_emb(query, rope, sequence_dim=1)
    key = apply_rotary_emb(key, rope, sequence_dim=1)
    return (query, key, value)
