from __future__ import annotations
import torch
import torch.nn.functional as F
from . import head_core as FCORE


class HeadCoreMemory(FCORE.FluxCore):
    def memory_rope(self, h: int, w: int, device, ids_fn) -> tuple:
        key = ("mem", h, w, str(device))
        r = self._rope.get(key)
        if r is None:
            tr = self.tr
            ids = ids_fn()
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
        mem_k: list | None = None,
        mem_v: list | None = None,
        beta=None,
        row=None,
    ):
        if mem_k is None:
            return super().current(hidden, extra, cond, rope, const, ctx_k, ctx_v, n_img)
        Mod, rot = FCORE._mods()
        from . import anchor_attention as TA

        tr = self.tr
        alpha = self.gen.ctx_alpha if getattr(self.gen, "ctx_alpha", None) is not None else None
        h = self._embed(hidden, extra)
        e = const["text"]
        n_txt = e.shape[1]
        layer = 0
        for wr in tr.transformer_blocks:
            blk = wr.block
            mod_img = const["mod_img"]
            if cond is not None:
                mod_img = FCORE._add_offsets(mod_img, wr.head(cond))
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
                out = FCORE._gate(out, q, ctx_k[layer], ctx_v[layer], alpha[layer])
            out = _gate_memory(out, q, mem_k[layer], mem_v[layer], beta[layer], row)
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
                mod = FCORE._add_offsets(mod, offsets)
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
                out = FCORE._gate(out, q, ctx_k[layer], ctx_v[layer], alpha[layer])
            out = _gate_memory(out, q, mem_k[layer], mem_v[layer], beta[layer], row)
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


def _gate_memory(hidden, query, k, v, beta, row):
    from . import anchor_attention as TA

    m = TA.sdpa(query, k.to(query.dtype), v.to(query.dtype))
    g = torch.tanh(beta).to(m.dtype).view(1, 1, -1, 1)
    if row is not None:
        g = g * row.to(m.dtype).view(-1, 1, 1, 1)
    return hidden + m * g
