"""The rendering head of a distilled model: FLUX.2 double / single blocks at a reduced size, one Euler step.

The math is the full model's head (head_core.FluxCore with the context and memory gates of anchor_attention /
memory) with the time-step modulations, the output norm's scale / shift and the text fixed to constants (a one-step
renderer only ever runs t = 1 for the rendered frame and t = 0 for the context / memory groups):

  current pass   image tokens (+ source tokens) and the text through every block; each attention also reads the
                 context groups' keys / values (anchor, previous frame: weight tanh(ctx_alpha)) and the memory
                 group's (weight tanh(mem_beta) when the camera's memory bank is not empty)
  group pass     a context or memory group's tokens alone through the blocks (no text, t = 0): its keys / values
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import head_context as FC
from .. import memory as FM
from .config import FluxShape


def _rot(x, rope):
    from diffusers.models.transformers.transformer_flux2 import apply_rotary_emb

    return apply_rotary_emb(x, rope, sequence_dim=1)


def sdpa(q, k, v):
    """(B, S, H, D) layout."""
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def _swiglu(x):
    half = x.shape[-1] // 2
    return F.silu(x[..., :half]) * x[..., half:]


def _ln(x):
    return F.layer_norm(x, (x.shape[-1],), eps=1e-6)


def _rms(d: int) -> nn.Module:
    """FLUX.2's q / k RMSNorm; its weights stay bfloat16 at every speed setting (as in the full model's frozen head)."""
    return nn.RMSNorm(d, eps=1e-6, elementwise_affine=True, dtype=torch.bfloat16)


class DoubleBlock(nn.Module):
    """FLUX.2 double block (image stream; constant text keys / values or a text stream) + its AdaLN head."""

    def __init__(self, s: FluxShape, o_bias: bool, ff_bias: bool):
        super().__init__()
        d, h, hd = s.dim, s.heads, s.head_dim
        self.h, self.hd = h, hd
        self.q, self.k, self.v = (nn.Linear(d, h * hd, bias=False) for _ in range(3))
        self.norm_q, self.norm_k = _rms(hd), _rms(hd)
        self.o = nn.Linear(h * hd, d, bias=o_bias)
        self.ff_in = nn.Linear(d, 2 * s.mlp, bias=False)
        self.ff_out = nn.Linear(s.mlp, d, bias=ff_bias)
        self.head = nn.Linear(s.cond_dim, 6 * d)
        self.text = s.text
        if s.text == "stream":
            self.aq, self.ak, self.av = (nn.Linear(d, h * hd, bias=False) for _ in range(3))
            self.norm_aq, self.norm_ak = _rms(hd), _rms(hd)
            self.ao = nn.Linear(h * hd, d, bias=False)
            self.fc_in = nn.Linear(d, 2 * s.text_mlp, bias=False)
            self.fc_out = nn.Linear(s.text_mlp, d, bias=False)
        else:
            self.register_buffer("txt_k", torch.zeros(1, s.n_text, h, hd))
            self.register_buffer("txt_v", torch.zeros(1, s.n_text, h, hd))

    def qkv(self, nh, rope):
        q = self.norm_q(self.q(nh).unflatten(-1, (self.h, self.hd)))
        k = self.norm_k(self.k(nh).unflatten(-1, (self.h, self.hd)))
        v = self.v(nh).unflatten(-1, (self.h, self.hd))
        return _rot(q, rope), _rot(k, rope), v

    def forward(self, h, e, mod_img, mod_txt, cond, rope_img, rope_txt, gates):
        mod = mod_img[:, None] if cond is None else mod_img[:, None] + self.head(cond).to(mod_img.dtype)
        sh1, sc1, g1, sh2, sc2, g2 = mod.chunk(6, -1)
        q, k, v = self.qkv(_ln(h) * (1 + sc1) + sh1, rope_img)
        n_txt = 0
        if self.text == "stream":
            ch1, cs1, cg1, ch2, cs2, cg2 = mod_txt[:, None].chunk(6, -1)
            ne = _ln(e) * (1 + cs1) + ch1
            eq = _rot(self.norm_aq(self.aq(ne).unflatten(-1, (self.h, self.hd))), rope_txt)
            ek = _rot(self.norm_ak(self.ak(ne).unflatten(-1, (self.h, self.hd))), rope_txt)
            ev = self.av(ne).unflatten(-1, (self.h, self.hd))
            n_txt = e.shape[1]
            q, k, v = torch.cat([eq, q], 1), torch.cat([ek, k], 1), torch.cat([ev, v], 1)
        else:
            n = h.shape[0]
            k = torch.cat([self.txt_k.to(k.dtype).expand(n, -1, -1, -1), k], 1)
            v = torch.cat([self.txt_v.to(v.dtype).expand(n, -1, -1, -1), v], 1)
        out = gates(sdpa(q, k, v), q)
        if n_txt:
            e_out, out = out[:, :n_txt], out[:, n_txt:]
        h = h + g1 * self.o(out.flatten(2, 3).to(h.dtype))
        h = h + g2 * self.ff_out(_swiglu(self.ff_in(_ln(h) * (1 + sc2) + sh2)))
        if n_txt:
            e = e + cg1 * self.ao(e_out.flatten(2, 3).to(e.dtype))
            e = e + cg2 * self.fc_out(_swiglu(self.fc_in(_ln(e) * (1 + cs2) + ch2)))
        return h, e

    def group(self, h, mod0, rope):
        """Context / memory group pass (no text, no cond, t = 0 modulation) -> (h, k, v)."""
        sh1, sc1, g1, sh2, sc2, g2 = mod0[:, None].chunk(6, -1)
        q, k, v = self.qkv(_ln(h) * (1 + sc1) + sh1, rope)
        h = h + g1 * self.o(sdpa(q, k, v).flatten(2, 3).to(h.dtype))
        h = h + g2 * self.ff_out(_swiglu(self.ff_in(_ln(h) * (1 + sc2) + sh2)))
        return h, k, v


class SingleBlock(nn.Module):
    """FLUX.2 single block (fused q / k / v / SwiGLU projection, fused output) + its AdaLN head."""

    def __init__(self, s: FluxShape, o_bias: bool):
        super().__init__()
        d, h, hd = s.dim, s.heads, s.head_dim
        self.h, self.hd, self.m = h, hd, s.mlp
        self.qkvm = nn.Linear(d, 3 * h * hd + 2 * s.mlp, bias=False)
        self.o = nn.Linear(h * hd + s.mlp, d, bias=o_bias)
        self.norm_q, self.norm_k = _rms(hd), _rms(hd)
        self.head = nn.Linear(s.cond_dim, 3 * d)

    def qkvm_split(self, nh, rope):
        x = self.qkvm(nh)
        inner = self.h * self.hd
        q, k, v, mlp = x.split([inner, inner, inner, 2 * self.m], -1)
        q = _rot(self.norm_q(q.unflatten(-1, (self.h, self.hd))), rope)
        k = _rot(self.norm_k(k.unflatten(-1, (self.h, self.hd))), rope)
        return q, k, v.unflatten(-1, (self.h, self.hd)), mlp

    def forward(self, hs, mod_single, cond, n_txt, rope, gates):
        mod = mod_single[:, None]
        if cond is not None:
            off = self.head(cond).to(mod.dtype)
            mod = mod + F.pad(off, (0, 0, hs.shape[1] - off.shape[1], 0))
        sh, sc, g = mod.chunk(3, -1)
        q, k, v, mlp = self.qkvm_split(_ln(hs) * (1 + sc) + sh, rope)
        out = gates(sdpa(q, k, v), q)
        return hs + g * self.o(torch.cat([out.flatten(2, 3).to(hs.dtype), _swiglu(mlp)], -1))

    def group(self, hs, mod0, rope, last: bool = False):
        sh, sc, g = mod0[:, None].chunk(3, -1)
        q, k, v, mlp = self.qkvm_split(_ln(hs) * (1 + sc) + sh, rope)
        if last:
            return hs, k, v
        return hs + g * self.o(torch.cat([sdpa(q, k, v).flatten(2, 3).to(hs.dtype), _swiglu(mlp)], -1)), k, v


class DistilledFlux(nn.Module):
    """The distilled rendering head.  Parameter names follow the exported weights file (``generator.*``)."""

    def __init__(self, s: FluxShape, memory_cfg: dict | None):
        super().__init__()
        from diffusers.models.transformers.transformer_flux2 import Flux2PosEmbed

        self.shape = s
        d = s.dim
        L = s.n_layers
        o_bias = list(s.o_bias) or [True] * L
        ff_bias = list(s.ff_bias) or [True] * s.double
        self.dbl = nn.ModuleList(DoubleBlock(s, o_bias[i], ff_bias[i]) for i in range(s.double))
        self.sgl = nn.ModuleList(SingleBlock(s, o_bias[s.double + j]) for j in range(s.single))
        self.kv_embedder = nn.Linear(s.latent, d, bias=False)
        chan = s.source == "channels"
        self.x_embedder = nn.Linear(2 * s.latent if chan else s.latent, d, bias=False)
        if s.source == "tokens+channels":
            self.src_chan = nn.Linear(s.latent, d, bias=False)
        if s.source_embedder:
            self.src_embedder = nn.Linear(s.latent, d, bias=False)
        self.proj_out = nn.Linear(d, s.latent, bias=False)
        self.feat_target = nn.Sequential(nn.LayerNorm(s.feat_dim), nn.Linear(s.feat_dim, d))
        self.feat_source = nn.Sequential(nn.LayerNorm(s.feat_dim), nn.Linear(s.feat_dim, d))
        self.mask_embed = nn.Conv2d(2, d, 16, 16)
        self.aligned_embed = nn.Linear(s.latent, d)
        self.block_cond = nn.ModuleDict(dict(norm=nn.LayerNorm(s.feat_dim), feat=nn.Linear(s.feat_dim, s.cond_dim),
                                             mask=nn.Linear(2, s.cond_dim)))
        f = 2 * s.context_freqs
        self.ctx_dt, self.ctx_level = nn.Linear(f, d), nn.Linear(f, d)
        self.ctx_role = nn.Parameter(torch.zeros(len(FC.ROLES), d))
        self.ctx_alpha = nn.Parameter(torch.zeros(L, s.heads))
        self.mem_beta = nn.Parameter(torch.zeros(L, s.heads))
        self.mem_reader = None
        if memory_cfg:
            mc = FM.config({k: v for k, v in memory_cfg.items()})
            self.mem_reader = FM.MemoryReader(mc, d, 1.0, s.latent)
        self.pos_embed = Flux2PosEmbed(theta=s.rope_theta, axes_dim=list(s.rope_axes))
        self.txt = nn.Parameter(torch.zeros(1, s.n_text, d))
        for name, n in (("mod_img1", 6), ("mod_txt1", 6), ("mod_single1", 3), ("out_scale1", 1), ("out_shift1", 1),
                        ("mod_img0", 6), ("mod_single0", 3)):
            self.register_buffer(name, torch.zeros(1, n * d))

    # ------------------------------------------------------------------------------------------------ helpers
    @property
    def chcat(self) -> bool:
        return self.shape.source == "channels"

    @staticmethod
    def ids(t: int, h: int, w: int, device):
        y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        return torch.stack([torch.full_like(y, t), y, x, torch.zeros_like(y)], -1).reshape(h * w, 4)

    def rope(self, ids):
        return self.pos_embed(ids)

    def context_extra(self, role: str, dt, level, L: int, device) -> torch.Tensor:
        """The embedding added to a context group's tokens (role, its age ``dt`` in s, its noise level), (1, L, D)."""
        e = self.ctx_role[FC.ROLES.index(role)]
        lv = torch.as_tensor(level, dtype=torch.float32, device=device).reshape(-1).expand(1)
        e = e[None] + self.ctx_level(FC.fourier(lv, self.shape.context_freqs, 0.05, 2.0))
        if role != "anchor":
            dd = torch.as_tensor(dt, dtype=torch.float32, device=device).reshape(-1).expand(1)
            e = e + self.ctx_dt(FC.fourier(dd.abs(), self.shape.context_freqs, 1 / 30, 30.0))
        return e[:, None].expand(1, L, -1)

    def gates(self, layer, kv_groups, mem):
        alpha, beta = self.ctx_alpha[layer], self.mem_beta[layer]

        def fn(out, q):
            ks = [g["kv"][layer] for g in kv_groups if layer in g["kv"]]
            if ks:
                k = torch.cat([x[0] for x in ks], 1).to(q.dtype)
                v = torch.cat([x[1] for x in ks], 1).to(q.dtype)
                c = sdpa(q, k, v)
                out = out + c * torch.tanh(alpha).to(c.dtype).view(1, 1, -1, 1)
            if mem is not None and layer in mem["kv"]:
                k, v = mem["kv"][layer]
                m_ = sdpa(q, k.to(q.dtype), v.to(q.dtype))
                g = torch.tanh(beta).to(m_.dtype).view(1, 1, -1, 1) * mem["row"].to(m_.dtype).view(-1, 1, 1, 1)
                out = out + m_ * g
            return out

        return fn


# ================================================================================================ the passes
def current_pass(gen: DistilledFlux, hidden, cond, kv_groups, mem, ropes):
    """The rendered frame: tokens (1, L_seq, D) -> velocity (1, L_seq, latent) (``ropes`` = (image, text, full))."""
    rope_img, rope_txt, rope_full = ropes
    n = hidden.shape[0]
    n_txt = gen.txt.shape[1]
    hid = hidden
    e = gen.txt.expand(n, -1, -1).to(hid.dtype)
    nd = len(gen.dbl)
    stream = gen.shape.text == "stream"
    for i, blk in enumerate(gen.dbl):
        g = gen.gates(i, kv_groups, mem)
        if stream:
            hid, e = blk(hid, e, gen.mod_img1, gen.mod_txt1, cond, rope_img, rope_txt, g)
        else:
            hid, _ = blk(hid, None, gen.mod_img1, None, cond, rope_img, None, g)
    if not stream:
        e = gen.txt.expand(n, -1, -1).to(hid.dtype)
    hs = torch.cat([e.to(hid.dtype), hid], 1)
    for j, blk in enumerate(gen.sgl):
        hs = blk(hs, gen.mod_single1, cond, n_txt, rope_full, gen.gates(nd + j, kv_groups, mem))
    hs = hs[:, n_txt:]
    hs = _ln(hs) * (1 + gen.out_scale1[:, None]) + gen.out_shift1[:, None]
    return gen.proj_out(hs).float()


def group_pass(gen: DistilledFlux, z, extra, rope) -> dict:
    """A context / memory group: tokens (1, L, latent) + embedding extra -> {layer: (k, v)}."""
    h = gen.kv_embedder(z.to(gen.kv_embedder.weight.dtype)) + extra.to(torch.float32)
    h = h.to(z.dtype) if not torch.is_autocast_enabled() else h
    out = {}
    nd = len(gen.dbl)
    for i, blk in enumerate(gen.dbl):
        h, k, v = blk.group(h, gen.mod_img0, rope)
        out[i] = (k, v)
    last = nd + len(gen.sgl) - 1
    for j, blk in enumerate(gen.sgl):
        h, k, v = blk.group(h, gen.mod_single0, rope, nd + j == last)
        out[nd + j] = (k, v)
    return out


def read_memory(reader, mem: dict, src_in, grid, q_pos):
    """The memory reader's forward with the query cells' positions given (``q_pos`` (M, 2), made once per clip)."""
    n, _, inner = src_in.shape
    h, w = grid
    fmap = src_in.transpose(1, 2).reshape(n, inner, h, w).float()
    q_src = F.adaptive_avg_pool2d(fmap, reader.cfg.queries).flatten(2).transpose(1, 2)
    q = reader.query[None] + reader.q_in(reader.q_norm(q_src)) + reader.pos(FM.fourier2d(q_pos))[None]
    kv = reader.z_in(mem["z"]) + reader.pos(FM.fourier2d(mem["pos"])) + reader.entry(mem["feat"])
    for block in reader.blocks:
        q = block(q, kv, mem["mask"])
    return reader.out(reader.out_norm(q))
