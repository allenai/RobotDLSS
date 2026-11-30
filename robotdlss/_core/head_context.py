from __future__ import annotations
import dataclasses
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import head as FG
from . import anchor_attention as TA

ROLES = ("anchor", "prev", "prev2")
ROLE_T = {"anchor": 20, "prev": 30, "prev2": 40}


@dataclasses.dataclass
class ContextConfig:
    enabled: bool = False
    alpha_init: float = 0.0
    freqs: int = 8
    ref_timestep: float = 0.0
    content_gate: bool = False


def fourier(x, n: int, lo: float, hi: float):
    periods = torch.logspace(math.log10(lo), math.log10(hi), n, device=x.device)
    a = 2 * math.pi * x.float()[:, None] / periods[None]
    return torch.cat([a.sin(), a.cos()], -1)


class ContextFluxGenerator(FG.FluxGenerator):
    def __init__(self, cfg: FG.FluxConfig, ctx: ContextConfig | None = None):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def _setup_context(self) -> None:
        tr = self.transformer
        inner, heads = (tr.inner_dim, tr.config.num_attention_heads)
        n_layers = TA.install(tr)
        f = 2 * self.ctx_cfg.freqs
        self.ctx_role = nn.Parameter(torch.zeros(len(ROLES), inner))
        self.ctx_dt = nn.Linear(f, inner)
        self.ctx_level = nn.Linear(f, inner)
        for layer in (self.ctx_dt, self.ctx_level):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.ctx_alpha = nn.Parameter(torch.full((n_layers, heads), float(self.ctx_cfg.alpha_init)))
        if self.ctx_cfg.content_gate:
            self._setup_cgate()

    def _setup_cgate(self) -> None:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def forward(
        self,
        src_rgb,
        feat,
        grid,
        steps=None,
        noise=None,
        infill=None,
        aligned=None,
        aligned_valid=None,
        inst=None,
        prompt=None,
        bind=None,
        context=None,
        cached=None,
        store=None,
        return_tokens: bool = False,
        memory=None,
    ):
        if not context and (not cached) and (not memory) and (not return_tokens):
            return super().forward(
                src_rgb, feat, grid, steps, noise, infill, aligned, aligned_valid, inst, prompt, bind
            )
        if (context or cached) and (not self.ctx_cfg.enabled):
            raise RuntimeError("context given to a generator without stream_cfg.temporal (ContextConfig.enabled false)")
        image, stats, tokens = self._forward_context(
            src_rgb,
            feat,
            grid,
            steps,
            noise,
            infill,
            aligned,
            aligned_valid,
            inst,
            prompt,
            bind,
            context or [],
            cached or [],
            store,
            memory,
        )
        return (image, stats, tokens) if return_tokens else (image, stats)

    def context_extra(self, group: dict, n: int, L: int, device) -> torch.Tensor:
        role = self.ctx_role[ROLES.index(group["role"])]
        level = torch.as_tensor(group.get("level", 1.0), dtype=torch.float32, device=device).reshape(-1).expand(n)
        e = role[None] + self.ctx_level(fourier(level, self.ctx_cfg.freqs, 0.05, 2.0))
        if group["role"] != "anchor":
            dt = torch.as_tensor(group.get("dt", 0.0), dtype=torch.float32, device=device).reshape(-1).expand(n)
            e = e + self.ctx_dt(fourier(dt.abs(), self.ctx_cfg.freqs, 1 / 30, 30.0))
        return e[:, None].expand(n, L, -1)

    def _forward_context(
        self,
        src_rgb,
        feat,
        grid,
        steps,
        noise,
        infill,
        aligned,
        aligned_valid,
        inst,
        prompt,
        bind,
        context,
        cached,
        store,
        memory=None,
    ):
        cfg = self.cfg
        n, _, height, width = src_rgb.shape
        m = cfg.multiple
        pad_h, pad_w = (-height % m, -width % m)
        pixels = F.pad(src_rgb.float() * 2 - 1, (0, pad_w, 0, pad_h), mode="replicate")
        z_src = self.encode(pixels)
        _, c, h, w = z_src.shape
        feat = feat.transpose(1, 2).reshape(n, feat.shape[-1], *grid)
        if (h, w) != tuple(grid):
            feat = F.pad(feat, (0, w - grid[1], 0, h - grid[0]), mode="replicate")
        feat = feat.flatten(2).transpose(1, 2)
        src_tokens = z_src.flatten(2).transpose(1, 2)
        if cfg.inst_dim > 0:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        device = src_tokens.device
        if noise is not None:
            x = noise.to(src_tokens.dtype)
        else:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        n_img = x.shape[1]
        extra = [
            self.feat_target(feat.float())
            if self.feat_target is not None
            else torch.zeros(n, n_img, self.transformer.inner_dim, device=device)
        ]
        img_ids = [self.ids(0, h, w, device)]
        if cfg.source_tokens:
            extra.append(
                self.feat_source(feat.float())
                if self.feat_source is not None
                else torch.zeros(n, n_img, self.transformer.inner_dim, device=device)
            )
            img_ids.append(self.ids(10, h, w, device))
        if self.inst_target is not None:
            extra[0] = extra[0] + self.inst_target(inst).to(extra[0].dtype)
        if self.inst_source is not None:
            extra[1] = extra[1] + self.inst_source(inst).to(extra[1].dtype)
        if self.mask_embed is not None:
            zeros = torch.zeros(n, 1, height, width, device=device)
            mm = torch.cat(
                [
                    infill.float() if infill is not None else zeros,
                    aligned_valid.float() if aligned_valid is not None else zeros,
                ],
                1,
            )
            mm = F.pad(mm, (0, pad_w, 0, pad_h))
            m_tok = self.mask_embed(mm).flatten(2).transpose(1, 2)
            extra = [e + m_tok.to(e.dtype) for e in extra]
            if aligned is not None and aligned_valid is not None and bool(aligned_valid.any()):
                a_pix = F.pad(aligned.float() * 2 - 1, (0, pad_w, 0, pad_h), mode="replicate")
                a_tok = self.encode(a_pix).flatten(2).transpose(1, 2)
                cover = F.avg_pool2d(mm[:, 1:2], 16).flatten(1)[..., None]
                extra[0] = extra[0] + (self.aligned_embed(a_tok) * cover).to(extra[0].dtype)
            elif self.aligned_embed is not None:
                extra[0] = extra[0] + 0.0 * (self.aligned_embed.weight.sum() + self.aligned_embed.bias.sum())
        img_ids = torch.cat(img_ids)
        text = self.prompt_embeds.expand(n, -1, -1) if prompt is None else prompt.to(self.prompt_embeds.dtype)
        kv = list(cached)
        if context:
            groups = self._group_pass(context, n, h, w, text, device, extra[0].dtype, src_tokens.dtype)
            kv += groups
            if store is not None:
                store.extend(groups)
        mem = None
        if memory:
            reader = getattr(self, "mem_reader", None)
            if reader is None:
                raise RuntimeError(
                    "memory given to a generator without the long-term FLUX memory (flux_memory.install)"
                )
            mem = reader.flux_kv(self, memory, src_tokens, extra[-1], (h, w), text, device, src_tokens.dtype)
        if self.bind is not None:
            codes = bind if bind is not None else text.new_zeros(n, text.shape[1], self.cfg.bind_dim)
            self._bind_extra = self.bind(codes.to(self.bind.weight.dtype))
        txt_ids = torch.stack(
            [torch.zeros(text.shape[1], dtype=torch.long, device=device)] * 3
            + [torch.arange(text.shape[1], device=device)],
            -1,
        )
        self.transformer.x_embedder.extra = torch.cat(extra, 1)
        attention_kwargs = {}
        if self.block_cond is not None:
            bc = self.block_cond
            if self.mask_embed is not None:
                mask_share = F.avg_pool2d(mm.float(), 16).flatten(2).transpose(1, 2)
            else:
                mask_share = feat.new_zeros(n, feat.shape[1], 2)
            cond = F.silu(bc["feat"](bc["norm"](feat.float())) + bc["mask"](mask_share.float()))
            attention_kwargs[FG.COND_KEY] = torch.cat([cond, cond], 1) if cfg.source_tokens else cond
            if cfg.inst_dim > 0:
                sc = self.src_cond
                cond2 = F.silu(
                    sc["inst"](sc["inst_norm"](inst))
                    + sc["tok"](sc["tok_norm"](src_tokens.float()))
                    + sc["mask"](mask_share.float())
                )
                attention_kwargs[FG.COND2_KEY] = torch.cat([cond2, cond2], 1) if cfg.source_tokens else cond2
        if kv or mem is not None:
            attention_kwargs["ctx"] = dict(mode="gate", kv=kv, alpha=self.ctx_alpha, n_txt=text.shape[1])
            if mem is not None:
                attention_kwargs["ctx"]["mem"] = mem
            if getattr(self, "cgate_w", None) is not None:
                attention_kwargs["ctx"].update(
                    cgate=(self.cgate_w, self.cgate_v, self.cgate_b), labels=self.__dict__.get("_cgate_labels")
                )
        sigmas = self.sigmas(steps or cfg.steps, n_img)
        try:
            for sigma, sigma_next in zip(sigmas[:-1], sigmas[1:]):
                hidden = torch.cat([x, src_tokens], 1) if cfg.source_tokens else x
                t = torch.full((n,), sigma, device=device, dtype=x.dtype)
                v = self.transformer(
                    hidden_states=hidden,
                    timestep=t,
                    encoder_hidden_states=text,
                    txt_ids=txt_ids,
                    img_ids=img_ids,
                    guidance=None,
                    return_dict=False,
                    joint_attention_kwargs=dict(attention_kwargs) if attention_kwargs else None,
                )[0][:, :n_img].float()
                x = x.float() + (sigma_next - sigma) * v
        finally:
            self.transformer.x_embedder.extra = None
            self._bind_extra = None
        z0 = x.transpose(1, 2).reshape(n, c, h, w)
        image = self.decode(z0)
        stats = dict(x0_std=float(z0.detach().std()), z_std=float(z_src.std()))
        return (((image + 1) / 2)[..., :height, :width], stats, z0.flatten(2).transpose(1, 2))

    def _group_pass(self, context: list, n: int, h: int, w: int, text, device, extra_dtype, dtype) -> list:
        tokens, extras, ids, sizes = ([], [], [], [])
        for g in context:
            z = g["z"].to(dtype)
            if z.shape[1] != h * w:
                raise ValueError(f"context group {g['role']}: {z.shape[1]} tokens, the view has {h * w}")
            tokens.append(z)
            extras.append(self.context_extra(g, n, h * w, device).to(extra_dtype))
            ids.append(self.ids(ROLE_T[g["role"]], h, w, device))
            sizes.append(h * w)
        records = [{"role": g["role"]} for g in context]
        empty = text[:, :0]
        txt_ids = torch.zeros(0, 4, dtype=torch.long, device=device)
        t = torch.full((n,), float(self.ctx_cfg.ref_timestep), device=device, dtype=dtype)
        bind, self._bind_extra = (getattr(self, "_bind_extra", None), None)
        self.transformer.x_embedder.extra = torch.cat(extras, 1)
        try:
            self.transformer(
                hidden_states=torch.cat(tokens, 1),
                timestep=t,
                encoder_hidden_states=empty,
                txt_ids=txt_ids,
                img_ids=torch.cat(ids),
                guidance=None,
                return_dict=False,
                joint_attention_kwargs={"ctx": dict(mode="groups", groups=sizes, n_txt=0, store=records)},
            )
        finally:
            self.transformer.x_embedder.extra = None
            self._bind_extra = bind
        return records


def upgrade(gen: FG.FluxGenerator, ctx: ContextConfig) -> FG.FluxGenerator:
    if not isinstance(gen, ContextFluxGenerator):
        gen.__class__ = ContextFluxGenerator
    gen.ctx_cfg = ctx
    if ctx.enabled and (not hasattr(gen, "ctx_alpha")):
        gen._setup_context()
    else:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
    return gen
