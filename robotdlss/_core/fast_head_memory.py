from __future__ import annotations
import torch
import torch.nn.functional as F
from . import fast_head as FGEN
from . import head_core_memory as HCM


class FastHeadMemory(FGEN.FastGenerator):
    def __init__(self, gen, cfg: FGEN.FastConfig):
        if cfg.flux_backend != "torch":
            raise NotImplementedError("long-term fast path: FLUX through torch (eager / CUDA graphs / torch.compile)")
        super().__init__(gen, cfg)
        self.core = HCM.HeadCoreMemory(gen)
        pool = torch.cuda.graph_pool_handle() if cfg.graphs and torch.cuda.is_available() else None
        cur, grp = (self._current_mem, self._mem_group)
        if cfg.compile:
            cur = torch.compile(cur, mode=cfg.compile, dynamic=False)
            grp = torch.compile(grp, mode=cfg.compile, dynamic=False)
        eager = lambda f: lambda *a, key=None: f(*a)
        self.run_current_mem = FGEN.Graphed(cur, "current_mem", pool) if cfg.graphs else eager(cur)
        self.run_mem_group = FGEN.Graphed(grp, "mem_group", pool) if cfg.graphs else eager(grp)
        self._zeros = {}
        self._qpos = {}
        self.mem_calls = 0

    def _current_mem(self, hidden, extra, cond, beta, row, *kv):
        n, L2 = hidden.shape[:2]
        h, w, n_txt = self._hw
        nl = self.core.n_double + self.core.n_single
        const = self.core.constants(1.0, hidden.device, n)
        rope = self.core.current_rope(h, w, n_txt, hidden.device)
        ctx, mem = (kv[: -2 * nl], kv[-2 * nl :])
        if ctx:
            groups = [ctx[i : i + 2 * nl] for i in range(0, len(ctx), 2 * nl)]
            ks = [torch.cat([g[i] for g in groups], 1) if len(groups) > 1 else groups[0][i] for i in range(nl)]
            vs = [
                torch.cat([g[nl + i] for g in groups], 1) if len(groups) > 1 else groups[0][nl + i] for i in range(nl)
            ]
        else:
            ks = vs = None
        return self.core.current(
            hidden,
            extra,
            cond,
            rope,
            const,
            ks,
            vs,
            n_img=L2 // 2,
            mem_k=list(mem[:nl]),
            mem_v=list(mem[nl:]),
            beta=beta,
            row=row,
        )

    def _mem_group(self, z, extra):
        h, w = self._mhw
        n = z.shape[0]
        const = self.core.constants(float(self.gen.ctx_cfg.ref_timestep), z.device, n)
        reader = self.gen.mem_reader
        rope = self.core.memory_rope(h, w, z.device, lambda: reader.rope_ids(h, w, z.device))
        ks, vs = self.core.group(z, extra, rope, const)
        return tuple(ks) + tuple(vs)

    def zeros(self, n: int, m: int, c: int, device, dtype):
        key = (n, m, c, str(device), dtype)
        z = self._zeros.get(key)
        if z is None:
            z = torch.zeros(n, m, c, device=device, dtype=dtype)
            self._zeros[key] = z
        return z

    def memory_kv(self, memory, src_tokens, src_extra, h: int, w: int, n: int, device):
        gen = self.gen
        reader = gen.mem_reader
        first = memory[0] if memory else None
        if isinstance(first, dict) and "_fast" in first:
            mem = first["_fast"]
        else:
            mem = reader.collate(memory, device, (h, w))
        if mem is None:
            return None
        base = gen.transformer.x_embedder.base
        src_in = base(src_tokens.to(base.weight.dtype)).float() + src_extra.float()
        qk = (h, w, str(device))
        if qk not in self._qpos:
            self._qpos[qk] = reader.query_cells(h, w)[0].to(device)
        tokens = reader_forward(reader, mem, src_in, (h, w), self._qpos[qk])
        m = tokens.shape[1]
        self._mhw = (h, w)
        ref_t = float(gen.ctx_cfg.ref_timestep)
        self.core.constants(ref_t, device, n)
        self.core.memory_rope(h, w, device, lambda: reader.rope_ids(h, w, device))
        z = self.zeros(n, m, src_tokens.shape[-1], device, src_tokens.dtype)
        out = self.run_mem_group(z, tokens, key=("mem", h, w))
        self.mem_calls += 1
        return (tuple(out), mem["row"])

    def __call__(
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
        return_tokens=False,
        memory=None,
    ):
        gen, cfg = (self.gen, self.gen.cfg)
        context, cached = (context or [], cached or [])
        has_mem = bool(memory) and any((bool(m) for m in memory))
        if (
            prompt is not None
            or bind is not None
            or cfg.inst_dim > 0
            or (not cfg.source_tokens)
            or (gen.block_cond is None)
            or (gen.feat_target is None)
            or (gen.feat_source is None)
            or (len(context) > 1)
            or ((steps or cfg.steps) != 1)
            or self.gen.training
            or (getattr(gen, "cgate_w", None) is not None)
            or (has_mem and getattr(gen, "mem_reader", None) is None)
        ):
            self.calls["fallback"] += 1
            if has_mem and isinstance(memory[0], dict) and ("_banks" in memory[0]):
                memory = memory[0]["_banks"].reference_reads(*memory[0]["_t"])
            mk = {"memory": memory} if has_mem else {}
            return self.orig_forward(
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
                context=context or None,
                cached=cached or None,
                store=store,
                return_tokens=return_tokens,
                **mk,
            )
        self.calls["fast_mem" if has_mem else "fast"] += 1
        n, _, height, width = src_rgb.shape
        m = cfg.multiple
        pad_h, pad_w = (-height % m, -width % m)
        pixels = F.pad(src_rgb.float() * 2 - 1, (0, pad_w, 0, pad_h), mode="replicate")
        z_src = self.run_encode(pixels, key=None)
        _, c, h, w = z_src.shape
        feat = feat.transpose(1, 2).reshape(n, feat.shape[-1], *grid)
        if (h, w) != tuple(grid):
            feat = F.pad(feat, (0, w - grid[1], 0, h - grid[0]), mode="replicate")
        feat = feat.flatten(2).transpose(1, 2)
        src_tokens = z_src.flatten(2).transpose(1, 2)
        device = src_tokens.device
        if noise is not None:
            x = noise.to(src_tokens.dtype)
        elif cfg.x_in == "source":
            x = src_tokens
        else:
            x = self.eval_noise(n, src_tokens.shape[1], device, src_tokens.dtype)
        n_img = x.shape[1]
        extra = [gen.feat_target(feat.float()), gen.feat_source(feat.float())]
        mm = None
        if gen.mask_embed is not None:
            zeros = torch.zeros(n, 1, height, width, device=device)
            mm = torch.cat(
                [
                    infill.float() if infill is not None else zeros,
                    aligned_valid.float() if aligned_valid is not None else zeros,
                ],
                1,
            )
            mm = F.pad(mm, (0, pad_w, 0, pad_h))
            m_tok = gen.mask_embed(mm).flatten(2).transpose(1, 2)
            extra = [e + m_tok.to(e.dtype) for e in extra]
            if aligned is not None and aligned_valid is not None and bool(aligned_valid.any()):
                a_pix = F.pad(aligned.float() * 2 - 1, (0, pad_w, 0, pad_h), mode="replicate")
                a_tok = gen.encode(a_pix).flatten(2).transpose(1, 2)
                cover = F.avg_pool2d(mm[:, 1:2], 16).flatten(1)[..., None]
                extra[0] = extra[0] + (gen.aligned_embed(a_tok) * cover).to(extra[0].dtype)
        kv_groups = [g["kv"] for g in cached]
        if context:
            g = context[0]
            z = g["z"].to(src_tokens.dtype)
            if z.shape[1] != h * w:
                raise ValueError(f"context group {g['role']}: {z.shape[1]} tokens, the view has {h * w}")
            gx = gen.context_extra(g, n, h * w, device).to(extra[0].dtype)
            from . import head_context as FCX

            self._ghw = (h, w, FCX.ROLE_T[g["role"]])
            self.core.constants(float(gen.ctx_cfg.ref_timestep), device, n)
            self.core.group_rope(h, w, self._ghw[2], device)
            out = self.run_group(z, gx, key=self._ghw)
            L = len(out) // 2
            if self.cfg.graphs and store is not None:
                out = tuple((t.clone() for t in out))
            rec = {"role": g["role"], "kv": {i: (out[i], out[L + i]) for i in range(L)}}
            kv_groups.append(rec["kv"])
            if store is not None:
                store.append(rec)
        mem = self.memory_kv(memory, src_tokens, extra[-1], h, w, n, device) if has_mem else None
        bc = gen.block_cond
        mask_share = (
            F.avg_pool2d(mm.float(), 16).flatten(2).transpose(1, 2)
            if mm is not None
            else feat.new_zeros(n, feat.shape[1], 2)
        )
        cond = F.silu(bc["feat"](bc["norm"](feat.float())) + bc["mask"](mask_share.float()))
        cond = torch.cat([cond, cond], 1)
        kv = ()
        for grp in kv_groups:
            n_layers = len(grp)
            kv += tuple((grp[i][0] for i in range(n_layers))) + tuple((grp[i][1] for i in range(n_layers)))
        sig = self.sigmas(steps or cfg.steps, n_img)
        hidden = torch.cat([x, src_tokens], 1)
        self._hw = (h, w, self.core.constants(1.0, device, n)["n_txt"])
        self.core.current_rope(h, w, self._hw[2], device)
        ex = torch.cat(extra, 1)
        if mem is None:
            v = self.run_current(hidden, ex, cond, *kv, key=self._hw)
        else:
            mem_kv, row = mem
            v = self.run_current_mem(
                hidden, ex, cond, gen.mem_beta, row, *kv, *mem_kv, key=self._hw + ("mem", len(kv_groups))
            )
        x = x.float() + (sig[1] - sig[0]) * v
        z0 = x.transpose(1, 2).reshape(n, c, h, w)
        image = self.run_decode(z0, key=None)
        img = ((image + 1) / 2)[..., :height, :width]
        if self.cfg.graphs:
            img = img.clone()
        stats = {}
        if return_tokens:
            return (img, stats, z0.flatten(2).transpose(1, 2))
        return (img, stats)


def reader_forward(reader, mem: dict, src_in, grid, q_pos):
    from . import memory as FMEM_

    n, _, inner = src_in.shape
    h, w = grid
    fmap = src_in.transpose(1, 2).reshape(n, inner, h, w).float()
    q_src = F.adaptive_avg_pool2d(fmap, reader.cfg.queries).flatten(2).transpose(1, 2)
    q = reader.query[None] + reader.q_in(reader.q_norm(q_src)) + reader.pos(FMEM_.fourier2d(q_pos))[None]
    kv = reader.z_in(mem["z"]) + reader.pos(FMEM_.fourier2d(mem["pos"])) + reader.entry(mem["feat"])
    for block in reader.blocks:
        q = block(q, kv, mem["mask"])
    return reader.out(reader.out_norm(q))


def install(model, cfg: FGEN.FastConfig | None = None) -> FastHeadMemory:
    cfg = cfg or FGEN.FastConfig()
    gen = model.generator
    saved_prompt = gen.prompt_embeds
    if hasattr(gen, "registers"):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
    if cfg.merge_lora or cfg.fp8:
        FGEN.merge_lora(gen.transformer)
    saved = FGEN.cast_trained_bf16(gen) if cfg.cast_bf16 else []
    if cfg.fp8:
        FGEN.quantize_fp8(gen.transformer)
    fg = FastHeadMemory(gen, cfg)
    fg.saved_casts = saved
    fg.saved_prompt = saved_prompt
    gen.forward = fg
    return fg


def uninstall(model, fg: FastHeadMemory) -> None:
    FGEN.uninstall(model, fg)
    if getattr(fg, "saved_prompt", None) is not None:
        model.generator.prompt_embeds = fg.saved_prompt
