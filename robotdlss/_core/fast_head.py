from __future__ import annotations
import dataclasses
import torch
import torch.nn.functional as F
from . import head_core as FCORE


@dataclasses.dataclass
class FastConfig:
    graphs: bool = False
    merge_lora: bool = False
    cast_bf16: bool = True
    vae_graphs: bool = True
    compile: str | None = None
    fp8: bool = False
    flux_backend: str = "torch"


STATIC_STORAGE: set = set()


def register_static(obj) -> None:
    import dataclasses as _dc

    if isinstance(obj, torch.Tensor):
        STATIC_STORAGE.add(obj.untyped_storage().data_ptr())
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            register_static(x)
    else:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def unchanged(prev, t) -> bool:
    return (
        prev is not None
        and prev[0] is t
        and (prev[1] == t._version)
        and (t.untyped_storage().data_ptr() not in STATIC_STORAGE)
    )


class Graphed:
    def __init__(self, fn, name: str, pool=None, warmup: int = 2):
        self.fn, self.name, self.warmup = (fn, name, warmup)
        self.pool = pool
        self.graphs = {}
        self.captures = 0

    def __call__(self, *tensors, key=None):
        key = (key, tuple(((tuple(t.shape), t.dtype) for t in tensors)))
        entry = self.graphs.get(key)
        if entry is None:
            entry = self._capture(tensors) + ([None] * len(tensors),)
            self.graphs[key] = entry
        graph, static_in, static_out, last = entry
        for i, (s, t) in enumerate(zip(static_in, tensors)):
            if not unchanged(last[i], t):
                s.copy_(t)
                last[i] = (t, t._version)
        graph.replay()
        return static_out

    def _capture(self, tensors):
        static_in = [t.clone() for t in tensors]
        ac = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda") if ac else None
        ctx = (lambda: torch.autocast("cuda", dtype=dtype, cache_enabled=False)) if ac else lambda: _null()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(self.warmup):
                with ctx():
                    self.fn(*static_in)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            with ctx():
                static_out = self.fn(*static_in)
        register_static(static_out)
        self.captures += 1
        return (graph, static_in, static_out)


class _null:
    def __enter__(self):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def __exit__(self, *a):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def cast_trained_bf16(gen) -> list:
    saved = []
    for mod in gen.modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d)):
            for name in ("weight", "bias"):
                p = getattr(mod, name, None)
                if p is not None and p.dtype == torch.float32:
                    saved.append((p, p.data))
                    p.data = p.data.to(torch.bfloat16)
    return saved


def quantize_fp8(transformer) -> int:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def merge_lora(transformer) -> int:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class FastGenerator:
    def __init__(self, gen, cfg: FastConfig):
        self.gen, self.cfg = (gen, cfg)
        self.core = FCORE.FluxCore(gen)
        self.orig_forward = gen.forward
        self._noise = {}
        self._sigmas = {}
        self.calls = collections_counter()
        pool = torch.cuda.graph_pool_handle() if cfg.graphs and torch.cuda.is_available() else None
        cur, grp = (self._current, self._group)
        if cfg.compile:
            cur = torch.compile(cur, mode=cfg.compile, dynamic=False)
            grp = torch.compile(grp, mode=cfg.compile, dynamic=False)
        eager = lambda f: lambda *a, key=None: f(*a)
        self.run_current = Graphed(cur, "current", pool) if cfg.graphs else eager(cur)
        self.run_group = Graphed(grp, "group", pool) if cfg.graphs else eager(grp)
        self.run_decode = (
            Graphed(self._decode, "vae_dec", pool) if cfg.graphs and cfg.vae_graphs else eager(self._decode)
        )
        self.run_encode = (
            Graphed(self._encode, "vae_enc", pool) if cfg.graphs and cfg.vae_graphs else eager(self._encode)
        )
        self.saved_casts = []
        self.engines = None
        if cfg.flux_backend == "trt":
            self.engines = TE_.EngineCache(self.core, merged=cfg.merge_lora)

    def _current(self, hidden, extra, cond, *kv):
        n, L2 = hidden.shape[:2]
        h, w, n_txt = self._hw
        const = self.core.constants(1.0, hidden.device, n)
        rope = self.core.current_rope(h, w, n_txt, hidden.device)
        if kv:
            L = self.core.n_double + self.core.n_single
            groups = [kv[i : i + 2 * L] for i in range(0, len(kv), 2 * L)]
            ks = [torch.cat([g[i] for g in groups], 1) if len(groups) > 1 else groups[0][i] for i in range(L)]
            vs = [torch.cat([g[L + i] for g in groups], 1) if len(groups) > 1 else groups[0][L + i] for i in range(L)]
        else:
            ks = vs = None
        return self.core.current(hidden, extra, cond, rope, const, ks, vs, n_img=L2 // 2)

    def _group(self, z, extra):
        h, w, role_t = self._ghw
        n = z.shape[0]
        const = self.core.constants(float(self.gen.ctx_cfg.ref_timestep), z.device, n)
        rope = self.core.group_rope(h, w, role_t, z.device)
        ks, vs = self.core.group(z, extra, rope, const)
        return tuple(ks) + tuple(vs)

    def _decode(self, z0):
        return self.gen.decode(z0)

    def _encode(self, pixels):
        return self.gen.encode(pixels)

    def eval_noise(self, n: int, L: int, device, dtype):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def sigmas(self, steps: int, n_img: int) -> list:
        key = (steps, n_img)
        if key not in self._sigmas:
            self._sigmas[key] = self.gen.sigmas(steps, n_img)
        return self._sigmas[key]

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
    ):
        gen, cfg = (self.gen, self.gen.cfg)
        context, cached = (context or [], cached or [])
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
        ):
            self.calls["fallback"] += 1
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
            )
        self.calls["fast"] += 1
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
        else:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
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
            if self.engines is not None:
                runner = self.engines.get("group", n, self._ghw, [z, gx], float(gen.ctx_cfg.ref_timestep))
                out = runner(z, gx)
            else:
                out = self.run_group(z, gx, key=self._ghw)
            L = len(out) // 2
            if (self.cfg.graphs or self.engines is not None) and store is not None:
                out = tuple((t.clone() for t in out))
            rec = {"role": g["role"], "kv": {i: (out[i], out[L + i]) for i in range(L)}}
            kv_groups.append(rec["kv"])
            if store is not None:
                store.append(rec)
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
        if self.engines is not None and kv:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        else:
            v = self.run_current(hidden, ex, cond, *kv, key=self._hw)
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


def collections_counter():
    import collections

    return collections.Counter()


def install(model, cfg: FastConfig | None = None) -> FastGenerator:
    cfg = cfg or FastConfig()
    gen = model.generator
    if cfg.merge_lora or cfg.fp8:
        merge_lora(gen.transformer)
    saved = cast_trained_bf16(gen) if cfg.cast_bf16 else []
    if cfg.fp8:
        quantize_fp8(gen.transformer)
    fg = FastGenerator(gen, cfg)
    fg.saved_casts = saved
    gen.forward = fg
    return fg
