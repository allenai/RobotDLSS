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


def restore_casts(saved: list) -> None:
    for p, data in saved:
        p.data = data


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
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def collections_counter():
    import collections

    return collections.Counter()


def install(model, cfg: FastConfig | None = None) -> FastGenerator:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def uninstall(model, fg: FastGenerator) -> None:
    model.generator.forward = fg.orig_forward
    restore_casts(fg.saved_casts)
    fg.saved_casts = []
