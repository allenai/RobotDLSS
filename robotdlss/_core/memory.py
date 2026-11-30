from __future__ import annotations
import dataclasses
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import head_context as FC
from . import anchor_attention as TA

PREFIX = "generator.mem_"
ROLE = "memory"
ENTRY_FEATURES = 32
POS_FREQS = 6


@dataclasses.dataclass
class FluxMemoryConfig:
    enabled: bool = False
    pool: int = 2
    capacity: int = 32
    store_every_s: float = 1.0
    move_deg: float = 10.0
    move_m: float = 0.25
    min_gap_s: float = 0.25
    evict: str = "thin"
    queries: tuple = (8, 16)
    width: int = 768
    heads: int = 12
    layers: int = 2
    mlp_ratio: float = 4.0
    self_attn: bool = True
    role_t: int = 50
    beta_init: float = 0.0
    recurrent: bool = False

    def __post_init__(self):
        self.queries = tuple((int(x) for x in self.queries))
        if len(self.queries) != 2 or min(self.queries) < 1:
            raise ValueError(f"flux_memory.queries: (qh, qw), not {self.queries}")
        if self.evict not in ("thin", "fifo"):
            raise ValueError(f"flux_memory.evict: thin | fifo, not {self.evict!r}")
        if self.pool < 1 or self.capacity < 1 or self.width % self.heads:
            raise ValueError("flux_memory: pool >= 1, capacity >= 1, width a multiple of heads")
        if self.recurrent:
            raise NotImplementedError("flux_memory.recurrent: phase 2 (recurrent reader state) is not built")

    @property
    def n_queries(self) -> int:
        return self.queries[0] * self.queries[1]


def config(section: dict | None) -> FluxMemoryConfig:
    section = dict(section or {})
    known = {f.name for f in dataclasses.fields(FluxMemoryConfig)}
    if set(section) - known:
        raise KeyError(f"unknown flux_memory keys {sorted(set(section) - known)}")
    return FluxMemoryConfig(**section)


def grid_of(height: int, width: int, multiple: int = 16) -> tuple:
    return (-(-int(height) // multiple), -(-int(width) // multiple))


def make_entry(z, grid, t: float, pose=None, level: float = 1.0, pool: int = 2) -> dict:
    h, w = (int(grid[0]), int(grid[1]))
    z = z.detach().float()
    if z.shape[0] != h * w:
        raise ValueError(f"memory entry: {z.shape[0]} tokens on a {h} x {w} grid")
    zz = z.t().reshape(1, z.shape[1], h, w)
    if pool > 1:
        zz = F.avg_pool2d(zz, pool, pool, ceil_mode=True)
    hp, wp = zz.shape[-2:]
    cy = torch.tensor([(i * pool + min((i + 1) * pool, h) - 1) / 2 for i in range(hp)], dtype=torch.float32)
    cx = torch.tensor([(j * pool + min((j + 1) * pool, w) - 1) / 2 for j in range(wp)], dtype=torch.float32)
    pos = torch.stack(torch.meshgrid((cy + 0.5) / h, (cx + 0.5) / w, indexing="ij"), -1).reshape(-1, 2).to(z.device)
    return dict(
        z=zz[0].flatten(1).t().contiguous(),
        cell_pos=pos,
        t=float(t),
        level=float(level),
        grid=(h, w),
        pose=None if pose is None else pose.detach().float().reshape(4, 4),
    )


def as_entry(e: dict, grid=None, pool: int = 2) -> dict:
    if "cell_pos" in e:
        return e
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def camera_move(a, b) -> tuple:
    a, b = (a.double(), b.double())
    r = a[:3, :3].transpose(0, 1) @ b[:3, :3]
    cos = ((torch.diagonal(r).sum() - 1) / 2).clamp(-1, 1)
    return (float(torch.rad2deg(torch.arccos(cos))), float((a[:3, 3] - b[:3, 3]).norm()))


class MemoryBank:
    def __init__(self, cfg: FluxMemoryConfig):
        self.cfg = cfg
        self.entries: list = []
        self.counts = dict(offered=0, stored=0, evicted=0, time=0, move=0, first=0)

    def due(self, t: float, pose=None):
        if not self.entries:
            return "first"
        last = self.entries[-1]
        gap = float(t) - last["t"]
        if gap < self.cfg.min_gap_s:
            return None
        if gap >= self.cfg.store_every_s:
            return "time"
        if pose is not None and last["pose"] is not None:
            deg, dist = camera_move(last["pose"], pose)
            if deg >= self.cfg.move_deg or dist >= self.cfg.move_m:
                return "move"
        return None

    def offer(self, z, grid, t: float, pose=None, level: float = 1.0):
        self.counts["offered"] += 1
        reason = self.due(t, pose)
        if reason is not None:
            self.push(make_entry(z, grid, t, pose, level, self.cfg.pool))
            self.counts[reason] += 1
        return reason

    def push(self, entry: dict) -> None:
        if self.entries and entry["t"] < self.entries[-1]["t"]:
            raise ValueError(f"memory bank: time went back ({entry['t']} after {self.entries[-1]['t']})")
        self.entries.append(entry)
        self.counts["stored"] += 1
        while len(self.entries) > self.cfg.capacity:
            self.entries.pop(self._victim())
            self.counts["evicted"] += 1

    def _victim(self) -> int:
        n = len(self.entries)
        if self.cfg.evict == "fifo" or n <= 2:
            return 0
        ts = [e["t"] for e in self.entries]
        now = ts[-1]
        score = [(ts[i + 1] - ts[i - 1]) / max(now - ts[i], 1e-06) for i in range(1, n - 1)]
        return 1 + min(range(len(score)), key=score.__getitem__)

    def read(self, t_now: float, pose_now=None):
        if not self.entries:
            return None
        return dict(entries=list(self.entries), t=float(t_now), pose=pose_now)

    def times(self) -> list:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def camera(g: dict, j: int):
    if "cam_c2w" not in g or ("camera_valid" in g and (not bool(g["camera_valid"][j]))):
        return None
    c = g["cam_c2w"][j]
    return (c[-1] if c.ndim == 3 else c).float()


def fourier2d(pos, n: int = POS_FREQS):
    f = 2.0 ** torch.arange(n, device=pos.device, dtype=torch.float32) * math.pi
    a = pos.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def entry_features(dt: float, level: float, rel, device) -> torch.Tensor:
    d = torch.tensor([max(float(dt), 0.0)], device=device)
    parts = [FC.fourier(d, 8, 0.1, 300.0)[0], torch.log1p(d), torch.tensor([1.0 - float(level)], device=device)]
    if rel is None:
        parts.append(torch.zeros(14, device=device))
    else:
        rel = rel.to(device).float()
        r, t = (rel[:3, :3] - torch.eye(3, device=device), rel[:3, 3])
        parts.append(torch.cat([r.flatten(), t, t.norm().reshape(1), torch.ones(1, device=device)]))
    return torch.cat(parts)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x, y, mask=None):
        n, lq, d = x.shape
        split = lambda t: t.reshape(n, t.shape[1], self.heads, d // self.heads).transpose(1, 2)
        a = F.scaled_dot_product_attention(
            split(self.q(x)),
            split(self.k(y)),
            split(self.v(y)),
            attn_mask=None if mask is None else mask[:, None, None, :],
        )
        return self.o(a.transpose(1, 2).reshape(n, lq, d))


class _ReaderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, self_attn: bool):
        super().__init__()
        self.ln_q, self.ln_kv, self.cross = (nn.LayerNorm(dim), nn.LayerNorm(dim), _Attention(dim, heads))
        self.ln_s, self.attn = (nn.LayerNorm(dim), _Attention(dim, heads)) if self_attn else (None, None)
        hidden = int(dim * mlp_ratio)
        self.ln_m, self.mlp = (
            nn.LayerNorm(dim),
            nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)),
        )

    def forward(self, q, kv, mask):
        q = q + self.cross(self.ln_q(q), self.ln_kv(kv), mask)
        if self.attn is not None:
            s = self.ln_s(q)
            q = q + self.attn(s, s)
        return q + self.mlp(self.ln_m(q))


class MemoryReader(nn.Module):
    def __init__(self, cfg: FluxMemoryConfig, inner: int, token_rms: float, latent: int = 128):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.n_queries = cfg.n_queries
        self.query = nn.Parameter(torch.randn(self.n_queries, d) * 0.02)
        self.q_norm, self.q_in = (nn.LayerNorm(inner), nn.Linear(inner, d))
        self.z_in = nn.Linear(latent, d)
        self.pos = nn.Linear(4 * POS_FREQS, d)
        self.entry = nn.Linear(ENTRY_FEATURES, d)
        self.blocks = nn.ModuleList(
            (_ReaderBlock(d, cfg.heads, cfg.mlp_ratio, cfg.self_attn) for _ in range(cfg.layers))
        )
        self.out_norm, self.out = (nn.LayerNorm(d), nn.Linear(d, inner))
        with torch.no_grad():
            self.out.weight.normal_(0, float(token_rms) / math.sqrt(d))
            self.out.bias.zero_()

    def query_cells(self, h: int, w: int) -> tuple:
        qh, qw = self.cfg.queries
        cy = [(math.floor(i * h / qh) + math.ceil((i + 1) * h / qh) - 1) / 2 for i in range(qh)]
        cx = [(math.floor(j * w / qw) + math.ceil((j + 1) * w / qw) - 1) / 2 for j in range(qw)]
        norm = torch.tensor([((y + 0.5) / h, (x + 0.5) / w) for y in cy for x in cx], dtype=torch.float32)
        idx = torch.tensor([(math.floor(y + 0.5), math.floor(x + 0.5)) for y in cy for x in cx], dtype=torch.long)
        return (norm, idx)

    def rope_ids(self, h: int, w: int, device) -> torch.Tensor:
        _, idx = self.query_cells(h, w)
        idx = idx.to(device)
        return torch.stack(
            [torch.full_like(idx[:, 0], self.cfg.role_t), idx[:, 0], idx[:, 1], torch.zeros_like(idx[:, 0])], -1
        )

    def new_bank(self) -> MemoryBank:
        return MemoryBank(self.cfg)

    @staticmethod
    def camera_of(g: dict, j: int):
        return camera(g, j)

    @staticmethod
    def grid_of_view(g: dict) -> tuple:
        return grid_of(*g["src_rgb"].shape[-2:])

    def collate(self, memory: list, device, grid=None):
        for m in memory:
            if m is not None and (not isinstance(m, dict)):
                raise TypeError(
                    f"flux_memory: a row's memory is dict(entries=[...], t=<current time>, pose=<4x4 | None>) (MemoryBank.read / window_memory / from_buffer), not {type(m).__name__}"
                )
        if not any((m is not None and m.get("entries") for m in memory)):
            return None
        per = []
        for m in memory:
            if m is None or not m.get("entries"):
                per.append(None)
                continue
            now, pose = (float(m["t"]), m.get("pose"))
            zs, ps, fs = ([], [], [])
            for e in (as_entry(e, grid, self.cfg.pool) for e in m["entries"]):
                rel = None
                if pose is not None and e.get("pose") is not None:
                    rel = torch.linalg.inv(pose.to(device).double()) @ e["pose"].to(device).double()
                zs.append(e["z"].to(device))
                ps.append(e["cell_pos"].to(device))
                fs.append(entry_features(now - e["t"], e.get("level", 1.0), rel, device).expand(e["z"].shape[0], -1))
            per.append((torch.cat(zs), torch.cat(ps), torch.cat(fs)))
        n, nb = (len(per), max((p[0].shape[0] for p in per if p is not None)))
        z = torch.zeros(n, nb, per[next((i for i, p in enumerate(per) if p is not None))][0].shape[1], device=device)
        pos, feat = (torch.zeros(n, nb, 2, device=device), torch.zeros(n, nb, ENTRY_FEATURES, device=device))
        mask = torch.zeros(n, nb, dtype=torch.bool, device=device)
        for i, p in enumerate(per):
            if p is None:
                mask[i] = True
                continue
            k = p[0].shape[0]
            z[i, :k], pos[i, :k], feat[i, :k], mask[i, :k] = (p[0], p[1], p[2], True)
        row = torch.tensor([p is not None for p in per], dtype=torch.float32, device=device)
        return dict(z=z, pos=pos, feat=feat, mask=mask, row=row)

    def forward(self, mem: dict, src_in, grid, state=None):
        if state is not None:
            raise NotImplementedError("flux_memory phase 2 (a recurrent reader state) is not built")
        n, _, inner = src_in.shape
        h, w = grid
        fmap = src_in.transpose(1, 2).reshape(n, inner, h, w).float()
        q_src = F.adaptive_avg_pool2d(fmap, self.cfg.queries).flatten(2).transpose(1, 2)
        q_pos, _ = self.query_cells(h, w)
        q = self.query[None] + self.q_in(self.q_norm(q_src)) + self.pos(fourier2d(q_pos.to(src_in.device)))[None]
        kv = self.z_in(mem["z"]) + self.pos(fourier2d(mem["pos"])) + self.entry(mem["feat"])
        for block in self.blocks:
            q = block(q, kv, mem["mask"])
        return (self.out(self.out_norm(q)), q)

    def flux_kv(self, gen, memory: list, src_tokens, src_extra, grid, text, device, dtype):
        mem = self.collate(memory, device, grid)
        if mem is None:
            return None
        base = gen.transformer.x_embedder.base
        src_in = base(src_tokens.to(base.weight.dtype)).float() + src_extra.float()
        tokens, _ = self(mem, src_in, grid)
        kv = memory_group_pass(gen, tokens, self.rope_ids(grid[0], grid[1], device), text, device, dtype)
        return dict(kv=kv, beta=gen.mem_beta, row=mem["row"])


def memory_group_pass(gen, tokens, ids, text, device, dtype) -> dict:
    tr = gen.transformer
    n, m, _ = tokens.shape
    records = [{"role": ROLE}]
    t = torch.full((n,), float(gen.ctx_cfg.ref_timestep), device=device, dtype=dtype)
    bind, gen._bind_extra = (getattr(gen, "_bind_extra", None), None)
    tr.x_embedder.extra = tokens
    try:
        tr(
            hidden_states=torch.zeros(n, m, tr.config.in_channels, device=device, dtype=dtype),
            timestep=t,
            encoder_hidden_states=text[:, :0],
            txt_ids=torch.zeros(0, 4, dtype=torch.long, device=device),
            img_ids=ids,
            guidance=None,
            return_dict=False,
            joint_attention_kwargs={"ctx": dict(mode="groups", groups=[m], n_txt=0, store=records)},
        )
    finally:
        tr.x_embedder.extra = None
        gen._bind_extra = bind
    return records[0]["kv"]


def install(model, cfg: FluxMemoryConfig | dict | None) -> list:
    cfg = cfg if isinstance(cfg, FluxMemoryConfig) else config(cfg)
    gen = getattr(model, "generator", model)
    if not cfg.enabled:
        return []
    if not isinstance(gen, FC.ContextFluxGenerator) or not gen.ctx_cfg.enabled:
        raise TypeError("flux_memory: a ContextFluxGenerator with the context enabled (stream_cfg.temporal) is needed")
    if "mem_beta" in gen._parameters:
        return []
    TA.install(gen.transformer)
    gen.mem_cfg = cfg
    n_layers, heads = gen.ctx_alpha.shape
    w = gen.transformer.x_embedder.base.weight.detach().float()
    token_rms = float(w.pow(2).sum(1).mean().sqrt())
    dev = gen.ctx_alpha.device
    gen.mem_reader = MemoryReader(cfg, gen.transformer.inner_dim, token_rms, int(w.shape[1])).to(dev)
    gen.mem_beta = nn.Parameter(torch.full((n_layers, heads), float(cfg.beta_init), device=dev))
    from . import layers as M

    if PREFIX not in M.TrunkBase.ADDED_OPTION_PREFIXES:
        M.TrunkBase.ADDED_OPTION_PREFIXES = tuple(M.TrunkBase.ADDED_OPTION_PREFIXES) + (PREFIX,)
    pre = "generator." if gen is not model else ""
    return sorted((pre + n for n, _ in gen.named_parameters() if n.startswith("mem_")))
