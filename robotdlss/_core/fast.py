from __future__ import annotations
import dataclasses
import time
import torch
from . import fast_head as FGEN
from . import stream as S


@dataclasses.dataclass
class FastOptions:
    refcache: bool = True
    context_cache: bool = True
    lean: bool = True
    layout_cache: bool = True
    graphs: bool = True
    gpu_clip: bool = True
    noise: bool = True
    merge_lora: bool = False
    cast_bf16: bool = True
    flux: bool = True
    encoder_graphs: bool = True
    block_graphs: bool = True
    max_graphs: int = 16
    compile_blocks: str | None = None
    compile_flux: str | None = None
    fp8: bool = False
    flux_backend: str = "torch"


def flatten(obj, leaves: list):
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            leaves.append(obj)
            return ("T", tuple(obj.shape), obj.dtype)
        raw = (
            obj.detach().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()
            if obj.numel() < 65536
            else id(obj)
        )
        return ("C", tuple(obj.shape), obj.dtype, raw)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return ("V", obj)
    if isinstance(obj, dict):
        return ("D", tuple(obj.keys()), tuple((flatten(v, leaves) for v in obj.values())))
    if isinstance(obj, (list, tuple)):
        kind = "L" if isinstance(obj, list) else ("N", type(obj)) if hasattr(obj, "_fields") else "U"
        return (kind, tuple((flatten(v, leaves) for v in obj)))
    if dataclasses.is_dataclass(obj) and (not isinstance(obj, type)):
        names = tuple((f.name for f in dataclasses.fields(obj)))
        return ("K", type(obj), names, tuple((flatten(getattr(obj, n), leaves) for n in names)))
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def rebuild(obj, it):
    if isinstance(obj, torch.Tensor):
        return next(it) if obj.is_cuda else obj
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {k: rebuild(v, it) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rebuild(v, it) for v in obj]
    if isinstance(obj, tuple):
        vals = [rebuild(v, it) for v in obj]
        return type(obj)(*vals) if hasattr(obj, "_fields") else tuple(vals)
    if dataclasses.is_dataclass(obj) and (not isinstance(obj, type)):
        return dataclasses.replace(obj, **{f.name: rebuild(getattr(obj, f.name), it) for f in dataclasses.fields(obj)})
    return obj


def _spec_key(spec):
    if spec[0] == "O":
        return ("O", spec[1])
    if spec[0] in ("D",):
        return ("D", spec[1], tuple((_spec_key(s) for s in spec[2])))
    if spec[0] in ("L", "U") or isinstance(spec[0], tuple):
        return (spec[0], tuple((_spec_key(s) for s in spec[1])))
    if spec[0] == "K":
        return ("K", spec[1], spec[2], tuple((_spec_key(s) for s in spec[3])))
    return spec


def _objects(spec, out=None) -> list:
    out = [] if out is None else out
    if spec[0] == "O":
        out.append(type(spec[2]).__name__)
    elif spec[0] == "D":
        for s in spec[2]:
            _objects(s, out)
    elif spec[0] in ("L", "U") or isinstance(spec[0], tuple):
        for s in spec[1]:
            _objects(s, out)
    elif spec[0] == "K":
        for s in spec[3]:
            _objects(s, out)
    return out


class GraphFn:
    def __init__(self, fn, name: str, pool=None, max_graphs: int = 16, warmup: int = 2, log=None):
        self.fn, self.name, self.pool, self.max_graphs, self.warmup = (fn, name, pool, max_graphs, warmup)
        self.graphs, self.failed, self.eager_calls, self.replays = ({}, {}, 0, 0)
        self.log = log or (lambda s: None)

    def __call__(self, *args):
        leaves = []
        spec = flatten(args, leaves)
        key = _spec_key(spec)
        if key not in self.graphs and key not in self.failed:
            objs = _objects(spec)
            if objs:
                self.log(f"[graph {self.name}] new signature holds objects by identity: {objs[:6]}")
        if key in self.failed or (key not in self.graphs and len(self.graphs) >= self.max_graphs):
            self.eager_calls += 1
            return self.fn(*args)
        entry = self.graphs.get(key)
        if entry is None:
            try:
                entry = self._capture(args, leaves)
            except Exception as err:
                raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
            self.graphs[key] = entry
        graph, static_leaves, out_obj, last = entry
        for i, (s, t) in enumerate(zip(static_leaves, leaves)):
            if not FGEN.unchanged(last[i], t):
                s.copy_(t)
                last[i] = (t, t._version)
        graph.replay()
        self.replays += 1
        return out_obj

    def _capture(self, args, leaves):
        static_leaves = [t.clone() for t in leaves]
        static_args = rebuild(args, iter(static_leaves))
        ac = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda") if ac else torch.bfloat16
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(self.warmup):
                with torch.autocast("cuda", dtype=dtype, enabled=ac, cache_enabled=False):
                    self.fn(*static_args)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            with torch.autocast("cuda", dtype=dtype, enabled=ac, cache_enabled=False):
                out = self.fn(*static_args)
        torch.cuda.synchronize()
        FGEN.register_static(out)
        self.log(f"[graph {self.name}] captured signature #{len(self.graphs) + 1} ({len(leaves)} input tensors)")
        return (graph, static_leaves, out, [None] * len(leaves))


def lean_block_forward(block, x, context, offset, skip_film: bool):
    gate, norm, query = (block.gates, block.norms, context.query)
    summary = context.reference_summary
    g_hist = gate["history"]
    x = x.to(torch.promote_types(x.dtype, g_hist.dtype))
    x = x + gate["reference_summary"] * block.reference_summary_attention(
        norm["reference_summary"](x), summary.layout, rope=context.rope, keys=summary.tokens, key_rope=summary.key_rope
    )
    x = x + gate["frame"] * block.frame_attention(norm["frame"](x), context.frame_segments, rope=context.rope)
    x = x + gate["cross_view"] * block.cross_view_attention(
        norm["cross_view"](x), context.cross_view_segments, rope=context.rope
    )
    strength = None if context.id_strength is None else context.id_strength[block.index]
    read, evidence = block.reference_detail_attention(
        norm["reference_detail"](x),
        context.reference_detail,
        query,
        offset=offset,
        return_evidence=True,
        id_strength=strength,
    )
    x = x + gate["reference_detail"] * read
    if block.use_film and (not skip_film):
        gamma, beta = block.film_scale_shift(read).chunk(2, -1)
        normed = norm["film"](x)
        write = torch.sigmoid(block.film_write(torch.cat([normed, read], -1)))
        x = x + gate["film"] * write * (gamma * normed + beta)
    return (x + gate["mlp"] * block.mlp(norm["mlp"](x)), evidence)


def offset_forward(net, x, spectrum, query, query_segment, n_segments: int):
    has_camera = query.is_valid[:, None].float()
    own = spectrum.flatten(1).float()
    total = own.new_zeros(n_segments, own.shape[1]).index_add_(0, query_segment, own * has_camera)
    count = own.new_zeros(n_segments, 1).index_add_(0, query_segment, has_camera)
    view_mean = (total / count.clamp_min(1))[query_segment]
    inputs = torch.cat([net.norm(x).float(), own, view_mean], -1)
    return net.max_offset * torch.tanh(net.mlp(inputs)).view(len(x), net.heads, 2)


class FusedBlocks(torch.nn.Module):
    def __init__(
        self,
        trunk,
        lean: bool,
        graphs: bool,
        pool=None,
        max_graphs: int = 16,
        log=None,
        compile_mode: str | None = None,
    ):
        super().__init__()
        self.__dict__["orig_blocks"] = trunk.blocks
        self.__dict__["orig_offsets"] = trunk.offset_networks
        self.lean = lean
        film_dead = all((bool((b.gates["film"] == 0).all()) for b in trunk.blocks)) if lean else False
        self.skip_film = lean and film_dead
        self.n_segments = None
        loop = self._loop
        if compile_mode:
            loop = torch.compile(self._loop, mode=compile_mode, dynamic=False)
        self.loop = loop
        self.graph = GraphFn(loop, "blocks", pool, max_graphs, log=log) if graphs else None

    @property
    def reference_detail_attention(self):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def __getitem__(self, i):
        return self.orig_blocks[i]

    def __iter__(self):
        return iter([self])

    def __len__(self):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def _loop(self, x, context):
        offset = None
        offs = self.orig_offsets
        for index, block in enumerate(self.orig_blocks):
            if self.lean:
                x, evidence = lean_block_forward(block, x, context, offset, self.skip_film)
            else:
                x, evidence = block(x, context, offset)
            if index < len(offs):
                offset = offset_forward(offs[index], x, evidence, context.query, context.query_segment, self.n_segments)
        return x

    def forward(self, x, context, offset=None):
        if self.n_segments is None:
            self.n_segments = int(context.query_segment.max()) + 1
        out = self.graph(x, context) if self.graph is not None else self.loop(x, context)
        return (out, None)


class NullStats(dict):
    def __setitem__(self, key, value):
        pass

    def get(self, key, default=None):
        return default


class FastPath:
    def __init__(self, model, opts: FastOptions | None = None, log=print):
        self.model, self.opts, self.log = (model, opts or FastOptions(), log)
        o = self.opts
        tr = model.trunk
        self.pool = torch.cuda.graph_pool_handle() if o.graphs and torch.cuda.is_available() else None
        self._saved = dict(
            blocks=tr.blocks,
            offsets=tr.offset_networks,
            decoder_layers=tr.decoder_layers,
            encode_source=tr.encode_source,
        )
        self.cache = S.RefCache(tr) if o.refcache else None
        self.ctx_cache = None
        if o.context_cache and o.refcache:
            from . import fast_context as FCTX

            self.ctx_cache = FCTX.ContextCache(tr)
        self._stats_saved = []
        for b in tr.blocks:
            rda = b.reference_detail_attention
            self._stats_saved.append((rda, rda.__dict__.get("note_ignore_stats"), rda.gate_stats))
            rda.note_ignore_stats = lambda logit, share: None
            rda.gate_stats = NullStats()
        self.fused = None
        if o.lean or (o.graphs and o.block_graphs):
            if o.compile_blocks or o.compile_flux:
                from . import runtime as v17env

                v17env.pin_ptxas(log)
                from torch import _dynamo as dynamo

                dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
                dynamo.config.accumulated_cache_size_limit = max(dynamo.config.accumulated_cache_size_limit, 512)
            self.fused = FusedBlocks(
                tr, o.lean, o.graphs and o.block_graphs, self.pool, o.max_graphs, log, o.compile_blocks
            )
            tr.blocks = self.fused
            tr.offset_networks = torch.nn.ModuleList()
            tr.decoder_layers = (0,)
        self.enc_graph = None
        if o.graphs and o.encoder_graphs:
            self.enc_graph = GraphFn(self._saved["encode_source"], "encode_source", self.pool, o.max_graphs, log=log)
            tr.encode_source = self.enc_graph
        self.fgen = None
        if o.flux:
            self.fgen = FGEN.install(
                model,
                FGEN.FastConfig(
                    graphs=o.graphs,
                    merge_lora=o.merge_lora,
                    cast_bf16=o.cast_bf16 and torch.cuda.is_available(),
                    compile=o.compile_flux,
                    flux_backend=o.flux_backend,
                    fp8=o.fp8,
                ),
            )
        self._layout_saved = None
        self._layouts = {}
        if o.layout_cache:
            from . import batching as R

            self._layout_saved = R.ViewLayout.__dict__["of"]
            orig_of = self._layout_saved.__func__
            layouts = self._layouts

            def of(cls, batch, kind: str = "views"):
                groups = batch[kind]
                offs = batch["sample_view_offsets" if kind == "views" else "sample_ref_offsets"]
                held = [offs] + [g[f] for g in groups.values() for f in ("sample", "slot")]
                key = (kind, tuple(groups), tuple(((id(t), t._version) for t in held)))
                hit = layouts.get(key)
                if hit is not None and all((a is b for a, b in zip(hit[0], held))):
                    return hit[1]
                lay = orig_of(cls, batch, kind)
                layouts[key] = (held, lay)
                return lay

            R.ViewLayout.of = classmethod(of)
        self._noise_saved = None
        if o.noise:
            from . import model_temporal as MTEMP

            self._noise_saved = MTEMP.eval_noise
            cache = {}

            def eval_noise(n, L, device):
                key = (L, str(device))
                x = cache.get(key)
                if x is None:
                    x = self._noise_saved(1, L, device).contiguous()
                    cache[key] = x
                return x.expand(n, -1, -1)

            MTEMP.eval_noise = eval_noise
        info = dict(skip_film=getattr(self.fused, "skip_film", None))
        self.log(f"[fast] installed {dataclasses.asdict(o)} {info}")

    def uninstall(self):
        tr = self.model.trunk
        for rda, old, stats in self._stats_saved:
            if old is None:
                rda.__dict__.pop("note_ignore_stats", None)
            else:
                rda.note_ignore_stats = old
            rda.gate_stats = stats
        tr.blocks, tr.offset_networks, tr.decoder_layers = (
            self._saved["blocks"],
            self._saved["offsets"],
            self._saved["decoder_layers"],
        )
        tr.encode_source = self._saved["encode_source"]
        if self.ctx_cache is not None:
            self.ctx_cache.uninstall()
        if self.cache is not None:
            tr.reference_groups, tr.summarizer.forward = (self.cache._groups_fn, self.cache._summ_fn)
        if self.fgen is not None:
            FGEN.uninstall(self.model, self.fgen)
        if self._noise_saved is not None:
            from . import model_temporal as MTEMP

            MTEMP.eval_noise = self._noise_saved
        if self._layout_saved is not None:
            from . import batching as R

            R.ViewLayout.of = self._layout_saved

    def reset(self):
        if self.cache is not None:
            self.cache.reset()
        if self.ctx_cache is not None:
            self.ctx_cache.reset()
        self._layouts.clear()
        if self.fused is not None:
            self.fused.n_segments = None

    def prepare(self, batch, device):
        from . import batching as R

        return R.to_float(batch, device) if self.opts.gpu_clip else batch

    def stats(self) -> dict:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
