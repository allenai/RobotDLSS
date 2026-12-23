"""The streaming runtime of a distilled model: one camera, one frame per call, the whole steady frame in a CUDA graph.

    stream = DistilledStream(net, Options(...))
    stream.reset(frame0, refs_folder, convention="opengl")    # encodes the references ONCE, builds every constant
    for t in range(T):
        out = stream.step(rgb_t, depth_t, ids_t, c2w_t, t=times[t])   # (3, H, W) on the device

What one frame does (the full model's streaming semantics, at the distilled sizes):
  inputs      frame.FramePrep: normals, camera rays, in-fill marks, the internal size -- on the GPU
  trunk       static_trunk.StaticTrunk.frame: DINOv3 + G-buffer + instance CNN + registers, the trunk blocks with their
              reference reads (the references' keys are made once per clip) -> features (1, L, 1024)
  head        the encoder's latent of the frame, the current pass with the cached anchor keys / values, the previous
              output's keys / values (every frame, every k-th frame, or never, as configured) and the long-term
              memory (bank.GpuBank read -> memory reader -> memory group pass), one Euler step
  output      the decoder at the internal size -> bicubic to the output size -> the upsampler's correction
  state       the output tokens become "previous"; the bank's store rule runs on the device
Frame 0 runs eagerly (a render without context gives the anchor, then the frame is rendered again with the anchor, as
the full model streams); every later frame replays a graph captured on frame 1 (two graphs when the previous-frame
context is refreshed only every k-th frame).  No host synchronization per frame: the host only copies the inputs into
the graph's static buffers and picks the graph."""
from __future__ import annotations

import dataclasses
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import batching as R
from .. import head_context as FC
from .. import model_base as MB
from .. import model_temporal as MT
from . import bank as GB
from . import flux as DF
from . import frame as FP
from . import static_trunk as ST


@dataclasses.dataclass
class Options:
    graphs: bool = True                 # CUDA graphs for the steady frame (False: the same code, eager)
    dtype: str = "bf16"                 # autocast dtype ("fp32": no autocast)
    compile: str = ""                   # torch.compile mode of the whole steady frame ("" off, "default")
    tensorrt: bool = False              # TensorRT FP16 engines for the encoder, decoder and upsampler
    fp8: bool = False                   # FP8 linears in the rendering head's blocks (compute capability >= 8.9)
    memory: bool = True                 # the long-term memory (when the model has one)
    context: bool = True                # anchor / previous-frame context (False: every frame on its own)
    prev_every: int | None = None       # None: the model's own setting
    cache_keys: bool = True             # the reference reads' key side computed once per clip

    @staticmethod
    def for_speed(speed: str, device) -> "Options":
        """"fast": compile + CUDA graph + TensorRT (when installed) + FP8 (when the GPU has it); "balanced": CUDA graph
        only; "exact": eager bf16; "reference": eager fp32 (also the CPU path)."""
        dev = torch.device(device)
        if dev.type != "cuda" or speed == "reference":
            return Options(graphs=False, dtype="fp32")
        if speed == "exact":
            return Options(graphs=False)
        if speed == "balanced":
            return Options()
        if speed == "fast":
            from .accel import fp8_supported, tensorrt_available

            return Options(compile="default", tensorrt=tensorrt_available(), fp8=fp8_supported(dev))
        raise ValueError(f"speed {speed!r}: fast | balanced | exact | reference")


def cast_weights(module: nn.Module, dtype) -> None:
    """Linear / Conv weights and biases -> ``dtype`` in place (autocast casts them anyway: the same numbers without a
    cast per layer per frame).  Norms, embeddings, gates and buffers keep their dtype."""
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d)):
            m.to(dtype)


class DistilledStream:
    def __init__(self, net, opts: Options | None = None, log=print):
        self.opts = o = opts or Options()
        self.net, self.log = net, log
        cfg = net.config
        self.device = next(net.parameters()).device
        self.scale = float(cfg.inner_scale)
        self.prev_every = int(cfg.prev_every if o.prev_every is None else o.prev_every)
        self.use_memory = bool(cfg.memory) and o.memory and net.generator.mem_reader is not None
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[o.dtype]
        if o.graphs and self.device.type != "cuda":
            raise ValueError("CUDA graphs need a CUDA device (use speed 'reference' on the CPU)")
        net.set_precision(self.dtype, fp8=o.fp8, parts_float32=o.tensorrt)
        self.gen, self.trunk_net = net.generator, net.trunk
        self.enc, self.dec, self.refiner = net.encoder, net.decoder, net.refiner
        self.trunk = ST.StaticTrunk(net)
        self.graphs, self.pool, self.trt = {}, None, {}
        self.enc_fn, self.dec_fn, self.refiner_fn = self.enc, self.dec, self.refiner
        self.steady_fn = self._steady
        if o.compile:
            from torch import _dynamo as dynamo

            dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
            dynamo.config.accumulated_cache_size_limit = max(dynamo.config.accumulated_cache_size_limit, 512)
            self.steady_fn = torch.compile(self._steady, mode=o.compile, dynamic=False)
        self.clip = None

    def autocast(self):
        return torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32)

    # ------------------------------------------------------------------------------------------------ the clip
    @torch.no_grad()
    def reset(self, rgb0, depth0, ids0, focal: float | None, c2w0, refs_folder: str, name: str = "camera0",
              static: bool = False, convention: str = "opengl", max_refs: int = 8, aligned: bool = True,
              infill: bool = True, time0: float = 0.0, memory: bool | None = None, context: bool | None = None,
              native: dict | None = None) -> dict:
        """A new clip of one camera from its first frame: ``rgb0`` (H, W, 3) uint8 at the output size (both sides
        multiples of 16), ``depth0`` (H, W) metres or None, ``ids0`` (H, W) uint8 or None, ``c2w0`` (4, 4)
        camera-to-world in OpenGL axes (required); ``convention`` is that of the references' measured cameras.
        ``memory`` / ``context``: this clip's switches (None: the options').  ``native``: the first frame as the camera
        delivered it, before cropping and resizing to the output size (dict rgb, depth, ids, focal), so that the
        references -- in particular a photo taken by this camera -- are prepared exactly as the full model prepares
        them; None: the output-size frame.  Returns the input builder's info (references used, aligned frames, ...)."""
        from .. import inputs as RI

        t0 = time.perf_counter()
        dev = self.device
        self.ctx_on = self.opts.context if context is None else bool(context)
        self.mem_on = self.use_memory and (self.opts.memory if memory is None else bool(memory))
        rgb0 = np.asarray(rgb0)
        H, W = rgb0.shape[:2]
        if H % 16 or W % 16:
            raise ValueError(f"the output size must be a multiple of 16 on both sides, got {W} x {H}")
        if c2w0 is None:
            raise ValueError("the distilled models need the camera pose (cam_to_world)")
        c2w0 = np.asarray(c2w0, np.float64).reshape(1, 4, 4)
        nat = native or dict(rgb=rgb0, depth=depth0, ids=ids0, focal=focal)
        v0 = RI.view(np.asarray(nat["rgb"])[None],
                     depth=None if nat["depth"] is None else np.asarray(nat["depth"], np.float32)[None], normal=None,
                     iid=None if nat["ids"] is None else np.asarray(nat["ids"], np.uint8)[None], focal=nat["focal"],
                     c2w=c2w0, times=np.array([time0], np.float64), static=bool(static), camera=True)
        v0["name"] = name
        batch, _, info = RI.build_batch([v0], str(refs_folder), short_side=min(H, W), max_refs=max_refs,
                                        aligned=aligned, infill=infill, convention=convention)
        g0 = next(iter(batch["views"].values()))
        if tuple(g0["src_rgb"].shape[-2:]) != (H, W):
            raise ValueError(f"the frame size {W} x {H} is not a render size (expected {tuple(g0['src_rgb'].shape[-2:])})")
        self.out_hw = (H, W)
        self.inner_hw = FP.inner_hw(H, W, self.scale)
        bI = FP.batch_at(R.to_float(batch, dev), self.scale)
        f = float(focal) if focal is not None else 0.5 * W / np.tan(np.radians(30))
        self.prep = FP.FramePrep(self.out_hw, self.inner_hw, f, c2w0[0], dev, ids=ids0 is not None,
                                 infill=infill and depth0 is not None)
        with self.autocast():
            present = self.trunk_net.present_ids(bI, dev)
            ST.uninstall_cached_keys(self.trunk)
            self.trunk.reset(bI, present)
            if self.opts.cache_keys:
                ST.install_cached_keys(self.trunk)
            self._reset_head(bI)
        self.graphs.clear()
        self.n_frames = 0
        self.clip = dict(build_info=info, reset_s=round(time.perf_counter() - t0, 3))
        return info

    def _bind_tensorrt(self) -> None:
        from .accel import trt_part

        h, w = self.inner_hw
        H, W = self.out_hw
        want = dict(encoder=(self.enc, [(1, 3, h, w)]), decoder=(self.dec, [(1, 128, h // 16, w // 16)]))
        if self.refiner is not None:
            want["upsampler"] = (self.refiner, [(1, 3, H, W), (1, 3, H, W)])
        fns = {}
        for name, (m, shapes) in want.items():
            key = (name, tuple(map(tuple, shapes)))
            if key not in self.trt:
                self.trt[key] = trt_part(m, name, shapes, self.device, log=self.log)
            fns[name] = self.trt[key]
        self.enc_fn, self.dec_fn = fns["encoder"], fns["decoder"]
        self.refiner_fn = fns.get("upsampler")

    def _parts_dtype(self):
        return torch.float32 if self.opts.tensorrt else self.net.parts_dtype

    def _reset_head(self, bI) -> None:
        gen, dev = self.gen, self.device
        h, w = self.inner_hw
        gh, gw = h // 16, w // 16
        if self.opts.tensorrt:
            try:
                self._bind_tensorrt()
            except Exception as e:  # noqa: BLE001  (a TensorRT problem must not stop rendering)
                self.log(f"[robotdlss] TensorRT unavailable ({type(e).__name__}: {e}); using PyTorch for the "
                         f"encoder, decoder and upsampler")
                self.opts.tensorrt = False
                self.enc_fn, self.dec_fn, self.refiner_fn = self.enc, self.dec, self.refiner
        self.grid = (gh, gw)
        self.L = L = gh * gw
        key = self.trunk.key
        a, a_valid = MB.BaseModel.aligned_frames(bI).get(key, (None, None))
        self.aligned_valid = a_valid if a_valid is not None else torch.zeros(1, 1, h, w, device=dev)
        self.aligned_add = None
        if a is not None and bool(a_valid.any()):
            a_tok = self._encode(a.float() * 2 - 1).flatten(2).transpose(1, 2)
            cover = F.avg_pool2d(self.aligned_valid, 16).flatten(1)[..., None]
            self.aligned_add = gen.aligned_embed(a_tok) * cover
        self.noise = MT.eval_noise(1, L, dev).contiguous()
        n_txt = gen.txt.shape[1]
        img_ids = gen.ids(0, gh, gw, dev)
        if not gen.chcat:
            img_ids = torch.cat([img_ids, gen.ids(10, gh, gw, dev)])
        txt_ids = torch.stack([torch.zeros(n_txt, dtype=torch.long, device=dev)] * 3
                              + [torch.arange(n_txt, device=dev)], -1)
        rope_img, rope_txt = gen.rope(img_ids), gen.rope(txt_ids)
        rope_full = (torch.cat([rope_txt[0], rope_img[0]], 0), torch.cat([rope_txt[1], rope_img[1]], 0))
        self.ropes = (rope_img, rope_txt, rope_full)
        self.rope_role = {r: gen.rope(gen.ids(FC.ROLE_T[r], gh, gw, dev)) for r in ("anchor", "prev")}
        self.level1 = torch.ones(1, device=dev)
        self.dt0 = torch.zeros(1, device=dev)
        self.anchor_extra = gen.context_extra("anchor", self.dt0, self.level1, L, dev)
        self.reader = gen.mem_reader if self.mem_on and self.ctx_on else None
        if self.reader is not None:
            q_pos, _ = self.reader.query_cells(gh, gw)
            self.q_pos = q_pos.to(dev)
            self.mem_rope = gen.rope(self.reader.rope_ids(gh, gw, dev))
            self.bank = GB.GpuBank(self.reader.cfg, (gh, gw), gen.shape.latent, dev)
        self.in_rgb = torch.zeros(3, *self.out_hw, dtype=torch.uint8, device=dev)
        self.in_depth = torch.zeros(*self.out_hw, device=dev)
        self.in_ids = torch.zeros(*self.out_hw, dtype=torch.uint8, device=dev)
        self.in_c2w = torch.eye(4, device=dev)
        self.t_now = torch.zeros((), dtype=torch.float64, device=dev)
        self.t_last = torch.zeros((), dtype=torch.float64, device=dev)
        self.last_tok = torch.zeros(1, L, gen.shape.latent, device=dev)
        self.anchor_kv = None
        self.prev_kv = None

    # ------------------------------------------------------------------------------------------------ one frame
    def _encode(self, pixels):
        return self.enc_fn(pixels.to(self._parts_dtype())).float()

    def _decode(self, z):
        return self.dec_fn(z.to(self._parts_dtype())).float()

    def _frame_inputs(self):
        g = self.prep(self.in_rgb, self.in_depth, self.in_ids if self.prep.use_ids else None, self.in_c2w)
        return g, self.trunk.frame(g)

    def _embed(self, g, feat):
        """The transformer's input: (hidden, cond, source tokens, source extra, noise)."""
        gen = self.gen
        z_src = self._encode(g["src_rgb"][:, -1].float() * 2 - 1)
        src_tokens = z_src.flatten(2).transpose(1, 2)
        x = self.noise.to(src_tokens.dtype)
        e_t = gen.feat_target(feat.float())
        e_s = gen.feat_source(feat.float())
        infill = (g["src_iid"][:, -1] == R.IID_INFILL)[:, None].float()
        mm = torch.cat([infill, self.aligned_valid.float()], 1)
        m_tok = gen.mask_embed(mm).flatten(2).transpose(1, 2)
        e_t, e_s = e_t + m_tok.to(e_t.dtype), e_s + m_tok.to(e_s.dtype)
        if self.aligned_add is not None:
            e_t = e_t + self.aligned_add.to(e_t.dtype)
        bc = gen.block_cond
        mask_share = F.avg_pool2d(mm.float(), 16).flatten(2).transpose(1, 2)
        cond = F.silu(bc["feat"](bc["norm"](feat.float())) + bc["mask"](mask_share.float()))
        wdt = gen.x_embedder.weight.dtype
        if gen.chcat:
            hidden = gen.x_embedder(torch.cat([x, src_tokens], -1).to(wdt)) + (
                e_t + gen.shape.source_scale * e_s).to(torch.float32)
        else:
            semb = getattr(gen, "src_embedder", gen.x_embedder)
            tgt = gen.x_embedder(x.to(wdt)) + e_t
            src = semb(src_tokens.to(semb.weight.dtype)) + e_s
            hidden = torch.cat([tgt, src], 1)
            cond = torch.cat([cond, cond], 1)
            chan = getattr(gen, "src_chan", None)
            if chan is not None:
                L = src_tokens.shape[1]
                add = chan(src_tokens.to(chan.weight.dtype)).to(hidden.dtype)
                hidden = torch.cat([hidden[:, :L] + add, hidden[:, L:]], 1)
        return hidden, cond, src_tokens, e_s, x

    def _memory(self, src_tokens, e_s, pose):
        gen = self.gen
        mem = self.bank.read(self.t_now, pose)
        src_in = gen.kv_embedder(src_tokens.to(gen.kv_embedder.weight.dtype)).float() + e_s.float()
        tokens = DF.read_memory(self.reader, mem, src_in, self.grid, self.q_pos)
        zeros = torch.zeros(1, tokens.shape[1], gen.kv_embedder.in_features, device=self.device, dtype=src_tokens.dtype)
        kv = DF.group_pass(gen, zeros, tokens, self.mem_rope)
        return dict(kv=kv, beta=gen.mem_beta, row=mem["row"])

    def _render(self, hidden, cond, x, kv_groups, mem):
        v = DF.current_pass(self.gen, hidden, cond, kv_groups, mem, self.ropes)[:, :self.L]
        x = x.float() - v
        z0 = x.transpose(1, 2).reshape(1, self.gen.shape.latent, *self.grid)
        img = (self._decode(z0) + 1) / 2
        return img, z0.flatten(2).transpose(1, 2)

    def _finish(self, img_I):
        H, W = self.out_hw
        draft = img_I if tuple(img_I.shape[-2:]) == (H, W) else F.interpolate(img_I.float(), size=(H, W),
                                                                               mode="bicubic", align_corners=False)
        if self.refiner_fn is not None:
            sim = (self.in_rgb.float() / 255.0)[None]
            pdt = self._parts_dtype()
            y = self.refiner_fn((draft * 2 - 1).to(pdt), (sim * 2 - 1).to(pdt)).float()
            out = ((y + 1) / 2).clamp(0, 1)
        else:
            out = draft.float().clamp(0, 1)
        return out[0]

    def _group(self, role: str, z, dt, extra=None):
        gen = self.gen
        if extra is None:
            extra = gen.context_extra(role, dt, self.level1, self.L, self.device)
        edt = self.dtype if torch.is_autocast_enabled() else torch.float32
        return dict(role=role, kv=DF.group_pass(gen, z, extra.to(edt), self.rope_role[role]))

    @torch.no_grad()
    def _frame0(self):
        with self.autocast():
            g, feat = self._frame_inputs()
            hidden, cond, src_tokens, e_s, x = self._embed(g, feat)
            if self.ctx_on:
                _, a_tok = self._render(hidden, cond, x, [], None)
                self.anchor_kv = self._group("anchor", a_tok, None, self.anchor_extra)
                img, tok = self._render(hidden, cond, x, [self.anchor_kv], None)
            else:
                img, tok = self._render(hidden, cond, x, [], None)
            out = self._finish(img)
            self._after(tok, g)
        return out

    def _after(self, tok, g):
        self.last_tok.copy_(tok.float())
        self.t_last.copy_(self.t_now)
        if self.reader is not None:
            self.bank.offer(tok, self.t_now, g["cam_c2w"].reshape(4, 4).float())

    def _steady(self, refresh: bool):
        """One steady frame (the graph's body).  ``refresh``: compute the previous frame's keys / values from the
        last output; else reuse the stored ones (or none)."""
        with self.autocast():
            g, feat = self._frame_inputs()
            hidden, cond, src_tokens, e_s, x = self._embed(g, feat)
            pose = g["cam_c2w"].reshape(4, 4).float()
            groups, mem = [], None
            if self.ctx_on:
                groups = [self.anchor_kv]
                if self.prev_every > 0:
                    if refresh:
                        dt = (self.t_now - self.t_last).float().reshape(1)
                        prev = self._group("prev", self.last_tok.to(src_tokens.dtype), dt)
                        if self.prev_kv is None:
                            self.prev_kv = dict(role="prev", kv={l: (k.clone(), v.clone())
                                                                 for l, (k, v) in prev["kv"].items()})
                        for l, (k, v) in prev["kv"].items():
                            self.prev_kv["kv"][l][0].copy_(k)
                            self.prev_kv["kv"][l][1].copy_(v)
                    groups = groups + [self.prev_kv]
                if self.reader is not None:
                    mem = self._memory(src_tokens, e_s, pose)
            img, tok = self._render(hidden, cond, x, groups, mem)
            out = self._finish(img)
            self._after(tok, g)
        return out

    def _refresh_due(self, i: int) -> bool:
        e = self.prev_every
        if e <= 0 or not self.ctx_on:
            return False
        return e == 1 or i == 1 or i % e == 0

    # ------------------------------------------------------------------------------------------------ public step
    @torch.no_grad()
    def step(self, rgb, depth, ids, c2w, t: float | None = None) -> torch.Tensor:
        """One frame -> (3, H, W) float in [0, 1] on the device.  Inputs: torch tensors (any device) or NumPy arrays at
        the output size; rgb (3, H, W) or (H, W, 3) uint8 or float [0, 1]; depth (H, W) metres; ids (H, W) uint8 or
        None; c2w (4, 4) camera-to-world in OpenGL axes; ``t`` the frame's time in seconds (default index / 30)."""
        if self.clip is None:
            raise RuntimeError("call reset() with the clip's first frame first")
        i = self.n_frames
        self._load_inputs(rgb, depth, ids, c2w)
        self.t_now.fill_(float(i) / 30.0 if t is None else float(t))
        if i == 0:
            out = self._frame0()
        else:
            refresh = self._refresh_due(i)
            if not self.opts.graphs:
                out = self.steady_fn(refresh)
            else:
                gr = self.graphs.get(refresh)
                if gr is None:
                    gr = self.graphs[refresh] = self._capture(refresh)
                gr[0].replay()
                out = gr[1]
        self.n_frames += 1
        return out

    def _load_inputs(self, rgb, depth, ids, c2w) -> None:
        def as_t(x, dtype=None):
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(np.ascontiguousarray(x))
            return x.to(self.device, non_blocking=True) if dtype is None else x.to(self.device, dtype, non_blocking=True)

        rgb = as_t(rgb)
        if rgb.shape[-1] == 3 and rgb.shape[0] != 3:
            rgb = rgb.permute(2, 0, 1)
        if rgb.dtype != torch.uint8:
            rgb = (rgb.float().clamp(0, 1) * 255).round().to(torch.uint8)
        self.in_rgb.copy_(rgb, non_blocking=True)
        if depth is None:
            self.in_depth.zero_()
        else:
            self.in_depth.copy_(as_t(depth, torch.float32), non_blocking=True)
        if ids is not None:
            self.in_ids.copy_(as_t(ids, torch.uint8), non_blocking=True)
        self.in_c2w.copy_(as_t(c2w, torch.float32).reshape(4, 4), non_blocking=True)

    def _capture(self, refresh: bool):
        """Warm-up runs on a side stream with the state saved and restored (a warm-up must not advance the stream),
        then the capture.  Returns (graph, output tensor)."""
        state = self._save_state()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3 if self.opts.compile else 2):
                self.steady_fn(refresh)
                self._load_state(state)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            out = self.steady_fn(refresh)
        torch.cuda.synchronize()
        self._load_state(state)
        return graph, out

    def _state_tensors(self) -> list:
        ts = [self.last_tok, self.t_last]
        if self.reader is not None:
            ts += self.bank.state()
        if self.prev_kv is not None:
            for k, v in self.prev_kv["kv"].values():
                ts += [k, v]
        return ts

    def _save_state(self):
        return [t.clone() for t in self._state_tensors()]

    def _load_state(self, saved) -> None:
        for a, b in zip(self._state_tensors(), saved):
            a.copy_(b)

    def memory_times(self) -> list:
        """(host; synchronizes) the times of the frames in the memory bank, in seconds."""
        return self.bank.times() if self.reader is not None else []
