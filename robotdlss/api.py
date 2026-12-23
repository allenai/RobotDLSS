"""The public API of RobotDLSS.

    from robotdlss import RobotDLSS, View

    model = RobotDLSS.from_pretrained()                      # weights from the Hugging Face Hub, fast path
    out = model.render(
        views=[View(rgb=rgb, depth=depth, ids=ids, focal=fx, cam_to_world=c2w, static=True, name="front")],
        references="my_clip/refs",                           # a folder with refs.json (see docs/references.md)
        fps=15,
    )
    frames = out["front"]                                    # (T, H, W, 3) uint8, pixel-aligned with the input

A *view* is one camera's simulated video with its optional G-buffer.  All views given to one ``render`` call are
rendered together (they attend to each other), so pass the cameras of one episode in one call.

The distilled variants (``variant="distilled-l"`` etc.: smaller networks distilled from the full model, see
docs/distilled.md) stream one camera at a time; ``open_stream`` renders frame by frame inside a control loop:

    model = RobotDLSS.from_pretrained(variant="distilled-l")
    stream = model.open_stream(references="my_clip/refs", focal=fx, convention="opencv")
    for rgb, depth, ids, c2w in sim:                         # one camera, frame by frame
        frame = stream.step(rgb, depth=depth, ids=ids, cam_to_world=c2w)
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

from . import hub

SPEEDS = ("fast", "balanced", "exact", "reference")
VARIANTS = ("full",) + hub.DISTILLED


@dataclasses.dataclass
class View:
    """One camera of a simulated clip.

    rgb           (T, H, W, 3) uint8: the simulator's color render (any renderer, any look).
    depth         (T, H, W) float, metres along the optical axis (planar depth, not ray length); 0, inf or nan where
                  nothing was hit.  Optional but strongly recommended.
    normal        (T, H, W, 3) unit surface normals in camera space.  Optional: computed from depth when missing.
    ids           (T, H, W) uint8 instance ids: 0 background (the modelled scene: table, walls), 1 the robot,
                  10..254 one id per object, 255 unknown.  The same ids label the reference photos.  Optional.
    focal         focal length in pixels of the given image size (square pixels, principal point at the centre).
    cam_to_world  (4, 4) or (T, 4, 4) camera-to-world matrix in the axis convention given to ``render``.
                  Optional: without it the view has no camera rays (a static camera can still use an aligned
                  reference photo).
    static        True when the camera does not move during the clip.
    name          camera name; a reference photo with ``"camera_of": <name>`` is treated as taken by this camera.
    """

    rgb: np.ndarray
    depth: np.ndarray | None = None
    normal: np.ndarray | None = None
    ids: np.ndarray | None = None
    focal: float | None = None
    cam_to_world: np.ndarray | None = None
    static: bool = False
    name: str | None = None


def _to_opengl(c2w: np.ndarray, T: int, convention: str) -> np.ndarray:
    c = np.asarray(c2w, np.float64)
    if c.shape == (4, 4):
        c = np.repeat(c[None], T, 0)
    if c.shape != (T, 4, 4):
        raise ValueError(f"cam_to_world must be (4, 4) or ({T}, 4, 4), got {c.shape}")
    if convention == "opencv":  # +x right, +y down, +z forward  ->  +x right, +y up, looking along -z
        c = c.copy()
        c[:, :3, 1] *= -1
        c[:, :3, 2] *= -1
    elif convention != "opengl":
        raise ValueError(f"convention {convention!r}: 'opencv' or 'opengl'")
    return c


def render_size(height: int, width: int, short_side: int = 256) -> tuple:
    """The output size (h, w) of an input picture of ``height`` x ``width``: the short side is ``short_side`` and the
    long side follows the aspect ratio, rounded to a multiple of 16 (the input is centre-cropped to that aspect)."""
    if short_side % 16:
        raise ValueError(f"short_side must be a multiple of 16, got {short_side}")
    long = int(round(short_side * max(width, height) / min(width, height) / 16)) * 16
    return (short_side, long) if width >= height else (long, short_side)


def _crop_box(height: int, width: int, out_hw: tuple) -> tuple:
    """(y0, x0, h, w) of the centre crop of a height x width picture with the aspect ratio of ``out_hw``."""
    ab = out_hw[1] / out_hw[0]
    if width / height > ab:
        w = int(round(height * ab))
        return 0, (width - w) // 2, height, w
    h = int(round(width / ab))
    return (height - h) // 2, 0, h, width


def _fit(rgb, depth, ids, focal, out_hw):
    """One camera's frames (T, H, W, ...) at the output size: centre crop to its aspect ratio, area-resized colour,
    nearest-neighbour depth and ids, focal length scaled."""
    import cv2

    H, W = rgb.shape[1:3]
    if (H, W) == tuple(out_hw):
        return rgb, depth, ids, focal
    y0, x0, h, w = _crop_box(H, W, out_hw)
    size = (out_hw[1], out_hw[0])

    def rs(a, interp):
        return np.stack([cv2.resize(np.ascontiguousarray(x[y0:y0 + h, x0:x0 + w]), size, interpolation=interp)
                         for x in a])

    rgb = rs(rgb, cv2.INTER_AREA)
    depth = None if depth is None else rs(np.asarray(depth, np.float32), cv2.INTER_NEAREST)
    ids = None if ids is None else rs(np.asarray(ids, np.uint8), cv2.INTER_NEAREST)
    focal = None if focal is None else float(focal) * out_hw[1] / w
    return rgb, depth, ids, focal


class Stream:
    """A frame-by-frame session of one camera with a distilled model (``RobotDLSS.open_stream``).  The first ``step``
    starts the clip (the references are prepared against that frame); every later ``step`` renders one frame with
    the anchor (first output frame), the previous output frame and the camera's long-term memory."""

    def __init__(self, owner: "RobotDLSS", references: str, focal, static: bool, name: str, convention: str,
                 short_side: int, memory: bool, max_refs: int, aligned: bool, infill: bool, output: str):
        if output not in ("numpy", "torch"):
            raise ValueError(f"output {output!r}: numpy | torch")
        self._owner, self._rt = owner, owner._stream
        self.references, self.focal, self.static, self.name = str(references), focal, bool(static), name
        self.convention, self.short_side, self.memory = convention, int(short_side), bool(memory)
        self.max_refs, self.aligned, self.infill, self.output = int(max_refs), bool(aligned), bool(infill), output
        self.size, self.info, self.frames, self._closed = None, None, 0, False
        owner._session = self

    def _pose(self, c2w):
        import torch

        if isinstance(c2w, torch.Tensor):
            c = c2w.reshape(4, 4)
            c = c if c.dtype == torch.float64 else c.float()
            if self.convention == "opencv":
                c = c * torch.tensor([1.0, -1.0, -1.0, 1.0], device=c.device)
            elif self.convention != "opengl":
                raise ValueError(f"convention {self.convention!r}: 'opencv' or 'opengl'")
            return c
        return _to_opengl(np.asarray(c2w, np.float64).reshape(4, 4), 1, self.convention)[0]

    def step(self, rgb, depth, ids=None, cam_to_world=None, time: float | None = None):
        """Render one frame.  ``rgb`` (H, W, 3) uint8, ``depth`` (H, W) metres, ``ids`` (H, W) uint8 or None,
        ``cam_to_world`` (4, 4) in the session's convention, ``time`` in seconds (default: frame index / 30).  NumPy
        arrays of any size are centre-cropped and resized to the output size on the CPU; torch tensors (e.g. from a
        GPU simulator) must already have the output size ``size`` and stay on the GPU.  Returns (h, w, 3) uint8: a
        NumPy array, or with ``output="torch"`` a tensor on the GPU."""
        import torch

        if self._closed or self._owner._session is not self:
            raise RuntimeError("this stream was closed (a model renders one stream at a time; open a new one)")
        if depth is None or cam_to_world is None:
            raise ValueError("the distilled models need depth and cam_to_world for every frame")
        t = float(self.frames) / 30.0 if time is None else float(time)
        if isinstance(rgb, torch.Tensor):
            rgb_t = rgb if rgb.shape[0] == 3 else rgb.permute(2, 0, 1)
            hw = tuple(rgb_t.shape[-2:])
            if self.size is None:
                self.size = render_size(*hw, self.short_side)
            if hw != tuple(self.size):
                raise ValueError(f"torch inputs must have the output size {self.size} (h, w), got {hw}")
            frame = (rgb_t, depth, ids, self._pose(cam_to_world))
            first = native = None
            if self.frames == 0:
                rgb0 = rgb_t.permute(1, 2, 0)
                rgb0 = rgb0 if rgb0.dtype == torch.uint8 else (rgb0.float().clamp(0, 1) * 255).round().to(torch.uint8)
                first = (rgb0.cpu().numpy(), depth.float().cpu().numpy(),
                         None if ids is None else ids.to(torch.uint8).cpu().numpy(), self.focal)
        else:
            rgb = np.asarray(rgb)
            if self.size is None:
                self.size = render_size(*rgb.shape[:2], self.short_side)
            r, d, i, f = _fit(rgb[None], np.asarray(depth)[None], None if ids is None else np.asarray(ids)[None],
                              self.focal, self.size)
            frame = (r[0], d[0], None if i is None else i[0], self._pose(cam_to_world))
            first = (r[0], d[0], None if i is None else i[0], f)
            native = dict(rgb=rgb, depth=np.asarray(depth, np.float32), ids=None if ids is None else np.asarray(ids),
                          focal=self.focal)
        if self.frames == 0:
            c2w0 = frame[3].cpu().numpy() if isinstance(frame[3], torch.Tensor) else frame[3]
            c2w0 = np.asarray(c2w0, np.float64)
            self.info = self._rt.reset(first[0], first[1], first[2], first[3], c2w0, self.references, name=self.name,
                                       static=self.static, convention=self.convention, max_refs=self.max_refs,
                                       aligned=self.aligned, infill=self.infill, time0=t, memory=self.memory,
                                       native=native)
        out = self._rt.step(*frame, t=t)
        self.frames += 1
        u8 = (out.permute(1, 2, 0) * 255).round().to(torch.uint8)
        return u8 if self.output == "torch" else u8.cpu().numpy()

    def memory_times(self) -> list:
        """The times (s) of the frames in this camera's long-term memory bank (synchronizes the GPU)."""
        return self._rt.memory_times()

    def close(self) -> None:
        self._closed = True


class RobotDLSS:
    """The renderer.  Load it once; every ``render`` call is one clip."""

    def __init__(self, model, fast, speed: str, device, meta: dict, log=print, variant: str = "full", stream=None):
        self._model, self._fast, self.speed, self.device, self.meta, self._log = model, fast, speed, device, meta, log
        self.variant, self._stream, self._session = variant, stream, None

    @classmethod
    def from_pretrained(cls, model: str = hub.MODEL_REPO, flux: str = hub.FLUX_REPO, device: str = "cuda",
                        speed: str = "fast", revision: str | None = None, log=print,
                        variant: str = "full") -> "RobotDLSS":
        """``model`` / ``flux``: Hub repository ids or local folders.  ``speed``:

        "fast"       CUDA graphs + torch.compile.  Highest throughput; the first clip of every new picture size and
                     camera / reference layout compiles for a few minutes.  Use it for batch rendering.
        "balanced"   CUDA graphs only: a few seconds of warm-up per new size, about 1.5x slower than "fast".
        "exact"      caches only, eager PyTorch.
        "reference"  the plain PyTorch model (slowest; for debugging).

        ``variant``: "full" (the full model) or a distilled model, "distilled-l", "distilled-m" or "distilled-s"
        (large, medium, small; one camera at a time, frame by frame; FLUX.2 [klein] is not needed and ``flux`` is ignored).  For the
        distilled models "fast" adds FP8 linear layers on GPUs that have them (Ada, Hopper, Blackwell) and TensorRT
        engines for the small convolutional networks when the ``tensorrt`` package is installed.
        """
        import torch

        from ._core import loader

        if speed not in SPEEDS:
            raise ValueError(f"speed {speed!r}: one of {SPEEDS}")
        if variant not in VARIANTS:
            raise ValueError(f"variant {variant!r}: one of {VARIANTS}")
        t0 = time.time()
        if variant != "full":
            from ._core import distilled

            net = distilled.load(hub.resolve_distilled(model, variant, revision), device)
            dev = torch.device(device)
            stream = net.stream(speed, log=log)
            name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
            log(f"[robotdlss] {variant} loaded in {time.time() - t0:.0f} s ({name}, speed {speed})")
            meta = dict(net.config.info, variant=variant)
            return cls(net, None, speed, dev, meta, log, variant=variant, stream=stream)
        config, weights = hub.resolve_model(model, revision)
        net, meta = loader.load(config, weights, hub.resolve_flux(flux), device)
        fast = loader.make_fast(net, speed, log=log)
        dev = torch.device(device)
        name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
        log(f"[robotdlss] model loaded in {time.time() - t0:.0f} s ({name}, speed {speed})")
        return cls(net, fast, speed, dev, meta, log)

    def render(self, views: list, references: str, fps: float | None = None, times=None, short_side: int = 256,
               temporal: bool = True, convention: str = "opencv", max_refs: int = 8, aligned: bool = True,
               infill: bool = True, reanchor_every_s: float | None = None, pad_to: int | None = None,
               on_frame=None, return_info: bool = False, memory: bool = True):
        """Render one clip.  -> {view name: (T, h, w, 3) uint8}; h = ``short_side`` for landscape pictures and the
        aspect ratio follows the input (both sides multiples of 16).

        references    folder with ``refs.json`` and the reference photos.
        fps / times   frame rate, or the time of every frame in seconds (one of them; default 10 fps).
        short_side    render resolution: 256 is the training resolution and the fastest; 384 and 512 give sharper
                      pictures at a higher cost per frame.
        temporal      True: frames are rendered as a stream (each frame reads the first output frame and the previous
                      one), which keeps textures stable over time.  False: every frame on its own.
        memory        with ``temporal``: the long-term memory.  Every camera keeps a bank of its own earlier output
                      frames (one stored about every second, or when the camera has turned or moved noticeably; up to
                      32, thinned out over time) and every frame reads it, so a region that comes back into view looks
                      as it did before.  The bank lives for one ``render`` call: render a long clip in ONE call.
                      False: only the first and the previous frame are read.
        convention    axis convention of ``cam_to_world``, ``normal`` and the ``c2w`` of reference photos with a
                      measured camera (refs.json ``K`` / ``c2w``): "opencv" (+x right, +y down, +z forward) or
                      "opengl" (+x right, +y up, looking along -z; MuJoCo's cam_xmat).
        aligned       use a same-camera reference photo (refs.json ``camera_of``) as the aligned frame of that view.
        infill        pixels without geometry and without an instance id are filled in from the references.
        max_refs      at most this many references are used, in the order of refs.json (the model was trained with
                      up to 8).
        reanchor_every_s  render a new anchor frame every N seconds (long clips whose content changes a lot).
        pad_to        pad the clip to a multiple of this many frames (repeating the last frame) so that clips of
                      different lengths reuse one compiled program; default 64 with speed "fast", else no padding.
        on_frame      optional callback ``on_frame(t)`` called after frame index t is rendered (progress reporting).
        return_info   also return a dict: picture sizes, references used, aligned frames, timings.
        """
        import torch

        from ._core import inputs, loader

        if self.variant != "full":
            return self._render_distilled(views, references, fps, times, short_side, temporal, convention, max_refs,
                                          aligned, infill, reanchor_every_s, on_frame, return_info, memory)
        T = len(views[0].rgb)
        if any(len(v.rgb) != T for v in views):
            raise ValueError("all views of one render call must have the same number of frames")
        if times is None:
            times = np.arange(T) / float(fps or 10.0)
        times = np.asarray(times, np.float64)
        pad_to = (64 if self.speed == "fast" else 0) if pad_to is None else int(pad_to)
        n = int(np.ceil(T / pad_to) * pad_to) if pad_to else T
        sel = np.minimum(np.arange(n), T - 1)
        if n > T:
            dt = float(times[-1] - times[-2]) if T > 1 else 0.1
            times = np.concatenate([times, times[-1] + dt * np.arange(1, n - T + 1)])
        names = [v.name or f"camera{i}" for i, v in enumerate(views)]
        if len(set(names)) != len(names):
            raise ValueError(f"view names must be unique: {names}")
        packed = []
        for v, name in zip(views, names):
            normal = None if v.normal is None else np.asarray(v.normal, np.float32)
            if normal is not None and convention == "opencv":
                normal = normal * np.array([1.0, -1.0, -1.0], np.float32)
            c2w = None if v.cam_to_world is None else _to_opengl(v.cam_to_world, T, convention)[sel]
            d = inputs.view(np.asarray(v.rgb)[sel], depth=None if v.depth is None else np.asarray(v.depth)[sel],
                            normal=None if normal is None else normal[sel],
                            iid=None if v.ids is None else np.asarray(v.ids)[sel], focal=v.focal, c2w=c2w,
                            times=times, static=v.static, camera=c2w is not None)
            d["name"] = name
            packed.append(d)
        t0 = time.time()
        batch, tt, info = inputs.build_batch(packed, str(references), short_side=short_side, max_refs=max_refs,
                                             aligned=aligned, infill=infill, convention=convention)
        t1 = time.time()
        banks = {}
        out = loader.render(self._model, self._fast, batch, tt, temporal=temporal, device=self.device,
                            anchor_every_s=reanchor_every_s, on_frame=on_frame, memory=memory, banks_out=banks,
                            host_uint8=True)
        res = {}
        for vid, name in zip(sorted(out), names):
            res[name] = np.ascontiguousarray(out[vid][:T].permute(0, 2, 3, 1).numpy())
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        info.update(frames=T, padded_to=n, prepare_s=round(t1 - t0, 2), render_s=round(time.time() - t1, 2),
                    ms_per_camera_frame=round(1000 * (time.time() - t1) / (n * len(views)), 1))
        used = bool(banks)
        info["memory"] = dict(used=used, cameras={})
        if used:
            mem = loader.memory_summary(batch, banks, t_max=float(times[T - 1]))
            info["memory"]["cameras"] = {name: mem[vid] for vid, name in zip(sorted(out), names) if vid in mem}
        return (res, info) if return_info else res

    def _render_distilled(self, views, references, fps, times, short_side, temporal, convention, max_refs, aligned,
                          infill, reanchor_every_s, on_frame, return_info, memory):
        """``render`` with a distilled model: the cameras one after another, each streamed frame by frame."""
        import torch

        if reanchor_every_s is not None:
            raise ValueError("reanchor_every_s is not available for the distilled models")
        T = len(views[0].rgb)
        if any(len(v.rgb) != T for v in views):
            raise ValueError("all views of one render call must have the same number of frames")
        times = np.arange(T) / float(fps or 10.0) if times is None else np.asarray(times, np.float64)
        names = [v.name or f"camera{i}" for i, v in enumerate(views)]
        if len(set(names)) != len(names):
            raise ValueError(f"view names must be unique: {names}")
        rt = self._stream
        res, buckets, per_view, t_prep, t_render = {}, [], {}, 0.0, 0.0
        for v, name in zip(views, names):
            if v.depth is None or v.cam_to_world is None:
                raise ValueError(f"camera {name}: the distilled models need depth and cam_to_world")
            t0 = time.time()
            hw = render_size(*np.asarray(v.rgb).shape[1:3], short_side)
            rgb, depth, ids, focal = _fit(np.asarray(v.rgb), np.asarray(v.depth), None if v.ids is None else
                                          np.asarray(v.ids), v.focal, hw)
            c2w = _to_opengl(v.cam_to_world, T, convention)
            if list(hw) not in buckets:
                buckets.append(list(hw))
            info = rt.reset(rgb[0], depth[0], None if ids is None else ids[0], focal, c2w[0], str(references),
                            name=name, static=v.static, convention=convention, max_refs=max_refs, aligned=aligned,
                            infill=infill, time0=float(times[0]), memory=memory, context=temporal,
                            native=dict(rgb=np.asarray(v.rgb[0]), depth=np.asarray(v.depth[0], np.float32),
                                        ids=None if v.ids is None else np.asarray(v.ids[0]), focal=v.focal))
            dev = self.device
            pin = dev.type == "cuda"
            out = torch.empty((T, *hw, 3), dtype=torch.uint8, pin_memory=pin)
            g_rgb = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev, non_blocking=True)
            g_dep = torch.from_numpy(np.ascontiguousarray(depth, np.float32)).to(dev, non_blocking=True)
            g_ids = None if ids is None else torch.from_numpy(np.ascontiguousarray(ids)).to(dev, non_blocking=True)
            g_c2w = torch.from_numpy(c2w).float().to(dev, non_blocking=True)
            t1 = time.time()
            for t in range(T):
                o = rt.step(g_rgb[t], g_dep[t], None if g_ids is None else g_ids[t], g_c2w[t], t=float(times[t]))
                out[t].copy_((o.permute(1, 2, 0) * 255).round().to(torch.uint8), non_blocking=pin)
                if on_frame is not None:
                    on_frame(t)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_prep, t_render = t_prep + (t1 - t0), t_render + (time.time() - t1)
            res[name] = out.numpy()
            per_view[name] = dict(info=info, memory=rt.memory_times())
        if not return_info:
            return res
        first = per_view[names[0]]["info"]
        info = {k: first.get(k) for k in ("refs_used", "aligned", "measured", "refs_without_their_camera", "groups")}
        info["aligned"] = sorted({a for p in per_view.values() for a in (p["info"].get("aligned") or [])})
        info.update(variant=self.variant, buckets=buckets,
                    infill_share=[(p["info"].get("infill_share") or [0.0])[0] for p in per_view.values()] if infill
                    else [], frames=T, padded_to=T, prepare_s=round(t_prep, 2), render_s=round(t_render, 2),
                    ms_per_camera_frame=round(1000 * t_render / (T * len(views)), 1))
        used = bool(memory and temporal and self._model.generator.mem_reader is not None and self._model.config.memory)
        info["memory"] = dict(used=used, cameras={n: dict(entries=len(p["memory"]), times=p["memory"])
                                                  for n, p in per_view.items()} if used else {})
        return res, info

    def open_stream(self, references: str, focal: float | None = None, static: bool = False, name: str = "camera0",
                    convention: str = "opencv", short_side: int = 256, memory: bool = True, max_refs: int = 8,
                    aligned: bool = True, infill: bool = True, output: str = "numpy") -> Stream:
        """A frame-by-frame session of ONE camera (distilled variants only).  The arguments mean what they mean for
        ``render`` and ``View``; ``focal`` is in pixels of the frames you pass.  Returns a ``Stream``: call
        ``stream.step(rgb, depth, ids, cam_to_world, time)`` once per frame.  Opening a new stream ends the previous
        one (one stream per loaded model at a time)."""
        if self.variant == "full":
            raise ValueError("open_stream needs a distilled variant (from_pretrained(variant='distilled-l'), ...)")
        if self._session is not None:
            self._session.close()
        return Stream(self, references, focal, static, name, convention, short_side, memory, max_refs, aligned,
                      infill, output)

    def release(self) -> None:
        """Return the GPU memory of the last clip to the driver (the model and the compiled programs stay loaded).
        Rendering already frees the clip's inputs and outputs at its end; call this between long clips when other
        programs on the same GPU need the memory PyTorch keeps cached."""
        from ._core import loader

        loader.release(self._fast)  # (distilled: nothing compiled is dropped; the cached GPU memory is returned)

    def render_clip(self, clip_dir: str, out_dir: str | None = None, max_frames: int = 0, video: bool = True, **kw):
        """Render a clip folder (docs/inputs.md) -> ({camera: frames}, info); with ``out_dir`` also write
        ``<camera>.mp4`` (or PNG frames with ``video=False``) and ``render_info.json`` there.  Other keyword arguments
        go to ``render`` (short_side, temporal, memory, max_refs, aligned, infill, reanchor_every_s, pad_to, on_frame)."""
        from . import clip as C

        fixed = {"times", "convention", "return_info"} & set(kw)
        if fixed:
            raise TypeError(f"render_clip takes {sorted(fixed)} from the clip folder; do not pass them")
        c = C.load_clip(clip_dir, max_frames=max_frames)
        res, info = self.render(c.views, c.references, times=c.times, convention=c.convention, return_info=True, **kw)
        if out_dir:
            C.save_outputs(res, out_dir, fps=c.fps, video=video, info=info)
        return res, info
