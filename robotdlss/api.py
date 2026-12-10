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
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

from . import hub

SPEEDS = ("fast", "balanced", "exact", "reference")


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


class RobotDLSS:
    """The renderer.  Load it once; every ``render`` call is one clip."""

    def __init__(self, model, fast, speed: str, device, meta: dict, log=print):
        self._model, self._fast, self.speed, self.device, self.meta, self._log = model, fast, speed, device, meta, log

    @classmethod
    def from_pretrained(cls, model: str = hub.MODEL_REPO, flux: str = hub.FLUX_REPO, device: str = "cuda",
                        speed: str = "fast", revision: str | None = None, log=print) -> "RobotDLSS":
        """``model`` / ``flux``: Hub repository ids or local folders.  ``speed``:

        "fast"       CUDA graphs + torch.compile.  Highest throughput; the first clip of every new picture size and
                     camera / reference layout compiles for a few minutes.  Use it for batch rendering.
        "balanced"   CUDA graphs only: a few seconds of warm-up per new size, about 1.5x slower than "fast".
        "exact"      caches only, eager PyTorch.
        "reference"  the plain PyTorch model (slowest; for debugging).
        """
        import torch

        from ._core import loader

        if speed not in SPEEDS:
            raise ValueError(f"speed {speed!r}: one of {SPEEDS}")
        t0 = time.time()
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

    def release(self) -> None:
        """Return the GPU memory of the last clip to the driver (the model and the compiled programs stay loaded).
        Rendering already frees the clip's inputs and outputs at its end; call this between long clips when other
        programs on the same GPU need the memory PyTorch keeps cached."""
        from ._core import loader

        loader.release(self._fast)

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
