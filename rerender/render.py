"""Rendering an episode with the RobotDLSS package, and writing the videos.

All cameras of an episode are rendered together in one streaming call with the long-term memory on, at short side
256 (the training resolution).  The output is upsampled to the recorded video size and written with the recorded
file names, frame counts and frame rate.

The model call sits in ``Renderer.render_views`` only.  ``make_renderer("module:Class")`` loads another renderer
with the same two methods (``render_views``, ``release``), e.g. for tests.
"""
from __future__ import annotations

import importlib
import os
import time
from pathlib import Path

import numpy as np

PAD_TO = 64                  # clips are padded to a multiple of 64 frames: few compiled programs for all lengths
SHORT_SIDE = 256


class Renderer:
    """RobotDLSS loaded once per process.  ``render_views(views, references, times, convention)`` ->
    ({camera: (T, h, w, 3) uint8 at the render size}, info)."""

    def __init__(self, model: str | None = None, flux: str | None = None, speed: str = "fast", device: str = "cuda",
                 short_side: int = SHORT_SIDE, pad_to: int = PAD_TO, log=print):
        from robotdlss import RobotDLSS
        kw = {k: v for k, v in dict(model=model, flux=flux).items() if v}
        self.model = RobotDLSS.from_pretrained(device=device, speed=speed, log=log, **kw)
        self.speed, self.short_side, self.pad_to, self.log = speed, int(short_side), int(pad_to), log

    def render_views(self, views: list, references: str, times, convention: str = "opencv") -> tuple:
        """The one call into the model.  ``views``: dicts with name, rgb, depth, ids, focal, c2w, static (all
        cameras of one episode); ``times``: seconds per frame; ``convention``: axes of ``c2w``."""
        from robotdlss import View
        vs = [View(rgb=v["rgb"], depth=v["depth"], ids=v["ids"], focal=float(v["focal"]), cam_to_world=v["c2w"],
                   static=bool(v["static"]), name=v["name"]) for v in views]
        out, info = self.model.render(vs, str(references), times=list(times), short_side=self.short_side,
                                      temporal=True, memory=True, convention=convention, pad_to=self.pad_to,
                                      return_info=True)
        return out, info

    def release(self) -> None:
        """Return the GPU memory of the last episode to the driver (the model stays loaded)."""
        self.model.release()


def make_renderer(spec: str = "robotdlss", **kw):
    """``"robotdlss"``: the RobotDLSS package; ``"module:Class"``: any class with the same interface."""
    if spec in ("", "robotdlss"):
        return Renderer(**kw)
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr)(**kw)


def upsample(frames: np.ndarray, size: tuple, device: str = "cuda") -> np.ndarray:
    """(T, h, w, 3) uint8 -> (T, H, W, 3) uint8 at ``size`` = (W, H), bilinear (half-pixel centres), 64 frames at a
    time on the GPU when there is one."""
    import torch
    import torch.nn.functional as F
    W, H = size
    if frames.shape[1:3] == (H, W):
        return frames
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    out = []
    for a in range(0, len(frames), 64):
        y = torch.from_numpy(np.ascontiguousarray(frames[a:a + 64])).to(dev).permute(0, 3, 1, 2).float().div(255)
        y = F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)
        out.append(y.clamp(0, 1).mul(255).add(0.5).floor().to(torch.uint8).permute(0, 2, 3, 1).cpu())
    return torch.cat(out).numpy()


def write_mp4(frames: np.ndarray, path, rate, crf: int = 23) -> None:
    """H.264 yuv420p, +faststart, written to a temporary name and renamed (a crash never leaves a partial file)."""
    import av
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.mp4")
    with av.open(str(tmp), "w", options={"movflags": "+faststart"}) as c:
        s = c.add_stream("libx264", rate=rate)
        s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        s.options = {"crf": str(crf), "preset": "medium"}
        for f in frames:
            for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)
    os.replace(tmp, path)


def episode_views(ep, frames: dict, gbuf: dict, static: dict) -> list:
    """The per-camera inputs of ``Renderer.render_views`` (OpenCV camera-to-world)."""
    return [dict(name=c, rgb=frames[c], depth=gbuf[c]["depth"], ids=gbuf[c]["ids"], focal=float(gbuf[c]["K"][0, 0, 0]),
                 c2w=np.asarray(gbuf[c]["c2w_cv"], np.float64), static=bool(static[c])) for c in ep.cameras]


def render_episode(renderer, ep, frames: dict, gbuf: dict, static: dict, refs_dir: str, device: str = "cuda") -> tuple:
    """-> ({camera: (T, H, W, 3) uint8 at the camera's recorded size}, info)."""
    import torch
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    res, info = renderer.render_views(episode_views(ep, frames, gbuf, static), refs_dir, ep.times(), "opencv")
    t1 = time.time()
    out = {c: upsample(res[c], (frames[c].shape[2], frames[c].shape[1]), device) for c in ep.cameras}
    info = dict(info, wall_render_s=round(t1 - t0, 2), upsample_s=round(time.time() - t1, 2))
    if cuda:                                       # PyTorch's peak during this episode (the image editor included)
        info["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    return out, info
