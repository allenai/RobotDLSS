"""The clip folder: one simulated episode (one or more cameras) and its reference photos, on disk.

    my_clip/
      clip.json
      cameras/<name>/rgb/000000.png, 000001.png, ...     (or cameras/<name>/rgb.mp4)
      cameras/<name>/depth.npz        key "depth"   (T, H, W) float16 / float32, metres        [optional]
      cameras/<name>/ids.npz          key "ids"     (T, H, W) uint8                            [optional]
      cameras/<name>/normal.npz       key "normal"  (T, H, W, 3) float16 / float32             [optional]
      cameras/<name>/cam_to_world.npy (4, 4) or (T, 4, 4)                                      [optional]
      refs/refs.json + the reference photos, masks and id maps

    clip.json = {"format": "robotdlss-clip-v1", "fps": 15.0, "convention": "opencv",
                 "cameras": [{"name": "front", "static": true, "focal": 611.2}, ...],
                 "times": [0.0, 0.066, ...]}        # optional: the time of every frame in seconds (else frame / fps)
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

FORMAT = "robotdlss-clip-v1"


@dataclasses.dataclass
class Clip:
    views: list
    references: str
    fps: float
    times: np.ndarray
    convention: str
    meta: dict


def _read_rgb(cam: Path, max_frames: int) -> np.ndarray:
    import cv2

    if (cam / "rgb").is_dir():
        files = sorted(p for p in (cam / "rgb").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if not files:
            raise FileNotFoundError(f"{cam / 'rgb'}: no png / jpg frames")
        files = files[: max_frames or None]
        frames = []
        for f in files:
            im = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(f)
            frames.append(im[..., ::-1])
        return np.ascontiguousarray(np.stack(frames))
    video = cam / "rgb.mp4"
    if not video.is_file():
        raise FileNotFoundError(f"{cam}: neither rgb/ nor rgb.mp4")
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok or (max_frames and len(frames) >= max_frames):
            break
        frames.append(im[..., ::-1])
    cap.release()
    if not frames:
        raise RuntimeError(f"{video}: no frames decoded")
    return np.ascontiguousarray(np.stack(frames))


def _npz(path: Path, key: str, T: int):
    if not path.is_file():
        return None
    with np.load(path) as z:
        a = z[key] if key in z.files else z[z.files[0]]
        return np.asarray(a[:T])


def load_clip(clip_dir: str, max_frames: int = 0) -> Clip:
    from .api import View

    root = Path(clip_dir)
    doc = json.loads((root / "clip.json").read_text())
    if doc.get("format") != FORMAT:
        raise ValueError(f"{root / 'clip.json'}: format must be {FORMAT!r}, got {doc.get('format')!r}")
    fps = float(doc.get("fps") or 10.0)
    views, T = [], None
    for cam in doc["cameras"]:
        d = root / "cameras" / cam["name"]
        rgb = _read_rgb(d, max_frames)
        T = len(rgb) if T is None else T
        if len(rgb) != T:
            raise ValueError(f"camera {cam['name']}: {len(rgb)} frames, the first camera has {T}")
        c2w = np.load(d / "cam_to_world.npy") if (d / "cam_to_world.npy").is_file() else None
        if c2w is not None and c2w.ndim == 3:
            c2w = c2w[:T]
        views.append(View(rgb=rgb, depth=_npz(d / "depth.npz", "depth", T), normal=_npz(d / "normal.npz", "normal", T),
                          ids=_npz(d / "ids.npz", "ids", T), focal=cam.get("focal"), cam_to_world=c2w,
                          static=bool(cam.get("static", False)), name=cam["name"]))
    times = np.asarray(doc["times"][:T], np.float64) if doc.get("times") else np.arange(T) / fps
    return Clip(views=views, references=str(root / "refs"), fps=fps, times=times,
                convention=doc.get("convention", "opencv"), meta=doc)


def save_clip(clip_dir: str, views: list, fps: float, convention: str = "opencv", refs_from: str | None = None,
              times=None, extra: dict | None = None) -> None:
    """Write views (``robotdlss.View``) as a clip folder.  ``convention``: the axis convention of the views'
    ``cam_to_world`` and ``normal`` ("opencv" or "opengl"); ``refs_from``: an existing reference folder to copy;
    ``times``: optional per-frame times in seconds."""
    import shutil

    import cv2

    root = Path(clip_dir)
    cams = []
    for i, v in enumerate(views):
        name = v.name or f"camera{i}"
        d = root / "cameras" / name
        (d / "rgb").mkdir(parents=True, exist_ok=True)
        for t, im in enumerate(np.asarray(v.rgb)):
            cv2.imwrite(str(d / "rgb" / f"{t:06d}.png"), np.ascontiguousarray(im[..., ::-1]))
        if v.depth is not None:
            np.savez_compressed(d / "depth.npz", depth=np.asarray(v.depth, np.float32))
        if v.ids is not None:
            ids = np.asarray(v.ids)
            if ids.min() < 0 or ids.max() > 255:
                raise ValueError(f"camera {name}: instance ids must be in 0..255, got {ids.min()}..{ids.max()}")
            np.savez_compressed(d / "ids.npz", ids=ids.astype(np.uint8))
        if v.normal is not None:
            np.savez_compressed(d / "normal.npz", normal=np.asarray(v.normal, np.float16))
        if v.cam_to_world is not None:
            np.save(d / "cam_to_world.npy", np.asarray(v.cam_to_world, np.float64))
        cams.append(dict(name=name, static=bool(v.static), focal=None if v.focal is None else float(v.focal)))
    if refs_from:
        shutil.copytree(refs_from, root / "refs", dirs_exist_ok=True)
    if convention not in ("opencv", "opengl"):
        raise ValueError(f"convention {convention!r}: 'opencv' or 'opengl'")
    doc = dict(format=FORMAT, fps=float(fps), convention=convention, cameras=cams, **(extra or {}))
    if times is not None:
        doc["times"] = [float(t) for t in times]
    (root / "clip.json").write_text(json.dumps(doc, indent=1))


def write_video(path: str, frames: np.ndarray, fps: float, crf: int = 16) -> None:
    """(T, H, W, 3) uint8 -> H.264 mp4 (yuv420p, faststart)."""
    import av

    h, w = frames.shape[1:3]
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as out:
        from fractions import Fraction

        st = out.add_stream("libx264", rate=Fraction(fps).limit_denominator(1000))
        st.width, st.height, st.pix_fmt = w - w % 2, h - h % 2, "yuv420p"
        st.options = {"crf": str(crf), "preset": "medium"}
        for f in frames:
            fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(f[: st.height, : st.width]), format="rgb24")
            for pkt in st.encode(fr):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)


def save_outputs(res: dict, out_dir: str, fps: float, video: bool = True, info: dict | None = None) -> None:
    import cv2

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, frames in res.items():
        done = False
        if video:
            try:
                write_video(str(out / f"{name}.mp4"), frames, fps)
                done = True
            except ImportError:
                pass
        if not done:
            (out / name).mkdir(exist_ok=True)
            for t, im in enumerate(frames):
                cv2.imwrite(str(out / name / f"{t:06d}.png"), np.ascontiguousarray(im[..., ::-1]))
    if info is not None:
        (out / "render_info.json").write_text(json.dumps(info, indent=1))
