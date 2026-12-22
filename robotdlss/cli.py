"""Command line:  robotdlss render | check | info

    robotdlss render my_clip --out out/            render a clip folder (docs/inputs.md) to out/<camera>.mp4
    robotdlss render my_clip --out out/ --variant distilled-30     the same with a distilled model
    robotdlss check  my_clip                       validate a clip folder without a GPU; writes my_clip/check.jpg
    robotdlss info                                 versions, GPU, the Hugging Face cache folder
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _centre_point(v, convention: str) -> np.ndarray:
    """World point that camera v sees at the centre of frame 0 (its depth there, or 1 m without depth)."""
    H, W = v.rgb.shape[1:3]
    d = 1.0
    if v.depth is not None:
        z = np.asarray(v.depth[0], np.float64)[H // 2 - 2:H // 2 + 3, W // 2 - 2:W // 2 + 3]
        z = z[np.isfinite(z) & (z > 0)]
        d = float(np.median(z)) if z.size else 1.0
    c2w = np.asarray(v.cam_to_world, np.float64)
    c2w = c2w[0] if c2w.ndim == 3 else c2w
    return (c2w @ np.array([0.0, 0.0, d if convention == "opencv" else -d, 1.0]))[:3]


def _check(clip_dir: str, sheet: bool = True, max_frames: int = 0) -> int:
    """Validate a clip folder: shapes, id conventions, references.  Prints problems; returns their number."""
    import cv2

    from . import clip as C
    from ._core import refcam

    problems, notes = [], []
    c = C.load_clip(clip_dir, max_frames=max_frames)
    T = len(c.views[0].rgb)
    notes.append(f"{len(c.views)} camera(s), {T} frames, {c.fps:g} fps, convention {c.convention}")
    scene_ids = set()
    for v in c.views:
        H, W = v.rgb.shape[1:3]
        tag = f"camera {v.name}"
        if v.rgb.dtype != np.uint8 or v.rgb.shape[-1] != 3:
            problems.append(f"{tag}: rgb must be (T, H, W, 3) uint8, got {v.rgb.shape} {v.rgb.dtype}")
        if v.depth is None:
            notes.append(f"{tag}: no depth (rendering works, geometry cues are weaker)")
        else:
            if v.depth.shape != (T, H, W):
                problems.append(f"{tag}: depth {v.depth.shape} does not match rgb {(T, H, W)}")
            d = np.asarray(v.depth[0], np.float32)
            ok = np.isfinite(d) & (d > 0)
            if ok.any():
                lo, hi = float(d[ok].min()), float(d[ok].max())
                notes.append(f"{tag}: depth {lo:.2f}..{hi:.2f} m, {100 * (1 - ok.mean()):.0f}% without a hit")
                if hi > 100 or lo < 0.001:
                    problems.append(f"{tag}: depth range {lo:.3g}..{hi:.3g} does not look like metres")
                elif lo < 0.01:
                    notes.append(f"{tag}: nearest depth {lo * 1000:.1f} mm (fine for a wrist camera; check the unit otherwise)")
            else:
                problems.append(f"{tag}: depth has no valid pixel in frame 0")
        if v.ids is None:
            notes.append(f"{tag}: no instance ids (references are matched by content only)")
        else:
            if v.ids.shape != (T, H, W) or v.ids.dtype != np.uint8:
                problems.append(f"{tag}: ids must be (T, H, W) uint8, got {v.ids.shape} {v.ids.dtype}")
            ids = sorted(int(i) for i in np.unique(v.ids[:: max(1, T // 8)]))
            bad = [i for i in ids if 2 <= i <= 9]
            if bad:
                problems.append(f"{tag}: ids {bad} are reserved (use 0 background, 1 robot, 10..254 objects, 255 unknown)")
            scene_ids.update(i for i in ids if 10 <= i <= 254)
            notes.append(f"{tag}: ids {ids}")
        if v.focal is None:
            notes.append(f"{tag}: no focal length (a 60 degree horizontal field of view is assumed)")
        if v.cam_to_world is None:
            notes.append(f"{tag}: no cam_to_world (no camera rays)")
        elif not v.static and np.asarray(v.cam_to_world).ndim == 2:
            problems.append(f"{tag}: a moving camera needs one cam_to_world per frame, (T, 4, 4)")
    refs_dir = Path(c.references)
    refs = []
    if not (refs_dir / "refs.json").is_file():
        problems.append(f"{refs_dir / 'refs.json'} is missing: at least one reference photo is needed")
    else:
        refs = json.loads((refs_dir / "refs.json").read_text()).get("refs", [])
        if not 1 <= len(refs):
            problems.append("refs.json lists no reference")
        if len(refs) > 8:
            notes.append(f"{len(refs)} references: only the first 8 are used (order them by usefulness)")
        names = {v.name for v in c.views}
        by_name = {v.name: v for v in c.views}
        ref_ids = set()
        for r in refs:
            f = refs_dir / r.get("file", "")
            if not f.is_file():
                problems.append(f"reference {r.get('file')!r}: file not found")
                continue
            kind = r.get("kind")
            if kind not in ("frame", "overview", "crop", "isolated"):
                problems.append(f"reference {r['file']}: kind must be frame | overview | crop | isolated, got {kind!r}")
            if kind in ("crop", "isolated"):
                if r.get("iid") is None or not r.get("mask"):
                    problems.append(f"reference {r['file']}: an object photo needs 'iid' and 'mask'")
                elif not (refs_dir / r["mask"]).is_file():
                    problems.append(f"reference {r['file']}: mask {r['mask']!r} not found")
                elif 10 <= int(r["iid"]) <= 254:
                    ref_ids.add(int(r["iid"]))
            elif r.get("iid_map"):
                if not (refs_dir / r["iid_map"]).is_file():
                    problems.append(f"reference {r['file']}: iid_map {r['iid_map']!r} not found")
                else:
                    m = cv2.imread(str(refs_dir / r["iid_map"]), cv2.IMREAD_UNCHANGED)
                    ref_ids.update(int(i) for i in np.unique(m) if 10 <= i <= 254)
            else:
                notes.append(f"reference {r['file']}: no iid_map (the whole photo counts as unknown, id 255)")
            if r.get("camera_of") and r["camera_of"] not in names:
                notes.append(f"reference {r['file']}: camera_of {r['camera_of']!r} is not a camera of this clip "
                             f"{sorted(names)}; it is used as a scene overview")
            elif r.get("camera_of"):
                v = by_name[r["camera_of"]]
                im = cv2.imread(str(f), cv2.IMREAD_COLOR)
                H, W = v.rgb.shape[1:3]
                if not v.static:
                    problems.append(f"reference {r['file']}: camera_of {v.name!r} is a moving camera (only a static "
                                    f"camera can have an aligned photo; remove camera_of)")
                elif im is not None and abs(im.shape[1] / im.shape[0] - W / H) > 0.01 * W / H:
                    problems.append(f"reference {r['file']}: a camera_of photo must have the camera's aspect ratio "
                                    f"({im.shape[1]}x{im.shape[0]} vs {W}x{H})")
            if r.get("K") is not None or r.get("c2w") is not None:
                if r.get("camera_of") in names and by_name[r["camera_of"]].static:
                    notes.append(f"reference {r['file']}: K / c2w are not used (camera_of makes the photo the aligned "
                                 f"frame of camera {r['camera_of']!r})")
                    m = None
                else:
                    try:
                        m = refcam.parse(r, c.convention)
                    except ValueError as e:
                        problems.append(str(e))
                        m = None
                posed = [v for v in c.views if v.cam_to_world is not None]
                if m is not None and not posed:
                    problems.append(f"reference {r['file']}: K / c2w need at least one camera of this clip with "
                                    f"cam_to_world (the photo's pose is given in the clip's world frame)")
                elif m is not None:
                    K, c2w = m
                    notes.append(f"reference {r['file']}: measured camera (K, and c2w in the clip's convention "
                                 f"{c.convention!r})")
                    im = cv2.imread(str(f), cv2.IMREAD_COLOR)
                    if im is not None:
                        h, w = im.shape[:2]
                        if not (0.25 * w < K[0, 2] < 0.75 * w and 0.25 * h < K[1, 2] < 0.75 * h):
                            notes.append(f"reference {r['file']}: the principal point ({K[0, 2]:.0f}, {K[1, 2]:.0f}) "
                                         f"is far from the centre of the {w}x{h} photo; K must be in pixels of this "
                                         f"photo file (was it calibrated at another resolution?)")
                    x = np.linalg.inv(c2w) @ np.append(_centre_point(posed[0], c.convention), 1.0)
                    if x[2] >= 0:  # c2w is in OpenGL axes here: the camera looks along -z
                        notes.append(f"reference {r['file']}: the point that camera {posed[0].name!r} sees at the "
                                     f"centre of frame 0 is behind this photo's camera; if the photo shows that part "
                                     f"of the scene, its c2w uses the wrong axis convention (the clip declares "
                                     f"{c.convention!r})")
        missing = sorted(scene_ids - ref_ids)
        if missing:
            notes.append(f"objects without a reference (ids {missing}): they are rendered from the scene photos only")
        unused = sorted(ref_ids - scene_ids)
        if unused and scene_ids:
            notes.append(f"reference ids {unused} do not appear in the simulated frames that were checked")
    for n in notes:
        print(f"  note     {n}")
    for p in problems:
        print(f"  PROBLEM  {p}")
    if sheet:
        try:
            _sheet(c, refs, refs_dir, Path(clip_dir) / "check.jpg")
            print(f"  wrote    {Path(clip_dir) / 'check.jpg'} (frame 0 of every camera with id outlines, then the references)")
        except Exception as e:  # noqa: BLE001
            print(f"  note     no check sheet ({e})")
    print(f"{'OK' if not problems else 'NOT OK'}: {len(problems)} problem(s)")
    return len(problems)


def _outline(img, ids):
    import cv2

    out = img.copy()
    rng = np.random.RandomState(0)
    colors = rng.randint(64, 255, (256, 3))
    for i in np.unique(ids):
        if i in (0, 255):
            continue
        cs, _ = cv2.findContours((ids == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, tuple(int(x) for x in colors[int(i)]), 2)
        ys, xs = np.nonzero(ids == i)
        cv2.putText(out, str(int(i)), (int(xs.mean()), int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def _sheet(c, refs, refs_dir: Path, path: Path, h: int = 320) -> None:
    import cv2

    def fit(im):
        return cv2.resize(im, (max(2, int(im.shape[1] * h / im.shape[0])), h), interpolation=cv2.INTER_AREA)

    rows = [[fit(_outline(np.ascontiguousarray(v.rgb[0][..., ::-1]), v.ids[0]) if v.ids is not None
                 else np.ascontiguousarray(v.rgb[0][..., ::-1])) for v in c.views]]
    cells = []
    for r in refs[:8]:
        im = cv2.imread(str(refs_dir / r["file"]), cv2.IMREAD_COLOR)
        if im is None:
            continue
        if r.get("mask") and (refs_dir / r["mask"]).is_file():
            m = cv2.imread(str(refs_dir / r["mask"]), cv2.IMREAD_GRAYSCALE)
            im = _outline(im, np.where(m > 0, int(r.get("iid", 10)), 0).astype(np.uint8))
        elif r.get("iid_map") and (refs_dir / r["iid_map"]).is_file():
            im = _outline(im, cv2.imread(str(refs_dir / r["iid_map"]), cv2.IMREAD_UNCHANGED))
        cells.append(fit(im))
    for i in range(0, len(cells), 4):
        rows.append(cells[i:i + 4])
    width = max(sum(x.shape[1] for x in row) for row in rows)
    canvas = [np.hstack(row + [np.zeros((h, width - sum(x.shape[1] for x in row), 3), np.uint8)]) for row in rows]
    cv2.imwrite(str(path), np.vstack(canvas), [cv2.IMWRITE_JPEG_QUALITY, 88])


def _info() -> int:
    import platform

    import robotdlss

    print(f"robotdlss {robotdlss.__version__}, python {platform.python_version()}")
    try:
        import torch

        print(f"torch {torch.__version__}, cuda available {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"gpu {p.name}, {p.total_memory / 2**30:.0f} GiB")
    except ImportError:
        print("torch is not installed")
    try:
        from huggingface_hub import constants

        print(f"model files are cached under {constants.HF_HUB_CACHE}")
    except ImportError:
        print("huggingface_hub is not installed")
    for mod in ("diffusers", "transformers", "peft", "safetensors", "triton", "av"):
        try:
            m = __import__(mod)
            print(f"{mod} {getattr(m, '__version__', '?')}")
        except ImportError:
            print(f"{mod}: not installed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="robotdlss", description="RobotDLSS: sim-to-real rendering from reference images")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render a clip folder")
    r.add_argument("clip")
    r.add_argument("--out", required=True)
    r.add_argument("--short-side", type=int, default=256, help="render resolution (256 fastest; 384 / 512 sharper)")
    r.add_argument("--speed", default="fast", choices=["fast", "balanced", "exact", "reference"])
    r.add_argument("--per-frame", action="store_true", help="render every frame on its own (no temporal context)")
    r.add_argument("--no-memory", action="store_true", help="do not use the long-term memory (each frame reads only the "
                   "first and the previous frame)")
    r.add_argument("--max-frames", type=int, default=0)
    r.add_argument("--png", action="store_true", help="write PNG frames instead of mp4")
    r.add_argument("--variant", default="full", choices=["full", "distilled-30", "distilled-50", "distilled-100"],
                   help="the full model, or a smaller distilled model (one camera at a time, frame by frame)")
    r.add_argument("--model", default=None, help="local folder or Hub id of the RobotDLSS weights")
    r.add_argument("--flux", default=None, help="local folder or Hub id of FLUX.2 [klein] 4B")
    r.add_argument("--revision", default=None, help="revision of the weights repository")
    r.add_argument("--device", default="cuda")
    r.add_argument("--max-refs", type=int, default=8, help="use at most this many references (order of refs.json)")
    r.add_argument("--no-infill", action="store_true", help="do not fill pixels without geometry from the references")
    r.add_argument("--no-aligned", action="store_true", help="do not use same-camera photos as aligned frames")
    r.add_argument("--reanchor-every-s", type=float, default=None, help="new anchor frame every N seconds")
    r.add_argument("--pad-to", type=int, default=None, help="pad clips to a multiple of N frames (default 64 with --speed fast)")
    c = sub.add_parser("check", help="validate a clip folder (no GPU needed)")
    c.add_argument("clip")
    c.add_argument("--no-sheet", action="store_true")
    sub.add_parser("info", help="versions and GPU")
    a = ap.parse_args(argv)
    if a.cmd == "info":
        return _info()
    if a.cmd == "check":
        return 1 if _check(a.clip, sheet=not a.no_sheet) else 0
    from . import hub
    from .api import RobotDLSS

    if _check(a.clip, sheet=False, max_frames=a.max_frames):
        print("fix the problems above (or see docs/inputs.md), then render again")
        return 1
    if a.speed == "fast":
        print("[robotdlss] speed fast: the first clip of a new picture size compiles for a few minutes "
              "(use --speed balanced for a quick test)")
    model = RobotDLSS.from_pretrained(a.model or hub.MODEL_REPO, a.flux or hub.FLUX_REPO, device=a.device, speed=a.speed,
                                      revision=a.revision, variant=a.variant)
    res, info = model.render_clip(a.clip, a.out, max_frames=a.max_frames, video=not a.png, short_side=a.short_side,
                                  temporal=not a.per_frame, memory=not a.no_memory, max_refs=a.max_refs,
                                  infill=not a.no_infill,
                                  aligned=not a.no_aligned, pad_to=a.pad_to,
                                  reanchor_every_s=a.reanchor_every_s if a.variant == "full" else None)
    shapes = {k: list(v.shape) for k, v in res.items()}
    if a.variant != "full" and a.reanchor_every_s is not None:
        print("[robotdlss] note: --reanchor-every-s is not used by the distilled models")
    print(f"[robotdlss] wrote {a.out}: {shapes}, {info['ms_per_camera_frame']} ms per camera-frame "
          f"(includes warm-up on the first clip)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
