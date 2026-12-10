from __future__ import annotations
import dataclasses
import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from . import batching as R
from . import refcam

W = ""
VIEW_BUCKETS = R.make_buckets(256, 1024, 16)
REF_BUCKETS = R.ref_buckets(256, 16)
_PACKER = R.RobotDLSSDataset(None, R.ReaderConfig())


def ref_item(
    rgb: np.ndarray, iid_map: np.ndarray, iid: int, kind: str, camera: tuple | None = None, group: int = 0
) -> dict:
    h, w = rgb.shape[:2]
    K, c2w = (np.zeros((3, 3), np.float32), np.eye(4, dtype=np.float32)) if camera is None else camera
    return dict(
        hw=(h, w),
        rgb=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
        iid_map=torch.from_numpy(np.ascontiguousarray(iid_map.astype(np.uint8))),
        iid=torch.tensor(int(iid)),
        kind=torch.tensor(R.REF_KIND[kind]),
        same_view=torch.tensor(-1, dtype=torch.int64),
        cam_K=torch.from_numpy(np.asarray(K, np.float32)),
        cam_c2w=torch.from_numpy(np.asarray(c2w, np.float32)),
        camera_valid=torch.tensor(camera is not None),
        camera_group=torch.tensor(group, dtype=torch.int64),
    )


def fit_picture(
    img: np.ndarray, ids: np.ndarray | None, win: R.Window | None = None
) -> tuple[np.ndarray, np.ndarray, R.Window, tuple]:
    hn, wn = img.shape[:2]
    if win is None:
        bucket = R.pick_bucket(hn, wn, REF_BUCKETS)
        win = R.center_window((hn, wn), bucket)
    else:
        bucket = R.pick_bucket(win.h * hn, win.w * wn, REF_BUCKETS)
    rgb = R.resample(np.ascontiguousarray(img[..., :3]), win, bucket, "area")
    full = np.full((hn, wn), R.IID_INVALID, np.uint8) if ids is None else ids
    return (rgb, R.resample(full, win, bucket, "nearest", R.IID_INVALID), win, bucket)


def affine3(win: R.Window, native_hw, out_hw) -> np.ndarray:
    m, _ = R._affine(win, native_hw, out_hw)
    return np.vstack([m, [0.0, 0.0, 1.0]])


def same_camera_ref(
    img: np.ndarray,
    ids: np.ndarray | None,
    view: dict,
    view_win: R.Window,
    native_hw: tuple,
    kind: str,
    iid: int = R.IID_INVALID,
) -> tuple[dict, np.ndarray]:
    hn, wn = native_hw
    if abs(img.shape[1] / img.shape[0] - wn / hn) > 0.01 * wn / hn:
        raise ValueError(f"a camera_of photo must have the camera's aspect: {img.shape[1]}x{img.shape[0]} vs {wn}x{hn}")
    img = cv2.resize(img, (wn, hn), interpolation=cv2.INTER_AREA) if img.shape[:2] != (hn, wn) else img
    if ids is not None and ids.shape[:2] != (hn, wn):
        ids = cv2.resize(ids, (wn, hn), interpolation=cv2.INTER_NEAREST)
    rgb, rids, win, bucket = fit_picture(img, ids, view_win)
    view_bucket = tuple(view["hw"])
    K_native = affine3(view_win, native_hw, view_bucket) @ view["cam_K"][0].numpy().astype(np.float64)
    c2w = view["cam_c2w"][0].numpy().astype(np.float64)
    K, pose = R.ref_camera(K_native, c2w[:3, :3], c2w[:3, 3], R._affine(win, native_hw, bucket)[0], False)
    return (ref_item(rgb, rids, iid, kind, (K, pose), group=int(view.get("camera_group", 0))), rgb)


def read_image(path: Path, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    img = cv2.imread(str(path), flags)
    if img is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(img[..., ::-1]) if img.ndim == 3 else img


def explicit_camera(measured: tuple, photo_hw: tuple, win: R.Window, bucket: tuple, canon: tuple) -> tuple:
    """measured: (K, c2w) from refcam.parse, c2w in OpenGL axes in the clip's world frame."""
    K, c2w = measured
    pa, Ra = (np.asarray(x, np.float64) for x in canon)
    R_rel, p_rel = (Ra.T @ c2w[:3, :3], Ra.T @ (c2w[:3, 3] - pa))
    return R.ref_camera(K, R_rel, p_rel, R._affine(win, photo_hw, bucket)[0], False)


def refs_from_json(
    folder: Path,
    views: list,
    view_windows: list,
    native_hws: list,
    cameras: list,
    static: list,
    canon: tuple | None = None,
    convention: str = "opengl",
) -> tuple[list, list, list]:
    """canon: the clip's world frame (position, rotation of the first view at frame 0), None when no view has a pose.
    convention: axis convention of the refs.json ``c2w`` keys, the same as the clip's ``cam_to_world``."""
    doc = json.loads((folder / "refs.json").read_text())
    items, pictures, records = ([], [], [])
    for r in doc["refs"]:
        img = read_image(folder / r["file"])
        ids = read_image(folder / r["iid_map"], cv2.IMREAD_UNCHANGED).astype(np.uint8) if r.get("iid_map") else None
        iid = int(r.get("iid", R.IID_INVALID))
        if r.get("mask"):
            mask = read_image(folder / r["mask"], cv2.IMREAD_GRAYSCALE) > 127
            if mask.shape[:2] != img.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            base = ids if ids is not None else np.full(img.shape[:2], R.IID_INVALID, np.uint8)
            ids = np.where(mask, np.uint8(iid), base).astype(np.uint8)
        if ids is not None and ids.shape[:2] != img.shape[:2]:
            ids = cv2.resize(ids, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        camera = r.get("camera_of")
        if camera:
            if camera not in cameras:
                raise ValueError(f"{folder}: camera_of {camera!r} is not one of the clip cameras {cameras}")
            v = cameras.index(camera)
            if not static[v]:
                raise ValueError(f"{folder}: camera_of {camera!r} moves; v1 gives cameras to static ones only")
            item, rgb = same_camera_ref(img, ids, views[v], view_windows[v], native_hws[v], r["kind"], iid)
        elif (measured := refcam.parse(r, convention)) is not None:
            if canon is None:
                raise ValueError(f"{folder}: {r['file']} has K / c2w, but no camera of this clip has a pose "
                                 f"(cam_to_world); give the clip's camera poses, or remove K and c2w")
            rgb, rids, win, bucket = fit_picture(img, ids)
            item = ref_item(rgb, rids, iid, r["kind"], explicit_camera(measured, img.shape[:2], win, bucket, canon))
            camera = "measured"
        else:
            rgb, rids, _, _ = fit_picture(img, ids)
            item = ref_item(rgb, rids, iid, r["kind"])
        items.append(item)
        pictures.append(rgb)
        records.append(
            dict(
                name=r["file"],
                kind=r["kind"],
                iid=iid,
                camera=camera or None,
                licence=r.get("licence"),
                source=r.get("source"),
            )
        )
    return (items, pictures, records)


def pack_view(
    rgb,
    depth,
    normal,
    iid,
    focal: float,
    pos,
    rot,
    canon: tuple,
    times,
    camera: bool | str = True,
    static: bool = False,
) -> tuple[dict, R.Window, tuple]:
    T, Hn, Wn = rgb.shape[:3]
    bucket = tuple(R.pick_bucket(Hn, Wn, VIEW_BUCKETS))
    win = R.center_window((Hn, Wn), bucket)
    u, v = R.native_coords(win, (Hn, Wn), bucket)
    pa, Ra = (np.asarray(canon[0], np.float64), np.asarray(canon[1], np.float64))
    frames = []
    for t in range(T):
        f = {
            "src_rgb": R.resample(rgb[t], win, bucket, "area"),
            "tgt_rgb": R.resample(rgb[t], win, bucket, "area"),
            "loss_mask": R.resample(np.ones((Hn, Wn), bool), win, bucket, "nearest", 0),
        }
        if depth is not None:
            d = np.asarray(depth[t], np.float32)
            ok = np.isfinite(d) & (d > 0)
            f["depth"] = R.resample(np.where(ok, d, 0.0).astype(np.float32), win, bucket, "nearest")
            f["depth_ok"] = R.resample(ok, win, bucket, "nearest", 0)
            if normal is not None:
                f["normal"] = R.resample(np.asarray(normal[t], np.float32), win, bucket, "nearest")
                f["normal_ok"] = f["depth_ok"]
        if iid is not None:
            f["iid"] = R.resample(np.asarray(iid[t], np.uint8), win, bucket, "nearest", R.IID_INVALID)
        if camera == "pseudo":
            f["cam_K"], f["cam_c2w"] = R.view_camera(win, (Hn, Wn), bucket, focal, np.zeros(3), np.eye(3))
            f["pseudo_camera"] = True
        elif camera:
            p_t = (Ra.T @ (np.asarray(pos[t], np.float64) - pa)).astype(np.float32)
            R_t = (Ra.T @ np.asarray(rot[t], np.float64)).astype(np.float32)
            f["plucker"] = R.plucker_grid(u, v, focal, Hn, Wn, p_t, R_t, False)
            f["cam_K"], f["cam_c2w"] = R.view_camera(win, (Hn, Wn), bucket, focal, p_t, R_t)
        frames.append(f)
    times = [0.0] * T if times is None else [float(x) for x in times]
    cam = {"file": "demo", "name": "demo", "h": Hn, "w": Wn}
    plan = {
        "views": [{"t": times, "t_known": True, "src_cam": cam, "tgt_cam": cam}],
        "exact": True,
        "domain": "sim",
        "app_cams": {},
    }
    view = _PACKER._pack_view(plan, plan["views"][0], frames, bucket, set(), np.arange(256, dtype=np.uint8))
    pseudo = camera == "pseudo"
    view.update(
        camera_group=torch.tensor(1 if pseudo else 0, dtype=torch.int64),
        camera_pseudo=torch.tensor(pseudo),
        static_camera=torch.tensor(bool(static)),
    )
    return (view, win, (Hn, Wn))


SILHOUETTE_M = 0.02


def normals_from_depth(
    depth: np.ndarray, focal: float, valid: np.ndarray, silhouette_m: float = SILHOUETTE_M
) -> np.ndarray:
    h, w = depth.shape
    d = np.asarray(depth, np.float32)
    ok = np.asarray(valid, bool) & np.isfinite(d)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = ((w - 1) / 2.0, (h - 1) / 2.0)
    dz = np.where(ok, d, 0.0)
    pts = np.stack([(xx - cx) / focal * dz, (cy - yy) / focal * dz, -dz], -1)
    right = ok[:, :-2] & ok[:, 1:-1] & ok[:, 2:] & (np.abs(d[:, 2:] - d[:, :-2]) < silhouette_m)
    down = ok[:-2, :] & ok[1:-1, :] & ok[2:, :] & (np.abs(d[2:, :] - d[:-2, :]) < silhouette_m)
    cu, cv = (np.zeros((h, w, 3), np.float32), np.zeros((h, w, 3), np.float32))
    cu[:, 1:-1][right] = (pts[:, 2:] - pts[:, :-2])[right]
    cv[1:-1, :][down] = (pts[2:, :] - pts[:-2, :])[down]
    nrm = np.cross(cu, cv)
    length = np.linalg.norm(nrm, axis=-1, keepdims=True)
    good = (length[..., 0] > 1e-12) & ok
    nrm = nrm / np.maximum(length, 1e-12)
    nrm[nrm[..., 2] < 0.0] *= -1.0
    nrm[~good] = 0.0
    return nrm.astype(np.float32)


def read_frames(folder: Path, n: int | None = None) -> np.ndarray:
    files = sorted(folder.glob("[0-9][0-9][0-9][0-9].png"))[: n or None]
    return np.stack([read_image(f) for f in files])
