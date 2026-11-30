from __future__ import annotations
import collections
import dataclasses
import functools
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, TypedDict
import numpy as np
from . import aug as aug

REF_IID_ROOT = os.environ.get("ROBOT_DLSS_REF_IID", "")
_RUNS = ""
REF_IID_ROOTS = (REF_IID_ROOT,)
IID_BACKGROUND, IID_ROBOT, IID_FIRST_OBJECT, IID_INVALID = (0, 1, 10, 255)
IID_INFILL = 2
IID_IGNORE = 3
SRC_CHANNELS = ("rgb", "depth", "normal", "iid", "plucker")
CH = {n: i for i, n in enumerate(SRC_CHANNELS)}
REF_KINDS = ("overview", "crop", "isolated", "frame", "cut")
REF_KIND = {n: i for i, n in enumerate(REF_KINDS)}
FIELDS = [
    (
        "src_rgb",
        "(V,T,3,H,W)",
        "uint8",
        "0",
        "src_has[:, CH['rgb']]",
        "source colour, sRGB 0..255 (sim: the cheap render; real: the augmented real frame)",
    ),
    (
        "src_depth",
        "(V,T,1,H,W)",
        "float32",
        "0.0",
        "src_depth_valid",
        "planar depth along the viewing axis in metres (real: MoGe-2 estimate)",
    ),
    ("src_depth_valid", "(V,T,1,H,W)", "bool", "False", "-", "True where src_depth is a distance"),
    (
        "src_normal",
        "(V,T,3,H,W)",
        "float32",
        "0.0 (zero vector)",
        "src_normal_valid",
        "unit normal in the CAMERA frame: +x right, +y up, +z towards the viewer",
    ),
    ("src_normal_valid", "(V,T,1,H,W)", "bool", "False", "-", "True where src_normal is a normal"),
    (
        "src_depth_exact",
        "(V,)",
        "bool",
        "False",
        "-",
        "src_depth / src_normal are exact (sim without the estimate look, see p_estimate_look): only these views feed geometric losses (reprojection); real depth is an estimate",
    ),
    (
        "src_iid",
        "(V,T,H,W)",
        "uint8",
        "255",
        "src_iid != 255",
        "instance id: 0 background, 1 robot, 10-254 objects, 255 unknown (all 255 = no instance data; real sources carry none unless real_iid, and then the sample's ids of (camera, SAM 2 id), CameraIds)",
    ),
    (
        "src_plucker",
        "(V,T,6,H,W)",
        "float32",
        "0.0",
        "src_has[:, CH['plucker']]",
        "Plucker ray per pixel: direction (3), moment pos x dir (3); frame = view 0's camera at the first frame",
    ),
    ("src_has", "(V,5)", "bool", "False", "-", "which source channel holds data, columns SRC_CHANNELS"),
    (
        "camera_valid",
        "(V,)",
        "bool",
        "False",
        "-",
        "intrinsics and pose are measured (sim); real data carries placeholders -> False (ref_cameras: True for a static real camera's pseudo camera too, camera_pseudo)",
    ),
    (
        "cam_K",
        "(V,T,3,3)",
        "float32",
        "0.0",
        "camera_valid",
        "intrinsics per frame in output pixels (after crop, zoom, flip; the frames of a view may have different crops, crop_per_frame); acts on (x, -y, -z) of the camera frame",
    ),
    (
        "cam_c2w",
        "(V,T,4,4)",
        "float32",
        "identity",
        "camera_valid",
        "camera-to-frame pose per frame, same frame as src_plucker (a flip mirrors it, see view_camera)",
    ),
    (
        "src_dt",
        "(V,T)",
        "float32",
        "0.0",
        "src_dt_known",
        "time of each frame minus the current frame of view 0, seconds (history: any sign, any gap)",
    ),
    (
        "src_dt_known",
        "(V,)",
        "bool",
        "False",
        "-",
        "src_dt is a recorded time; False when unknown or derived from a nominal fps (OXE, Language-Table)",
    ),
    (
        "src_sync",
        "(V,)",
        "bool",
        "False",
        "-",
        "current frame at the same instant as view 0's (|src_dt[:, -1]| <= sync_exact_s): safe for cross-view pixel losses",
    ),
    ("tgt_rgb", "(V,T,3,H,W)", "uint8", "0", "frame_valid", "target colour, sRGB 0..255"),
    (
        "tgt_depth",
        "(V,T,1,H,W)",
        "float32",
        "0.0",
        "tgt_depth_valid",
        "(target_gbuffer only) the view's CLEAN depth in metres, the target of a depth output: before the modality dropout, the estimate look and the GPU in-fill invalidation (sim exact, real the MoGe-2 estimate)",
    ),
    (
        "tgt_depth_valid",
        "(V,T,1,H,W)",
        "bool",
        "False",
        "-",
        "(target_gbuffer only) True where tgt_depth is a distance",
    ),
    (
        "tgt_normal",
        "(V,T,3,H,W)",
        "float32",
        "0.0 (zero vector)",
        "tgt_normal_valid",
        "(target_gbuffer only) the clean unit normal in the CAMERA frame, the target of a normal output",
    ),
    (
        "tgt_normal_valid",
        "(V,T,1,H,W)",
        "bool",
        "False",
        "-",
        "(target_gbuffer only) True where tgt_normal is a normal",
    ),
    (
        "td_flow",
        "(V,2,H,W)",
        "float32",
        "0.0",
        "td_valid",
        "(td_flow_sidecars only) real video windows: per pixel of the CURRENT frame its displacement (x, y) in output pixels to the context frame (the window's frame -2), the stored backward RAFT flow chained over the frames between",
    ),
    (
        "td_valid",
        "(V,1,H,W)",
        "bool",
        "False",
        "-",
        "(td_flow_sidecars only) td_flow is trusted: every link's forward-backward check passed (visible in the context frame)",
    ),
    (
        "frame_valid",
        "(V,T)",
        "bool",
        "False",
        "-",
        "the frame was read (False: a real camera with one stored frame has no history)",
    ),
    (
        "loss_mask",
        "(V,T,1,H,W)",
        "bool",
        "False",
        "-",
        "pixels where a loss may be computed (sim: target valid_mask; real: inside the warp)",
    ),
    ("ref_rgb", "(R,3,h,w)", "uint8", "0", "ref_valid", "reference picture in the target look"),
    (
        "ref_iid_map",
        "(R,h,w)",
        "uint8",
        "255",
        "-",
        "sim: the exact visible instance map of the picture (ref_iid_maps; a frame or cut reference: the iid of that frame), else the crop's mask; real: all 255",
    ),
    (
        "ref_iid",
        "(R,)",
        "int64",
        "255",
        "-",
        "instance a crop (or cut) shows; 255 for an overview (and real, unless real_iid)",
    ),
    ("ref_kind", "(R,)", "int64", "-", "-", "REF_KINDS"),
    (
        "ref_same_view",
        "(R,)",
        "int64",
        "-1",
        "-",
        "the sample's view whose own camera took this whole picture (frame / overview of that camera), else -1",
    ),
    ("ref_valid", "(R,)", "bool", "False", "-", "False only for padding in layout='fixed'"),
    (
        "ref_group",
        "(R,)",
        "int64",
        "0",
        "-",
        "ref_groups (base_cfg): the reference's group in its sample -- the pictures of one group were taken at one moment (a scene group: overviews / every camera's frame; an object group: its crops; a single frame of another moment); batch key group",
    ),
    (
        "match_ids",
        "(M,)",
        "int64",
        "255",
        "-",
        "the instance ids worth matching, ranked (match_ids()); a batch holds (B, M), padded with 255",
    ),
    (
        "static_camera",
        "(V,)",
        "bool",
        "False",
        "-",
        "same_view_static: the view's camera does not move in this episode (poses; real: the static_cams sidecar; wrist / handheld / ego never)",
    ),
    (
        "gate_label",
        "(V,T,1,H,W)",
        "uint8",
        "255",
        "-",
        "gate_labels: 1 the target pixel is copyable from one of the view's tagged references (same_view = the view), 0 a tagged reference covers it but shows something else, 255 unknown (no tagged reference covers it, an invalid target pixel or frame); utils/gate_labels.py",
    ),
    (
        "ref_view_map",
        "(R,T,2,3)",
        "float32",
        "0.0",
        "ref_view_map_valid",
        "view_map: frame t of the tagged view, its normalised output coords (x + 0.5) / W * 2 - 1 -> this reference's normalised bucket coords (affine_grid / grid_sample, align_corners=False); batch key view_map",
    ),
    (
        "ref_view_map_valid",
        "(R,)",
        "bool",
        "False",
        "-",
        "view_map: the reference is tagged (same_view >= 0); batch key view_map_valid",
    ),
    (
        "ref_bg_mask",
        "(R,h,w)",
        "uint8",
        "255",
        "-",
        "ref_bg_mask: a tagged reference's static scene, the geometry of ref_rgb: 0 the robot and the instances / SAM 2 segments that moved between it and the sample's frames (mask IoU < 0.5), 1 everything else (walls, table, unsegmented, unchanged segments), 255 no ids (pairs: id 255; outside the picture); untagged all 255; batch key bg_mask",
    ),
    (
        "camera_group",
        "(V,)",
        "int64",
        "0",
        "-",
        "ref_cameras: the view's camera world -- 0 the sample's measured world (sim, calibrated real: the frame of cam_c2w), 1, 2, ... one pseudo world per real camera without calibration (1 + its app_cam number); the ray bias joins only pictures of one group",
    ),
    (
        "camera_pseudo",
        "(V,)",
        "bool",
        "False",
        "-",
        "ref_cameras: cam_K / cam_c2w are a pseudo camera -- a STATIC real camera without calibration: its placeholder intrinsics (fovy 60) at the output bucket and the identity pose (camera_valid True; src_plucker stays empty)",
    ),
    (
        "ref_cam_K",
        "(R,3,3)",
        "float32",
        "0.0",
        "ref_camera_valid",
        "ref_cameras: intrinsics in the reference's OWN bucket pixels (after its crop / resize / warp / mirrors), the views' convention (j, i, 1) ~ K (x, -y, -z); upper triangular with a positive diagonal and a skew K[0, 1] from the warp's shear (use the whole matrix); batch key cam_K",
    ),
    (
        "ref_cam_c2w",
        "(R,4,4)",
        "float32",
        "identity",
        "ref_camera_valid",
        "ref_cameras: camera-to-frame pose in the frame of its group (group 0: the views' cam_c2w frame); the warp's in-plane rotation is in it, and a reference mirrored against the sample has det -1 (its x axis flipped); batch key cam_c2w",
    ),
    (
        "ref_camera_valid",
        "(R,)",
        "bool",
        "False",
        "-",
        "ref_cameras: the reference has a camera (sim: its episode camera's pose, or ref_camera_table; real: a whole frame / crop / cut of a STATIC camera that one of the views uses); batch key camera_valid",
    ),
    (
        "xview",
        "(V,)",
        "int8",
        "0",
        "-",
        "xview_share / xview_share_real (training) or xview_eval: 1 a SIM cross-view view (its own camera's pictures removed from the references, _plan_xview), 2 a REAL one (content only), 0 none",
    ),
    (
        "xview_cover",
        "(V,T,1,H,W)",
        "uint8",
        "255",
        "-",
        "1 the pixel's 3D point (clean depth) is visible in a remaining reference with a camera of the view's world, 0 tested and not visible, 255 unknown; sim cross-view views (xview_eval: every sim view against its x1 references)",
    ),
    (
        "infill_w",
        "(V,T,1,H,W)",
        "float32",
        "-",
        "-",
        "GPU only (utils/train_aug.xview_loss_weights, aug.xview_cover): the TOTAL L1 / SSIM weight of an in-fill pixel; a frame axis, so R.select_frame / the last-frame losses slice it",
    ),
    (
        "ref_xview_owner",
        "(R,)",
        "int64",
        "0",
        "-",
        "xview_eval: bit j set = view j's camera took this picture (_xview_owners); batch key xview_owner",
    ),
    (
        "ref_depth_patch",
        "(R,h/16,w/16)",
        "float32",
        "0.0",
        "ref_depth_patch > 0",
        "xview_ref_depth: the median depth (m) of each 16 px patch of a SIM frame reference (0: none); batch key depth_patch",
    ),
    (
        "ref_camera_group",
        "(R,)",
        "int64",
        "0",
        "-",
        "ref_cameras: as camera_group (a real camera that no view uses: its own group, camera_valid False); batch key camera_group",
    ),
]


def read_image(path: str) -> np.ndarray:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def principal_point(h: int, w: int) -> tuple[float, float]:
    return ((w - 1) / 2.0, (h - 1) / 2.0)


def project(
    x_cam: Float[np.ndarray, "*b 3"], focal: float, h: int, w: int
) -> tuple[Float[np.ndarray, "*b"], Float[np.ndarray, "*b"], Float[np.ndarray, "*b"], Bool[np.ndarray, "*b"]]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def plucker_grid(
    u: Float[np.ndarray, "H W"],
    v: Float[np.ndarray, "H W"],
    focal: float,
    h: int,
    w: int,
    pos: Float[np.ndarray, "3"],
    R: Float[np.ndarray, "3 3"],
    mirror: bool,
) -> Float[np.ndarray, "6 H W"]:
    cx, cy = principal_point(h, w)
    d = np.stack([(u - cx) / focal, (cy - v) / focal, -np.ones_like(u)], -1)
    d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-09)
    d = d @ np.asarray(R, np.float32).T
    m = np.cross(np.asarray(pos, np.float32)[None, None, :], d)
    if mirror:
        d = d * np.array([-1, 1, 1], np.float32)
        m = -m * np.array([-1, 1, 1], np.float32)
    return np.concatenate([d, m], -1).transpose(2, 0, 1).astype(np.float32)


@dataclasses.dataclass
class Window:
    x0: float
    y0: float
    w: float
    h: float
    flip: bool = False


def _affine(win: Window, native_hw, out_hw, pre=(1.0, 1.0)) -> tuple[Float[np.ndarray, "2 3"], tuple[float, float]]:
    hn, wn = native_hw
    hb, wb = out_hw
    sx, sy = (win.w * wn / wb, win.h * hn / hb)
    kx, ky = pre
    ox, oy = (win.x0 * wn, win.y0 * hn)
    if win.flip:
        a, b = (-sx * kx, (ox + (wb - 0.5) * sx) * kx - 0.5)
    else:
        a, b = (sx * kx, (ox + 0.5 * sx) * kx - 0.5)
    c, d = (sy * ky, (oy + 0.5 * sy) * ky - 0.5)
    return (np.array([[a, 0.0, b], [0.0, c, d]], np.float64), (sx, sy))


def native_coords(win: Window, native_hw, out_hw) -> tuple[Float[np.ndarray, "H W"], Float[np.ndarray, "H W"]]:
    m, _ = _affine(win, native_hw, out_hw)
    hb, wb = out_hw
    jj, ii = np.meshgrid(np.arange(wb, dtype=np.float32), np.arange(hb, dtype=np.float32))
    return ((m[0, 0] * jj + m[0, 2]).astype(np.float32), (m[1, 1] * ii + m[1, 2]).astype(np.float32))


def view_camera(
    win: Window, native_hw, out_hw, focal: float, pos: Float[np.ndarray, "3"], R: Float[np.ndarray, "3 3"]
) -> tuple[Float[np.ndarray, "3 3"], Float[np.ndarray, "4 4"]]:
    m, (sx, sy) = _affine(win, native_hw, out_hw)
    cx, cy = principal_point(*native_hw)
    px = (m[0, 2] - cx) / sx if win.flip else (cx - m[0, 2]) / sx
    K = np.array([[focal / sx, 0.0, px], [0.0, focal / sy, (cy - m[1, 2]) / sy], [0.0, 0.0, 1.0]], np.float32)
    S = np.diag([-1.0, 1.0, 1.0]) if win.flip else np.eye(3)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3], c2w[:3, 3] = (S @ np.asarray(R, np.float64) @ S, S @ np.asarray(pos, np.float64))
    return (K, c2w)


def ref_camera(
    K_picture: Float[np.ndarray, "3 3"],
    R: Float[np.ndarray, "3 3"],
    pos: Float[np.ndarray, "3"],
    A: Float[np.ndarray, "2 3"],
    flip: bool,
) -> tuple[Float[np.ndarray, "3 3"], Float[np.ndarray, "4 4"]]:
    S = np.diag([-1.0, 1.0, 1.0]) if flip else np.eye(3)
    M = np.linalg.inv(np.vstack([np.asarray(A, np.float64), [0.0, 0.0, 1.0]])) @ np.asarray(K_picture, np.float64) @ S
    k11 = float(np.linalg.norm(M[1, :2]))
    q2 = M[1, :2] / k11
    k01 = float(M[0, :2] @ q2)
    rest = M[0, :2] - k01 * q2
    k00 = float(np.linalg.norm(rest))
    K = np.array([[k00, k01, M[0, 2]], [0.0, k11, M[1, 2]], [0.0, 0.0, 1.0]])
    Q = np.eye(3)
    Q[:2, :2] = np.stack([rest / k00, q2])
    C = np.diag([1.0, -1.0, -1.0])
    c2w = np.eye(4)
    c2w[:3, :3] = S @ np.asarray(R, np.float64) @ S @ C @ Q.T @ C
    c2w[:3, 3] = S @ np.asarray(pos, np.float64)
    return (K.astype(np.float32), c2w.astype(np.float32))


def resample(
    img: Shaped[np.ndarray, "Hn Wn *C"], win: Window, out_hw, mode: str, fill=0
) -> Shaped[np.ndarray, "H W *C"]:
    import cv2

    hn, wn = img.shape[:2]
    hb, wb = out_hw
    src = img
    pre = (1.0, 1.0)
    was_bool = img.dtype == bool
    if was_bool:
        src = img.astype(np.uint8)
    sx, sy = (win.w * wn / wb, win.h * hn / hb)
    if mode == "area" and min(sx, sy) > 1.5:
        f = int(min(sx, sy))
        nw, nh = (max(1, int(round(wn / f))), max(1, int(round(hn / f))))
        src = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
        pre = (nw / wn, nh / hn)
    m, _ = _affine(win, (hn, wn), out_hw, pre)
    interp = cv2.INTER_NEAREST if mode == "nearest" else cv2.INTER_LINEAR
    chans = src.shape[2] if src.ndim == 3 else 0
    if chans > 4:
        out = np.stack([resample(src[..., k], win, out_hw, mode, fill) for k in range(chans)], -1)
        return out.astype(bool) if was_bool else out
    out = cv2.warpAffine(
        src, m, (wb, hb), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=fill
    )
    if img.ndim == 3 and out.ndim == 2:
        out = out[..., None]
    return out.astype(bool) if was_bool else out


def make_buckets(
    short: int, max_patches: int, patch: int, aspects=(1.0, 1.25, 4 / 3, 1.5, 1.6, 16 / 9, 2.0, 2.4)
) -> list:
    out = []
    for a in aspects:
        h = short
        w = int(round(short * a / patch)) * patch
        while h // patch * (w // patch) > max_patches:
            h -= patch
            w = int(round(h * a / patch)) * patch
        out.append((h, w))
        if a != 1.0:
            out.append((w, h))
    return sorted(set(out))


def ref_buckets(max_patches: int, patch: int, aspects=(1.0, 1.25, 4 / 3, 1.5, 1.6, 16 / 9, 2.0, 2.4)) -> list:
    out = []
    for a in aspects:
        hp = int(math.floor(math.sqrt(max_patches / a)))
        wp = int(math.floor(hp * a))
        out.append((hp * patch, wp * patch))
        if a != 1.0:
            out.append((wp * patch, hp * patch))
    return sorted(set(out))


def pick_bucket(h: int, w: int, buckets) -> tuple:
    la = math.log(w / h)
    return min(buckets, key=lambda b: abs(math.log(b[1] / b[0]) - la))


def center_window(native_hw, bucket, flip=False) -> Window:
    hn, wn = native_hw
    ab = bucket[1] / bucket[0]
    if wn / hn > ab:
        h, w = (float(hn), hn * ab)
    else:
        w, h = (float(wn), wn / ab)
    return Window((wn - w) / 2 / wn, (hn - h) / 2 / hn, w / wn, h / hn, flip)


class Catalog:
    def __init__(self, path: str, meta_cache: int = 512, pack: str | list | None = None):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def key(self, i: int) -> str:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def row(self, key: str) -> int:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def meta(self, i: int) -> dict:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def __getstate__(self):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


R2S_CLASS = {"sim2real": "twin", "gs2gs": "gs", "sim2gs": "gs", "sim2sim": "sim", "sim2light": "sim"}
R2S_DEFAULTS = dict(share=0.0, split=dict(twin=5.0, gs=4.0, sim=6.0), iid=0.5, camera=0.0)


def r2s_settings(doc: dict | None) -> dict:
    doc = dict(doc or {})
    unknown = set(doc) - set(R2S_DEFAULTS)
    if unknown:
        raise KeyError(f"reader.r2s: unknown keys {sorted(unknown)}; known: {sorted(R2S_DEFAULTS)}")
    out = dict(R2S_DEFAULTS, **doc)
    out["split"] = {str(k): float(v) for k, v in dict(out["split"] or {}).items()}
    bad = set(out["split"]) - set(R2S_CLASS.values())
    if bad:
        raise KeyError(f"reader.r2s.split: unknown classes {sorted(bad)}; known: {sorted(set(R2S_CLASS.values()))}")
    out.update(share=float(out["share"]), iid=float(out["iid"]), camera=float(out["camera"]))
    if not (
        0.0 <= out["share"] < 1.0
        and all((0.0 <= out[k] <= 1.0 for k in ("iid", "camera")))
        and all((v >= 0 for v in out["split"].values()))
        and (out["share"] == 0 or sum(out["split"].values()) > 0)
    ):
        raise ValueError(f"reader.r2s: share in [0, 1), iid / camera in [0, 1], split weights >= 0: {out}")
    return out


@dataclasses.dataclass
class ReaderConfig:
    short_side: int = 256
    max_patches: int = 1024
    patch: int = 16
    ref_patches: tuple = (64, 100, 144, 196, 256)
    zoom: tuple = (1.0, 1.35)
    zoom_cap: dict = dataclasses.field(
        default_factory=lambda: {"real_droid": 1.0, "real_furniturebench": 1.0, "simr_gsplayground": 1.0}
    )
    zoom_detail: tuple = (0.0, 1.0, 1.0)
    native_buckets: int = 0
    shrink: tuple = (0.0, 128)
    shrink_batch_sides: int = 0
    grow: tuple = (0.0, 1.0, 3.0)
    shrink_per_batch: bool = False
    simlook_texture: float = 0.0
    simlook_bg_flat: float = 0.0
    ref_crop_dummy_id: float = 0.0
    crop_per_frame: float = 0.5
    hflip_p: float = 0.5
    layout: str = "grouped"
    fixed_hw: tuple = (256, 256)
    fixed_ref_hw: tuple = (256, 256)
    max_views: int = 3
    p_main: float = 0.8
    view_count: str = "random"
    n_frames: int = 1
    max_gap_s: float | None = None
    window_near: float = 0.5
    window_gap_s: tuple = (0.0667, 0.5)
    window_span_s: float = 8.0
    window_gap_mix: dict = dataclasses.field(default_factory=dict)
    window_anchor_gap_s: float = 0.5
    window_history: int = 0
    balance_ranks: bool = False
    balance_temporal_cost: float = 1.2
    window_light_history: bool = False
    window_moving_share: float | None = None
    video_raug: bool = False
    deflicker_jitter: float = 0.0
    td_flow_sidecars: str | None = None
    td_flow_max_gap_s: float = 0.5
    window_memory: int = 0
    window_memory_span_s: float = 20.0
    stream_rows: int = 0
    stream_step_s: float = 0.5
    stream_rows_grown: int = 0
    stream_legs: int = 1
    stream_max_steps: int = 0
    stream_step_mix: tuple = ()
    stream_step_weights: tuple = ()
    stream_step_tol: float = 1.3
    stream_keyframes: int = 0
    stream_keyframe_s: float = 2.0
    stream_bg_fixed: bool = False
    stream_drop_same_view_ref: float = 0.0
    sync_tol_s: float = 0.3
    sync_exact_s: float = 0.034
    p_multiview: float = 0.5
    nominal_fps: float = 10.0
    real_iid: bool = False
    real_iid_global_min_score: float = 0.0
    object_names: str | None = None
    real_iid_global: str | None = None
    ref_iid_maps: str | tuple | None = REF_IID_ROOTS
    ref_iid_fallback: bool = True
    max_overviews: int = 3
    max_crops: int = 8
    crops_per_instance: int = 1
    ref_count: tuple = (1, 6)
    ref_max: int = 8
    ref_need_share: float = 0.02
    ref_cut_crops: bool = True
    ref_cut_max_share: float = 0.25
    p_ref_incomplete: float = 0.1
    use_isolated: bool = False
    p_ref_frames: float = 0.5
    max_ref_frames: int = 2
    ref_frame_gap_s: float = 1.0
    ref_scale: tuple = (0.8, 1.25)
    ref_rotate_deg: float = 15.0
    ref_shear_deg: float = 5.0
    ref_stretch: float = 0.1
    ref_hflip_p: float = 0.5
    ref_erase_p: float = 0.3
    ref_erase_frac: tuple = (0.02, 0.15)
    p_simlook: float = 0.6
    src_k_real: tuple = (2, 5)
    p_src_sim: float = 0.9
    src_k_sim: tuple = (2, 4)
    p_tgt_aug: float = 0.3
    tgt_k: tuple = (1, 2)
    p_swap: float = 0.0
    r2s: dict = dataclasses.field(default_factory=lambda: r2s_settings(None))
    src_ops: dict = dataclasses.field(default_factory=lambda: dict(aug.SRC_OPS))
    tgt_ops: dict = dataclasses.field(default_factory=lambda: dict(aug.TGT_OPS))
    modality_dropout: dict = dataclasses.field(default_factory=lambda: dict(depth=0.1, normal=0.1, iid=0.15))
    iid_drop_background: float = 0.0
    iid_drop_objects: float = 0.5
    iid_drop_objects_frac: tuple = (0.2, 1.0)
    iid_drop_robot: float = 0.1
    ref_iid_drop: float = 0.4
    ref_whole_iid_drop: float = 0.0
    p_no_ids: float = 0.0
    text_keep_ids: bool = False
    recolor_ref_count: tuple = (10, 12)
    recolor_scene_max: int = 2
    scene_variants: dict = dataclasses.field(default_factory=dict)
    empty_only: dict = dataclasses.field(default_factory=dict)
    block_types: dict = dataclasses.field(default_factory=dict)
    scene_variant_frames_p: float = 0.0
    scene_variant_ignore: float = 0.0
    scene_variant_ignore_box_p: float = 0.0
    scene_variant_max_share: float = 0.05
    recolor_datasets: dict = dataclasses.field(default_factory=dict)
    p_all_gbuffer_dropout: float = 0.05
    p_estimate_look: float = 0.5
    ref_dropout: float = 0.1
    p_all_ref_dropout: float = 0.05
    ref_normals: bool = True
    app_ids: bool = True
    infill_copy: bool = True
    infill_sim_frame: float = 0.5
    infill_roles: tuple = ("external", "overhead")
    infill_moving_datasets: tuple = ("real_uco3d", "real_mvimgnet", "real_dl3dv", "real_arkitscenes", "real_ego4d")
    pair_variants: float = 0.0
    drop_same_camera_refs: float = 0.3
    drop_same_camera_kinds: tuple = ("overview", "frame", "crop", "cut")
    static_cams: str | None = None
    same_view_static: bool = False
    same_view_no_warp: bool = False
    view_map: bool = False
    same_view_share: float = 0.0
    same_camera_gap_s: dict = dataclasses.field(default_factory=dict)
    same_view_ref_patches: int = 0
    target_gbuffer: bool = False
    gate_labels: bool = False
    ref_bg_mask: bool = False
    ref_bg_mask_drop: float = 0.0
    same_view_no_erase: bool = False
    ref_cameras: bool = False
    ref_camera_table: str | None = None
    ref_groups: bool = False
    min_refs: int = 3
    ref_group_max: int = 4
    ref_group_tol_s: float = 0.1
    p_stored_scene: float = 0.5
    ref_same_camera_scale: tuple = (0.0, 0.0)
    xview_share: float = 0.0
    xview_share_real: float = 0.0
    xview_scene_now: bool = False
    xview_eval: bool = False
    xview_ref_depth: bool = False
    xview_ref_depth_drop: float = 0.0
    xview_target: float = 0.0
    xview_target_real: float = -1.0
    xview_target_cells: dict = dataclasses.field(default_factory=dict)
    xview_rate_batches: int = 0
    io_threads: int = 8
    cache_mb: int = 1024

    def __post_init__(self):
        self.r2s = r2s_settings(self.r2s)
        needs = [
            k
            for k in ("same_view_no_warp", "view_map", "gate_labels", "ref_bg_mask", "same_view_no_erase")
            if getattr(self, k)
        ]
        if needs and (not self.same_view_static):
            raise ValueError(f"reader: {needs} need same_view_static (they act on the tagged same-camera references)")
        if self.ref_bg_mask and (not self.app_ids):
            raise ValueError("reader: ref_bg_mask reads the references' full ids (app_iid_map): set app_ids true")


class RobotDLSSDataset:
    def __init__(self, catalog: Catalog, cfg: ReaderConfig | None = None):
        self.cat = catalog
        self.cfg = cfg or ReaderConfig()
        c = self.cfg
        aug.check_weights(c.src_ops, "src_ops")
        aug.check_weights(c.tgt_ops, "tgt_ops")
        if c.layout == "fixed":
            self.buckets, self.rbuckets = ([tuple(c.fixed_hw)], {0: [tuple(c.fixed_ref_hw)]})
        else:
            self.buckets = make_buckets(c.short_side, c.max_patches, c.patch)
            self.rbuckets = {p: ref_buckets(p, c.patch) for p in c.ref_patches}
        self._grown_rbuckets = {}
        self._native_buckets: dict = {}
        self._cache = None
        self._pinned: dict = {}
        self.read_errors: list = []
        self.drop_same_camera = 0.0
        self.xview_p = (0.0, 0.0)
        self.xview_t = 0.0
        self.ref_depth_drop = 0.0
        self.require_refs = False
        self.pair_p = 0.0
        self._siblings = None
        self.r2s_p: dict = {}
        self.r2s_force = False
        self.boxes: dict = {}
        self.ref_stats: dict = {}
        self.infill_stats: dict = {}
        self.store_fallback = collections.Counter()
        self.static_bits = load_static_bits(c.static_cams, catalog) if c.static_cams else None
        self.same_view_buckets = (
            ref_buckets(c.same_view_ref_patches, c.patch) if c.same_view_ref_patches and c.layout != "fixed" else None
        )
        self._ref_table = None

    @property
    def cache(self) -> ArrayCache:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def __getstate__(self):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    @staticmethod
    def _group(cam) -> str:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def _pack_view(self, plan, v, frames, bucket, drop, lut) -> dict:
        import torch

        H, W = bucket
        T = len(frames)
        cur = frames[-1]
        z = lambda *s, dt=np.float32: np.zeros(s, dt)
        rgb = np.stack([f["src_rgb"] if f.get("src_rgb") is not None else z(H, W, 3, dt=np.uint8) for f in frames])
        tgt = np.stack([f["tgt_rgb"] if f.get("tgt_rgb") is not None else z(H, W, 3, dt=np.uint8) for f in frames])
        has = np.zeros(len(SRC_CHANNELS), bool)
        has[CH["rgb"]] = cur.get("src_rgb") is not None

        def chan(name, okname, C, empty, dtype):
            if name in drop or cur.get(name) is None:
                return (np.full((T, H, W, C), empty, dtype), np.zeros((T, H, W, 1), bool), False)
            a = np.stack(
                [
                    (f[name] if f.get(name) is not None else np.full((H, W, C), empty, dtype)).reshape(H, W, C)
                    for f in frames
                ]
            ).astype(dtype)
            ok = (
                np.stack(
                    [
                        (f[okname] if f.get(okname) is not None else np.zeros((H, W), bool)).reshape(H, W, 1)
                        for f in frames
                    ]
                )
                if okname
                else None
            )
            if ok is not None:
                a = np.where(ok, a, np.asarray(empty, dtype))
            return (a, ok, True)

        depth, depth_ok, has[CH["depth"]] = chan("depth", "depth_ok", 1, 0.0, np.float32)
        normal, normal_ok, has[CH["normal"]] = chan("normal", "normal_ok", 3, 0.0, np.float32)
        iid, _, has[CH["iid"]] = chan("iid", None, 1, IID_INVALID, np.uint8)
        iid = lut[iid] if plan.get("r2s") is None else iid
        if plan.get("iid_keep") is not None:
            plan["iid_keep"].append(
                None
                if cur.get("iid") is None
                else torch.from_numpy(
                    np.ascontiguousarray(
                        lut[
                            np.stack(
                                [
                                    f["iid"].reshape(H, W)
                                    if f.get("iid") is not None
                                    else np.full((H, W), IID_INVALID, np.uint8)
                                    for f in frames
                                ]
                            ).astype(np.uint8)
                        ]
                    )
                )
            )
        has[CH["plucker"]] = cur.get("plucker") is not None
        pl = np.stack([f["plucker"] if f.get("plucker") is not None else z(6, H, W) for f in frames])
        K = np.stack([f.get("cam_K", z(3, 3)) for f in frames])
        c2w = np.stack([f.get("cam_c2w", np.eye(4, dtype=np.float32)) for f in frames])
        lm = np.stack([f["loss_mask"] if f.get("loss_mask") is not None else np.zeros((H, W), bool) for f in frames])[
            :, None
        ]
        ch_first = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(0, 3, 1, 2)))
        v0 = plan["views"][0]
        t0 = v0["t"][-1]
        dt = [t - t0 if t is not None and t0 is not None else 0.0 for t in v["t"]]
        known = bool(v["t_known"] and v0["t_known"] and (t0 is not None) and (v["t"][-1] is not None))
        app = {}
        if self.cfg.app_ids:
            ids = [
                np.asarray(f["iid"], np.uint8) if f.get("iid") is not None else np.full((H, W), IID_INVALID, np.uint8)
                for f in frames
            ]
            if self.cfg.video_raug and len(ids) > 1 and (plan["domain"] == "real") and (self.cfg.n_frames > 2):
                raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
            camera = (v.get("tgt_cam") or {}).get("file", "")
            app = dict(
                app_iid=torch.from_numpy(np.ascontiguousarray(np.stack(ids))),
                app_cam=torch.tensor(self._camera_code(plan, camera), dtype=torch.int64),
            )
        geometry = {}
        if self.cfg.target_gbuffer:
            t_depth, t_depth_ok, _ = chan("tgt_depth", "tgt_depth_ok", 1, 0.0, np.float32)
            t_normal, t_normal_ok, _ = chan("tgt_normal", "tgt_normal_ok", 3, 0.0, np.float32)
            geometry = dict(
                tgt_depth=ch_first(t_depth),
                tgt_depth_valid=ch_first(t_depth_ok),
                tgt_normal=ch_first(t_normal),
                tgt_normal_valid=ch_first(t_normal_ok),
            )
        pseudo = bool(cur.get("pseudo_camera"))
        trunk_cfg = dict(camera_pseudo=torch.tensor(pseudo)) if self.cfg.ref_cameras else {}
        return dict(
            hw=(H, W),
            src_rgb=ch_first(rgb),
            src_depth=ch_first(depth),
            src_depth_valid=ch_first(depth_ok),
            src_normal=ch_first(normal),
            src_normal_valid=ch_first(normal_ok),
            src_iid=torch.from_numpy(np.ascontiguousarray(iid[..., 0])),
            src_depth_exact=torch.tensor(bool(plan.get("exact")) and bool(has[CH["depth"]])),
            src_plucker=torch.from_numpy(pl),
            src_has=torch.from_numpy(has),
            camera_valid=torch.tensor(bool(has[CH["plucker"]]) or pseudo),
            cam_K=torch.from_numpy(K),
            cam_c2w=torch.from_numpy(c2w),
            src_dt=torch.tensor(dt, dtype=torch.float32),
            src_dt_known=torch.tensor(known),
            src_sync=torch.tensor(known and abs(dt[-1]) <= self.cfg.sync_exact_s),
            tgt_rgb=ch_first(tgt),
            frame_valid=torch.tensor([f.get("tgt_rgb") is not None for f in frames]),
            loss_mask=torch.from_numpy(np.ascontiguousarray(lm)),
            **app,
            **trunk_cfg,
            **geometry,
        )

    def _camera_code(self, plan, camera) -> int:
        if plan.get("domain") != "real":
            return 0
        cams = plan.setdefault("app_cams", {})
        return cams.setdefault(str(camera), len(cams))

    def sample(self, spec: SampleSpec) -> dict:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def clip(self, spec: SampleSpec, camera: str | list, frames: list | None = None) -> dict:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def __getitem__(self, specs):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def __len__(self):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class Batch(TypedDict):
    views: dict
    refs: dict
    n_views: Int[Tensor, "B"]
    n_refs: Int[Tensor, "B"]
    sample_view_offsets: Int[Tensor, "B+1"]
    sample_ref_offsets: Int[Tensor, "B+1"]
    match_ids: Int[Tensor, "B M"]
    meta: list
    failed: list
    read_errors: list


def collate(samples: list, layout: str = "grouped") -> Batch:
    import torch

    views_per_sample = torch.tensor([len(s["views"]) for s in samples], dtype=torch.int32)
    refs_per_sample = torch.tensor([len(s["refs"]) for s in samples], dtype=torch.int32)
    offsets = lambda n: torch.nn.functional.pad(torch.cumsum(n, 0), (1, 0)).to(torch.int32)
    out = dict(
        meta=[s["meta"] for s in samples],
        n_views=views_per_sample,
        n_refs=refs_per_sample,
        sample_view_offsets=offsets(views_per_sample),
        sample_ref_offsets=offsets(refs_per_sample),
    )
    ids = [s.get("match_ids", torch.zeros(0, dtype=torch.int64)) for s in samples]
    m = max([len(x) for x in ids] + [1])
    out["match_ids"] = (
        torch.stack([torch.nn.functional.pad(x, (0, m - len(x)), value=IID_INVALID) for x in ids])
        if ids
        else torch.full((0, m), IID_INVALID, dtype=torch.int64)
    )
    if layout == "fixed":
        out.update(
            views=_pad([s["views"] for s in samples], "view_valid"),
            refs=_pad([s["refs"] for s in samples], "ref_valid"),
        )
    else:
        out.update(
            views=_group([s["views"] for s in samples], out["sample_view_offsets"], "view_id"),
            refs=_group([s["refs"] for s in samples], out["sample_ref_offsets"], "ref_id"),
        )
    return out


def _group(items: list, sample_id_offsets, id_key: str) -> dict:
    import torch

    rows = collections.defaultdict(list)
    for b, its in enumerate(items):
        for j, it in enumerate(its):
            rows[it["hw"]].append((b, j, it))
    out = {}
    for (h, w), rs in sorted(rows.items()):
        g = {k: torch.stack([it[k] for _, _, it in rs]) for k, x in rs[0][2].items() if isinstance(x, torch.Tensor)}
        g["sample"] = torch.tensor([b for b, _, _ in rs], dtype=torch.int64)
        g["slot"] = torch.tensor([j for _, j, _ in rs], dtype=torch.int64)
        g[id_key] = sample_id_offsets[g["sample"]].long() + g["slot"]
        out[f"{h}x{w}"] = g
    return out


def _pad(items: list, valid_key: str) -> dict:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


@dataclasses.dataclass
class TokenLayout:
    sequence_rows: dict
    grouped_rows: Int[Tensor, "S"]
    view_frame_offsets: Int[Tensor, "Vb*T+1"]
    sample_frame_offsets: Int[Tensor, "B*T+1"]
    sample_offsets: Int[Tensor, "B+1"]
    token_view: Int[Tensor, "S"]
    token_frame: Int[Tensor, "S"]
    timeless: bool = False


@dataclasses.dataclass
class ViewLayout:
    group_keys: list
    view_ids: dict
    sample_view_offsets: Int[Tensor, "B+1"]
    sample: Int[Tensor, "Vb"]
    slot: Int[Tensor, "Vb"]

    @classmethod
    def of(cls, batch: Batch, kind: str = "views") -> "ViewLayout":
        import torch

        groups = batch[kind]
        offsets = batch["sample_view_offsets" if kind == "views" else "sample_ref_offsets"].long().cpu()
        ids = {k: offsets[g["sample"].cpu()] + g["slot"].cpu() for k, g in groups.items()}
        sample, slot = (
            torch.zeros(int(offsets[-1]), dtype=torch.int64),
            torch.zeros(int(offsets[-1]), dtype=torch.int64),
        )
        for k, g in groups.items():
            sample[ids[k]], slot[ids[k]] = (g["sample"].cpu(), g["slot"].cpu())
        return cls(list(groups), ids, offsets, sample, slot)

    @property
    def n_ids(self) -> int:
        return int(self.sample_view_offsets[-1])

    def _pick(self, groups: dict, key):
        return {k: groups[k] if key is None else groups[k][key] for k in self.group_keys}

    def gather(self, groups: dict, key: str | None = None):
        import torch

        g = self._pick(groups, key)
        if isinstance(g[self.group_keys[0]], dict):
            return {name: self.gather({k: g[k][name] for k in self.group_keys}) for name in g[self.group_keys[0]]}
        x = torch.cat([g[k] for k in self.group_keys])
        return x[torch.argsort(torch.cat([self.view_ids[k] for k in self.group_keys])).to(x.device)]

    def to_sequence(self, tokens: dict[str, Float[Tensor, "N T L D"]]) -> tuple[Float[Tensor, "S D"], TokenLayout]:
        import torch

        timeless = tokens[self.group_keys[0]].dim() == 3
        with_frames = {k: x.unsqueeze(1) if timeless else x for k, x in tokens.items()}
        token_layout = self.tokens({k: tuple(with_frames[k].shape[1:3]) for k in self.group_keys}, timeless)
        grouped = torch.cat([with_frames[k].reshape(-1, with_frames[k].shape[-1]) for k in self.group_keys])
        return (grouped[token_layout.grouped_rows.to(grouped.device)], token_layout)

    def from_sequence(
        self, sequence: Float[Tensor, "S D"], token_layout: TokenLayout
    ) -> dict[str, Float[Tensor, "N T L D"]]:
        out = {k: sequence[token_layout.sequence_rows[k].to(sequence.device)] for k in self.group_keys}
        return {k: x.squeeze(1) for k, x in out.items()} if token_layout.timeless else out

    def tokens(self, sizes: dict, timeless: bool = False) -> TokenLayout:
        import torch

        n_frames = sizes[self.group_keys[0]][0]
        tokens_per_view = torch.zeros(self.n_ids, dtype=torch.int64)
        for k in self.group_keys:
            tokens_per_view[self.view_ids[k]] = sizes[k][1]
        start = torch.zeros(self.n_ids, n_frames, dtype=torch.int64)
        view_frame_offsets, sample_frame_offsets, sample_offsets, row = ([0], [0], [0], 0)
        for b in range(len(self.sample_view_offsets) - 1):
            for t in range(n_frames):
                for i in range(int(self.sample_view_offsets[b]), int(self.sample_view_offsets[b + 1])):
                    start[i, t] = row
                    row += int(tokens_per_view[i])
                    view_frame_offsets.append(row)
                sample_frame_offsets.append(row)
            sample_offsets.append(row)
        sequence_rows = {k: start[self.view_ids[k]][..., None] + torch.arange(sizes[k][1]) for k in self.group_keys}
        token_view, token_frame = (torch.zeros(row, dtype=torch.int64), torch.zeros(row, dtype=torch.int64))
        for k in self.group_keys:
            token_view[sequence_rows[k]] = self.view_ids[k][:, None, None].expand_as(sequence_rows[k])
            token_frame[sequence_rows[k]] = torch.arange(n_frames)[None, :, None].expand_as(sequence_rows[k])
        grouped_rows = torch.argsort(torch.cat([sequence_rows[k].reshape(-1) for k in self.group_keys]))
        as_int32 = lambda values: torch.tensor(values, dtype=torch.int32)
        return TokenLayout(
            sequence_rows,
            grouped_rows,
            as_int32(view_frame_offsets),
            as_int32(sample_frame_offsets),
            as_int32(sample_offsets),
            token_view,
            token_frame,
            timeless,
        )


PER_FRAME = {f[0] for f in FIELDS if ",T" in f[1]}


def select_frame(batch: Batch, t: int) -> Batch:
    views = {k: {n: x[:, t : t + 1] if n in PER_FRAME else x for n, x in g.items()} for k, g in batch["views"].items()}
    refs = batch["refs"]
    if any(("view_map" in g for g in refs.values())):
        refs = {k: {n: x[:, t : t + 1] if n == "view_map" else x for n, x in g.items()} for k, g in refs.items()}
    return {**batch, "views": views, "refs": refs}


def to_float(batch: dict, device=None) -> dict:
    import torch

    def conv(k, v):
        if isinstance(v, torch.Tensor):
            v = v.to(device, non_blocking=True) if device is not None else v
            if v.dtype == torch.uint8 and k in ("src_rgb", "tgt_rgb", "rgb"):
                v = v.float().div_(255.0)
            return v
        if isinstance(v, dict):
            return {kk: conv(kk, vv) for kk, vv in v.items()}
        return v

    return {k: conv(k, v) for k, v in batch.items()}


def match_ids(views: list, refs: list) -> Int[Tensor, "M"]:
    import torch

    seen = torch.zeros(256, dtype=torch.bool)
    for v in views:
        seen[torch.unique(v["src_iid"]).long()] = True
    cnt = torch.zeros(256, dtype=torch.long)
    for r in refs:
        cnt += torch.bincount(r["iid_map"].flatten().long(), minlength=256)
        if int(r["iid"]) != IID_INVALID:
            cnt[int(r["iid"])] += 1 << 40
    seen[IID_BACKGROUND] = False
    seen[IID_ROBOT + 1 : IID_FIRST_OBJECT] = False
    seen[IID_INVALID] = False
    cnt[~seen] = 0
    order = torch.argsort(cnt, descending=True, stable=True)
    return order[cnt[order] > 0]


POSE_STILL_M, POSE_STILL_R = (0.001, 0.001)
XVIEW_DEPTH_REL, XVIEW_DEPTH_ABS = (0.03, 0.03)


def load_static_bits(path: str, cat: Catalog) -> UInt32[np.ndarray, "N"]:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def demo(
    catalog: str,
    batches: int = 20,
    workers: int = 4,
    batch_size: int = 8,
    contact: str | None = None,
    n_contact: int = 12,
    seed: int = 0,
    cfg: ReaderConfig | None = None,
    mixture: dict | None = None,
):
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
