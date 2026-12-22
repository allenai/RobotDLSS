"""One camera frame's network inputs, made on the GPU with static shapes and no host synchronization.

The full model builds a clip's inputs on the CPU (inputs.build_batch -> packing.pack_view: normals from depth, camera
rays, in-fill marks).  Here the same rules run as torch operations on the frame's tensors, so that they sit inside the
per-frame CUDA graph:

    prep = FramePrep(out_hw=(H, W), inner_hw=(h, w), focal=f, canon_c2w=c2w_frame0, device=dev)
    group = prep(rgb, depth, ids, c2w)   # rgb (3, H, W) uint8 | float [0, 1], depth (H, W) metres, ids (H, W) uint8,
                                         # c2w (4, 4) camera-to-world (OpenGL axes) -> one view group at (h, w)

The frame arrives at the output size (H, W); the network reads it at its internal size (h, w).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .. import batching as R
from .. import packing as IO


def r16(x: float) -> int:
    """16 * max(1, round-half-up(x / 16))."""
    return 16 * max(1, int(math.floor(x / 16.0 + 0.5)))


def inner_hw(h: int, w: int, scale: float) -> tuple:
    """The internal size for an output size (h, w)."""
    if scale == 1.0:
        return int(h), int(w)
    return r16(scale * h), r16(scale * w)


# ------------------------------------------------------------------------------------------------ resizing rules
def _resize(x: torch.Tensor, size: tuple, mode: str, antialias: bool = False) -> torch.Tensor:
    lead = x.shape[:-3] if x.dim() >= 3 else ()
    flat = x.reshape(-1, *x.shape[-3:]) if x.dim() >= 4 else x.reshape(1, *x.shape[-3:])
    kw = {} if mode.startswith("nearest") or mode == "area" else dict(align_corners=False)
    if antialias and mode in ("bilinear", "bicubic"):
        kw["antialias"] = True
    y = F.interpolate(flat, size=size, mode=mode, **kw)
    return y.reshape(*lead, *y.shape[-3:]) if x.dim() >= 4 else y.reshape(*y.shape[-3:])


def _nearest(x: torch.Tensor, size: tuple) -> torch.Tensor:
    dt = x.dtype
    y = x.to(torch.float32) if dt in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64) else x
    if y.dim() == 3:
        y = F.interpolate(y[:, None], size=size, mode="nearest-exact")[:, 0]
    else:
        lead = y.shape[:-2]
        y = F.interpolate(y.reshape(-1, 1, *y.shape[-2:]), size=size, mode="nearest-exact").reshape(*lead, *size)
    return y.to(dt) if dt != y.dtype else y


def resize_group(g: dict, size: tuple) -> dict:
    """One view group's fields at ``size`` (h, w): pictures bicubic + antialias, depth / ids / masks nearest, normals
    area + renormalized, camera rays bilinear + renormalized, intrinsics scaled."""
    H, W = g["src_rgb"].shape[-2:]
    h, w = int(size[0]), int(size[1])
    if (h, w) == (H, W):
        return dict(g)
    sx, sy = w / W, h / H
    out = {}
    for name, x in g.items():
        if not torch.is_tensor(x):
            out[name] = x
            continue
        if name == "cam_K":
            k = x.clone()
            k[..., 0, :] = k[..., 0, :] * sx
            k[..., 1, :] = k[..., 1, :] * sy
            out[name] = k
            continue
        if x.dim() < 3 or tuple(x.shape[-2:]) != (H, W):
            out[name] = x
            continue
        if x.dtype == torch.bool or not x.is_floating_point():
            if name in ("src_rgb", "tgt_rgb") and x.dtype == torch.uint8:
                out[name] = _resize(x.float(), (h, w), "bicubic", antialias=True).round().clamp(0, 255).to(torch.uint8)
            else:
                out[name] = _nearest(x, (h, w))
            continue
        if name in ("src_rgb", "tgt_rgb"):
            out[name] = _resize(x, (h, w), "bicubic", antialias=True).clamp(0, 1)
        elif "depth" in name:
            out[name] = _nearest(x, (h, w))
        elif "normal" in name:
            y = _resize(x, (h, w), "bilinear", antialias=True)
            n = y.norm(dim=-3, keepdim=True)
            out[name] = torch.where(n > 1e-6, y / n.clamp_min(1e-6), torch.zeros_like(y))
        elif name == "src_plucker":
            y = _resize(x, (h, w), "bilinear")
            n = y[..., :3, :, :].norm(dim=-3, keepdim=True)
            out[name] = torch.where(n > 1e-6, y / n.clamp_min(1e-6), y)
        else:
            out[name] = _resize(x, (h, w), "bilinear")
    return out


def batch_at(batch: dict, scale: float) -> dict:
    """Every view group of a collated batch at its internal size (references unchanged)."""
    if scale == 1.0:
        return batch
    views = {k: resize_group(g, inner_hw(*g["src_rgb"].shape[-2:], scale)) for k, g in batch["views"].items()}
    return {**batch, "views": views}


# ------------------------------------------------------------------------------------------------ geometry
def normals_from_depth(d: torch.Tensor, focal: float, ok: torch.Tensor, silhouette_m: float) -> torch.Tensor:
    """packing.normals_from_depth on the GPU: (H, W) depth, (H, W) valid -> (H, W, 3) camera-frame unit normals (0
    where there is no valid neighbourhood).  Central differences, cut at depth jumps >= ``silhouette_m``."""
    h, w = d.shape
    dev = d.device
    yy = torch.arange(h, device=dev, dtype=torch.float32)[:, None].expand(h, w)
    xx = torch.arange(w, device=dev, dtype=torch.float32)[None, :].expand(h, w)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    d = d.float()
    dz = torch.where(ok, d, torch.zeros_like(d))
    pts = torch.stack([(xx - cx) / focal * dz, (cy - yy) / focal * dz, -dz], -1)
    right = ok[:, :-2] & ok[:, 1:-1] & ok[:, 2:] & ((d[:, 2:] - d[:, :-2]).abs() < silhouette_m)
    down = ok[:-2, :] & ok[1:-1, :] & ok[2:, :] & ((d[2:, :] - d[:-2, :]).abs() < silhouette_m)
    cu = F.pad(torch.where(right[..., None], pts[:, 2:] - pts[:, :-2], 0.0).permute(2, 0, 1), (1, 1)).permute(1, 2, 0)
    cv = F.pad(torch.where(down[..., None], pts[2:, :] - pts[:-2, :], 0.0).permute(2, 0, 1), (0, 0, 1, 1)).permute(1, 2, 0)
    nrm = torch.linalg.cross(cu, cv, dim=-1)
    length = nrm.norm(dim=-1, keepdim=True)
    good = (length[..., 0] > 1e-12) & ok
    nrm = nrm / length.clamp_min(1e-12)
    nrm = torch.where((nrm[..., 2:3] < 0.0), -nrm, nrm)
    return torch.where(good[..., None], nrm, torch.zeros_like(nrm))


class FramePrep:
    """Per-clip constants (pixel rays, intrinsics, the clip's world frame) + the per-frame GPU path (``__call__``)."""

    def __init__(self, out_hw: tuple, inner_hw: tuple, focal: float, canon_c2w, device, ids: bool = True,
                 infill: bool = True):
        H, W = int(out_hw[0]), int(out_hw[1])
        self.out_hw, self.inner_hw = (H, W), (int(inner_hw[0]), int(inner_hw[1]))
        self.focal, self.device, self.use_ids, self.infill = float(focal), device, bool(ids), bool(infill)
        win = R.center_window((H, W), (H, W))
        u, v = R.native_coords(win, (H, W), (H, W))
        d0 = R.plucker_grid(u, v, self.focal, H, W, np.zeros(3, np.float32), np.eye(3, dtype=np.float32), False)[:3]
        self.ray_cam = torch.from_numpy(np.ascontiguousarray(d0.reshape(3, -1).T)).to(device)
        K, _ = R.view_camera(win, (H, W), (H, W), self.focal, np.zeros(3), np.eye(3))
        self.K_out = torch.from_numpy(K).float().to(device)
        canon = np.asarray(canon_c2w, np.float64).reshape(4, 4)
        self.canon_R = torch.from_numpy(canon[:3, :3].copy()).to(device)
        self.canon_p = torch.from_numpy(canon[:3, 3].copy()).to(device)
        self.sil = IO.SILHOUETTE_M * max(1.0, 192.0 / H)
        self.has = torch.zeros(1, len(R.SRC_CHANNELS), dtype=torch.bool, device=device)
        for name in ("rgb", "depth", "normal", "plucker"):
            self.has[0, R.CH[name]] = True
        self.has[0, R.CH["iid"]] = bool(ids)

    def canonical(self, c2w: torch.Tensor) -> tuple:
        c = c2w.to(self.device, torch.float64).reshape(4, 4)
        Rt = self.canon_R.transpose(0, 1) @ c[:3, :3]
        pt = self.canon_R.transpose(0, 1) @ (c[:3, 3] - self.canon_p)
        return Rt.float(), pt.float()

    def __call__(self, rgb: torch.Tensor, depth: torch.Tensor, ids: torch.Tensor | None, c2w: torch.Tensor) -> dict:
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            return self._call(rgb, depth, ids, c2w)

    def _call(self, rgb, depth, ids, c2w) -> dict:
        H, W = self.out_hw
        dev = self.device
        if rgb.dtype == torch.uint8:
            rgb = rgb.float() / 255.0
        rgb = rgb.float().reshape(1, 1, 3, H, W)
        d = depth.float().reshape(H, W)
        ok = torch.isfinite(d) & (d > 0)
        dz = torch.where(ok, d, torch.zeros_like(d))
        normal = normals_from_depth(d, self.focal, ok, self.sil)
        if ids is not None and self.use_ids:
            iid = ids.reshape(H, W).to(torch.uint8)
        else:
            iid = torch.full((H, W), R.IID_INVALID, dtype=torch.uint8, device=dev)
        if self.infill:
            hole = (~ok) & (iid == R.IID_INVALID)
            iid = torch.where(hole, torch.full_like(iid, R.IID_INFILL), iid)
        Rt, pt = self.canonical(c2w)
        dw = self.ray_cam @ Rt.transpose(0, 1)
        mom = torch.linalg.cross(pt[None].expand_as(dw), dw, dim=-1)
        plucker = torch.cat([dw, mom], -1).transpose(0, 1).reshape(1, 1, 6, H, W)
        c2w_c = torch.eye(4, device=dev, dtype=torch.float32)
        c2w_c = torch.cat([torch.cat([Rt, pt[:, None]], 1), c2w_c[3:]], 0)
        g = dict(src_rgb=rgb, src_depth=dz.reshape(1, 1, 1, H, W), src_depth_valid=ok.reshape(1, 1, 1, H, W),
                 src_normal=normal.permute(2, 0, 1).reshape(1, 1, 3, H, W), src_normal_valid=ok.reshape(1, 1, 1, H, W),
                 src_iid=iid.reshape(1, 1, H, W), src_plucker=plucker,
                 cam_K=self.K_out.reshape(1, 1, 3, 3), cam_c2w=c2w_c.reshape(1, 1, 4, 4))
        if (H, W) != self.inner_hw:
            g = resize_group(g, self.inner_hw)
        g["src_has"] = self.has
        return g
