"""Replaying an episode in MuJoCo to get the G-buffer RobotDLSS needs: per camera and frame the planar depth in metres,
the instance ids and the camera.

No physics is stepped: frame i is ``mj_setState(states[i]) + mj_forward``, so the replay is exact.  The recorded videos
give the RGB; the replay gives depth and ids that are pixel-aligned with it.

    ep = Episode(".../house_20")
    rep = Replayer(ep, preset)
    gb = replay(ep, rep=rep)       # {camera: dict(depth (T,H,W) f32 m, ids (T,H,W) u8, K (T,3,3), c2w_cv (T,4,4))}

Requirements:
  * the MuJoCo version that wrote ``model.mjb`` (result.json ``mujoco_version``): binary models do not load across
    versions;
  * headless rendering: ``MUJOCO_GL=egl`` on a GPU machine (``MUJOCO_EGL_DEVICE_ID`` picks the GPU); on a machine
    without a GPU, Mesa's software EGL or OSMesa also works (slowly).
"""
from __future__ import annotations

import gzip
import os
import tempfile

import numpy as np

from .config import Preset


def check_mujoco_version(ep) -> str:
    """Raise when the installed MuJoCo differs from the version that wrote the episode's model."""
    import mujoco
    want = (ep.result or {}).get("mujoco_version")
    have = mujoco.__version__
    if want and want != have:
        raise RuntimeError(f"{ep.dir}: the model was written by MuJoCo {want}, this is MuJoCo {have}: "
                           f"pip install mujoco=={want}")
    return have


def load_model(ep, preset: Preset):
    import mujoco
    path = ep.model_path
    if path.suffix == ".gz":
        with tempfile.NamedTemporaryFile(suffix=".mjb", delete=False) as f:
            f.write(gzip.open(path).read())
            tmp = f.name
        try:
            model = mujoco.MjModel.from_binary_path(tmp)
        finally:
            os.unlink(tmp)
    else:
        model = mujoco.MjModel.from_binary_path(str(path))
    model.vis.map.znear = preset.near_m / model.stat.extent
    model.vis.map.zfar = preset.far_m / model.stat.extent
    return model


def instance_table(model, ep, preset: Preset, categories: dict | None = None) -> tuple:
    """(geom -> RobotDLSS id lookup (ngeom,) uint8, [dict(id, root, uid, category, role)] of the objects)."""
    import mujoco
    names = ep.object_names(categories)
    lut = np.zeros(model.ngeom, np.uint8)
    table = {}
    for g in range(model.ngeom):
        root = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.body_rootid[model.geom_bodyid[g]])) or ""
        rid, role = preset.id_of(root)
        lut[g] = rid
        if rid >= 10 and rid not in table:
            uid = root.split("/")[-1]
            table[rid] = dict(id=rid, root=root, uid=uid, category=names.get(uid), role=role)
    return lut, [table[k] for k in sorted(table)]


class Replayer:
    """The episode's model and data with one offscreen renderer: ``set_frame(i)``, then ``render(pos, fwd, up, fovy)``
    for any free camera, or ``camera_args(camera, i)`` for a recorded one."""

    def __init__(self, ep, preset: Preset, width: int | None = None, height: int | None = None,
                 pose_convention: str = "auto", categories: dict | None = None):
        import mujoco
        check_mujoco_version(ep)
        # every camera renders at the size of its recorded video; free cameras (close-ups) at the first camera's size
        self.size_of = {c: (int(width), int(height)) if width and height else tuple(ep.video_size(c))
                        for c in ep.cameras}
        self.width, self.height = self.size_of[ep.cameras[0]]
        self.mj, self.ep, self.preset = mujoco, ep, preset
        self.model = load_model(ep, preset)
        self.model.vis.global_.offwidth = max([int(self.model.vis.global_.offwidth)] + [w for w, _ in self.size_of.values()])
        self.model.vis.global_.offheight = max([int(self.model.vis.global_.offheight)] + [h for _, h in self.size_of.values()])
        # no multisampling: with MSAA (GPU EGL honours the default of 4 samples) the segmentation colours are blended
        # at object edges and decode to wrong or out-of-range geom ids
        self.model.vis.quality.offsamples = 0
        self.data = mujoco.MjData(self.model)
        self.lut, self.instances = instance_table(self.model, ep, preset, categories)
        z = np.load(ep.states_path)
        self.states, self.spec = z["states"], int(z["state_spec"])
        if self.states.shape[0] != ep.T:
            raise ValueError(f"{ep.dir}: {self.states.shape[0]} states, the h5 has {ep.T} frames")
        self.c2w = {c: ep.c2w_cv(c, pose_convention) for c in ep.cameras}
        for c in ep.cameras:
            K = ep.cams[c]["K"][0]
            w, h = self.size_of[c]
            if abs(K[0, 0] - K[1, 1]) > 1e-6 * K[0, 0] or abs(K[0, 2] - w / 2) > 0.51 or abs(K[1, 2] - h / 2) > 0.51:
                raise ValueError(f"{ep.dir}: camera {c}: K {K.tolist()} is not a centred pinhole with square pixels "
                                 f"for {w} x {h}")
        self._renderers = {}
        self.r = self._renderer((self.width, self.height))
        self.free = mujoco.MjvCamera()

    def _renderer(self, size):
        if size not in self._renderers:
            self._renderers[size] = self.mj.Renderer(self.model, height=size[1], width=size[0])
        return self._renderers[size]

    def close(self):
        for r in self._renderers.values():
            r.close()

    def set_frame(self, i: int) -> None:
        self.mj.mj_setState(self.model, self.data, self.states[int(i)], self.spec)
        self.mj.mj_forward(self.model, self.data)

    def render(self, pos, fwd, up, fovy_deg: float, rgb: bool = False, depth: bool = True, size=None) -> dict:
        """dict(ids (H,W) u8, geom (H,W) int32 geom id or -1, [depth (H,W) f32 planar metres, inf = no hit],
        [rgb (H,W,3) u8]) of a free camera at ``pos`` looking along ``fwd`` with ``up``; ``size`` = (W, H), default
        the first camera's."""
        mj, r = self.mj, (self.r if size is None else self._renderer(tuple(size)))
        self.model.vis.global_.fovy = float(fovy_deg)
        r.update_scene(self.data, camera=self.free)
        for cam in r.scene.camera:
            cam.pos, cam.forward, cam.up = pos, fwd, up
        out = {}
        if depth:
            r.enable_depth_rendering()
            d = r.render().astype(np.float32)
            r.disable_depth_rendering()
            d[~((d > 0) & (d < self.preset.far_m * 0.999))] = np.inf
            out["depth"] = d
        r.enable_segmentation_rendering()
        seg = r.render()
        r.disable_segmentation_rendering()
        gid, gtype = seg[..., 0], seg[..., 1]
        hit = (gtype == int(mj.mjtObj.mjOBJ_GEOM)) & (gid >= 0)
        ids = np.zeros(gid.shape, np.uint8)
        ids[hit] = self.lut[gid[hit]]
        out["ids"] = ids
        out["geom"] = np.where(hit, gid, -1).astype(np.int32)
        if rgb:
            out["rgb"] = r.render()
        return out

    def camera_args(self, camera: str, i: int) -> tuple:
        """(pos, forward, up, fovy in degrees) of a recorded camera at frame ``i``."""
        K, pose = self.ep.cams[camera]["K"][i], self.c2w[camera][i]
        fovy = float(np.degrees(2 * np.arctan((self.size_of[camera][1] / 2) / K[1, 1])))
        return pose[:3, 3], pose[:3, 2], -pose[:3, 1], fovy


def replay(ep, rep: Replayer, cameras=None, frames=None, rgb: bool = False) -> dict:
    """{camera: dict(depth (n,H,W) float32 planar metres, ids (n,H,W) uint8, [rgb (n,H,W,3) uint8], K (n,3,3),
    c2w_cv (n,4,4))} for the frame indices ``frames`` (default: all)."""
    cameras = list(cameras or ep.cameras)
    idx = list(range(ep.T)) if frames is None else [int(i) for i in frames]
    hw = {c: rep.size_of[c][::-1] for c in cameras}
    out = {c: dict(depth=np.zeros((len(idx),) + hw[c], np.float32), ids=np.zeros((len(idx),) + hw[c], np.uint8),
                   K=np.asarray(ep.cams[c]["K"])[idx], c2w_cv=rep.c2w[c][idx]) for c in cameras}
    if rgb:
        for c in cameras:
            out[c]["rgb"] = np.zeros((len(idx),) + hw[c] + (3,), np.uint8)
    for n, i in enumerate(idx):
        rep.set_frame(i)
        for c in cameras:
            res = rep.render(*rep.camera_args(c, i), rgb=rgb, size=rep.size_of[c])
            out[c]["depth"][n], out[c]["ids"][n] = res["depth"], res["ids"]
            if rgb:
                out[c]["rgb"][n] = res["rgb"]
    return out


def edge_recall(a: np.ndarray, b: np.ndarray, tol: int = 4) -> float:
    """Share of the Canny edges of picture ``a`` that have an edge of picture ``b`` within ``tol`` pixels (1 = every
    edge kept).  New texture in ``b`` does not lower it; a moved layout does."""
    import cv2

    def e(x):
        g = cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (0, 0), 1.5)
        return cv2.Canny(g, 40, 120) > 0

    ea, eb = e(a), e(b)
    if ea.sum() < 50:
        return float("nan")
    eb = cv2.dilate(eb.astype(np.uint8), np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)) > 0
    return float((ea & eb).sum() / ea.sum())


def check_alignment(ep, rep: Replayer, frames=(0,), cameras=None) -> dict:
    """Replay RGB vs the recorded video at a few frames: PSNR and edge recall per camera (a correct replay gives about
    35 dB and an edge recall near 1; a wrong camera convention or wrong states give much less)."""
    cameras = list(cameras or ep.cameras)
    rec = {c: ep.frames(c) for c in cameras}
    gb = replay(ep, rep, cameras, frames, rgb=True)
    out = {}
    for c in cameras:
        ps, er = [], []
        for n, i in enumerate(frames):
            a, b = rec[c][i].astype(np.float64), gb[c]["rgb"][n].astype(np.float64)
            mse = float(((a - b) ** 2).mean())
            ps.append(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))
            er.append(edge_recall(rec[c][i], gb[c]["rgb"][n]))
        out[c] = dict(psnr=round(float(np.mean(ps)), 2), edge_recall=round(float(np.nanmean(er)), 3))
    return out, gb, rec
