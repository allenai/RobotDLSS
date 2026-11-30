"""Reading a dataset in the MolmoSpaces standard layout.

A *split* folder::

    <split>/split-manifest.json          metadata (copied into the new split, with a "rerender" block added)
    <split>/stats.json                   action / state statistics (copied unchanged)
    <split>/train/<key> -> <episode dir> one link per episode
    <split>/train/valid_trajectory_index.json   {key: {"<key>/trajectories_<batch>.h5": {"traj_0": n_valid}}}
    <split>/val/...                      the same for the validation episodes

An *episode* folder::

    trajectories_<batch>.h5              traj_0/obs/sensor_param/<camera>/{intrinsic_cv, extrinsic_cv, cam2world_gl},
                                         traj_0/obs/sensor_data/<camera> (the mp4 file name), traj_0/obs_scene (JSON)
    trajectories_<batch>.yield.json      which simulation seed was saved as traj_0, traj_1, ...
    episode_<...>_<camera>_<batch>.mp4   the recorded videos (one per camera, one frame per h5 step)
    extras/seed_<seed>/states.npz        "states" (T, n) MuJoCo integration states, "state_spec"
    extras/seed_<seed>/model.mjb(.gz)    the compiled MuJoCo model of that episode
    extras/seed_<seed>/result.json       prompt, variation (distractor categories), mujoco_version, ...
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

SUBSETS = ("train", "val")


def _dec(a) -> str:
    return bytes(np.asarray(a).tobytes()).rstrip(b"\x00").decode()


def map_path(p: str, path_map=()) -> str:
    """Rewrite the prefix of a link target that is mounted elsewhere on this machine (``path_map``: [(old, new)])."""
    p = str(p)
    for old, new in path_map:
        if p.startswith(old) and not os.path.exists(p):
            return new + p[len(old):]
    return p


def parse_path_map(spec: str | None) -> list:
    """"/old/prefix=/new/prefix,/a=/b" -> [("/old/prefix", "/new/prefix"), ("/a", "/b")]."""
    out = []
    for item in (spec or "").split(","):
        if item.strip():
            old, new = item.split("=", 1)
            out.append((old.strip(), new.strip()))
    return out


class EpisodeRef:
    """One entry of a split: subset, key, directory, h5 file name, trajectory name, valid frame count."""

    def __init__(self, subset: str, key: str, directory: str, h5: str, traj: str, n_valid: int | None):
        self.subset, self.key, self.dir, self.h5, self.traj, self.n_valid = subset, key, directory, h5, traj, n_valid

    def __repr__(self) -> str:
        return f"EpisodeRef({self.subset}, {self.key}, {self.dir})"


class Split:
    """A split folder: its episodes in index order (train first, then val)."""

    def __init__(self, path: str, path_map=()):
        self.path = Path(path)
        self.path_map = list(path_map)
        if not (self.path / "train").is_dir() and not (self.path / "val").is_dir():
            raise FileNotFoundError(f"{self.path}: not a split folder (no train/ or val/)")
        self._eps = None

    def episodes(self) -> list:
        if self._eps is None:
            eps = []
            for s in SUBSETS:
                f = self.path / s / "valid_trajectory_index.json"
                if not f.exists():
                    continue
                for key, files in json.loads(f.read_text()).items():
                    (rel, trajs), = list(files.items())[:1]
                    traj, n = next(iter(trajs.items()))
                    link = self.path / s / key
                    target = os.path.realpath(link) if link.exists() else map_path(os.readlink(link), self.path_map)
                    eps.append(EpisodeRef(s, key, map_path(target, self.path_map), Path(rel).name, traj, int(n)))
            self._eps = eps
        return self._eps

    def manifest(self) -> dict:
        f = self.path / "split-manifest.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def index(self, subset: str) -> dict:
        f = self.path / subset / "valid_trajectory_index.json"
        return json.loads(f.read_text()) if f.exists() else {}


class Episode:
    """One episode folder (one trajectory of its h5 file)."""

    def __init__(self, directory: str, h5: str | None = None, traj: str = "traj_0", key: str | None = None,
                 cameras=None, path_map=()):
        self.dir = Path(map_path(directory, path_map))
        h5s = sorted(self.dir.glob("trajectories_*.h5"))
        if h5 is None:
            if len(h5s) != 1:
                raise ValueError(f"{self.dir}: {len(h5s)} trajectories_*.h5 files; name the one to use")
            h5 = h5s[0].name
        self.h5_path = self.dir / h5
        self.traj = traj
        self.key = key or self.dir.name
        self.batch = h5[len("trajectories_"):-len(".h5")]               # e.g. batch_1_of_1
        self.seed, self.extras = self._find_extras()
        rf = self.extras / "result.json"
        self.result = json.loads(rf.read_text()) if rf.exists() else {}
        import h5py
        with h5py.File(self.h5_path, "r") as f:
            t = f[traj]
            self.scene = json.loads(_dec(t["obs_scene"][()])) if "obs_scene" in t else {}
            sensors = t["obs/sensor_param"]
            videos = t["obs/sensor_data"] if "obs/sensor_data" in t else {}
            self.T = int(t["obs/agent/qpos"].shape[0]) if "obs/agent/qpos" in t else None
            self.base_xy = (np.asarray(t["obs/extra/robot_base_pose"][0][:2], np.float64)
                            if "obs/extra/robot_base_pose" in t else None)
            self.cams = {}
            for c in sensors:
                if c not in videos:
                    continue                                               # a camera without an RGB video
                g = sensors[c]
                self.cams[c] = dict(K=np.asarray(g["intrinsic_cv"]),
                                    pose_field=np.asarray(g["cam2world_gl"]) if "cam2world_gl" in g else None,
                                    extrinsic_cv=np.asarray(g["extrinsic_cv"]) if "extrinsic_cv" in g else None,
                                    video=_dec(videos[c][()]))
        if self.T is None:
            self.T = len(next(iter(self.cams.values()))["K"])
        self.cameras = self._camera_order(cameras)
        self.prompt = self.scene.get("task_description") or self.result.get("prompt") or ""
        dt_ms = self.scene.get("policy_dt_ms", self.result.get("policy_dt_ms"))
        self.policy_dt = float(dt_ms) / 1000.0 if dt_ms is not None else None
        if self.result.get("prompt") not in (None, self.prompt):
            raise ValueError(f"{self.dir}: result.json prompt {self.result.get('prompt')!r} != h5 {self.prompt!r}")

    # ------------------------------------------------------------------------------------------------ files
    def _find_extras(self) -> tuple:
        """(seed, extras/seed_<seed> folder) of this trajectory: the yield record lists the saved seeds in trajectory
        order (traj_i = the i-th saved episode); without a record, the only seed folder."""
        y = self.dir / f"trajectories_{self.batch}.yield.json"
        i = int(self.traj.split("_")[-1]) if self.traj.split("_")[-1].isdigit() else 0
        if y.exists():
            saved = [e for e in json.loads(y.read_text()).get("episodes", []) if e.get("saved")]
            if len(saved) <= i:
                raise ValueError(f"{self.dir}: {y.name} lists {len(saved)} saved episodes, need {self.traj}")
            seed = int(saved[i]["seed"])
            d = self.dir / "extras" / f"seed_{seed:06d}"
            if not d.exists():
                cand = [p for p in (self.dir / "extras").glob("seed_*") if int(p.name.split("_")[-1]) == seed]
                if not cand:
                    raise FileNotFoundError(f"{self.dir}: no extras folder for seed {seed}")
                d = cand[0]
            return seed, d
        seeds = sorted((self.dir / "extras").glob("seed_*"))
        if len(seeds) != 1:
            raise ValueError(f"{self.dir}: no yield record and {len(seeds)} extras/seed_* folders")
        return int(seeds[0].name.split("_")[-1]), seeds[0]

    @property
    def model_path(self) -> Path:
        for n in ("model.mjb.gz", "model.mjb"):
            if (self.extras / n).exists():
                return self.extras / n
        raise FileNotFoundError(f"{self.extras}: no model.mjb(.gz)")

    @property
    def states_path(self) -> Path:
        return self.extras / "states.npz"

    def video_path(self, camera: str) -> Path:
        return self.dir / self.cams[camera]["video"]

    def _camera_order(self, cameras) -> list:
        if cameras:
            missing = [c for c in cameras if c not in self.cams]
            if missing:
                raise ValueError(f"{self.dir}: cameras {missing} not in the h5 (it has {sorted(self.cams)})")
            return list(cameras)
        return list(self.cams)

    # ------------------------------------------------------------------------------------------------ cameras
    def pose_convention(self, camera: str, declared: str = "auto") -> str:
        """Axis convention of the h5 camera-to-world field (``cam2world_gl``).  "auto": compared with the inverse of
        ``extrinsic_cv`` (world-to-camera, OpenCV axes): equal -> "opencv", equal after flipping y and z -> "opengl".
        The field name is not trusted: datasets exist where it holds OpenCV axes."""
        if declared in ("opencv", "opengl"):
            return declared
        c = self.cams[camera]
        if c["pose_field"] is None:
            return "extrinsic"
        if c["extrinsic_cv"] is None:
            raise ValueError(f"{self.dir}: camera {camera} has no extrinsic_cv to tell the convention of cam2world_gl; "
                             f"declare it (pose_convention 'opencv' or 'opengl')")
        e = np.asarray(c["extrinsic_cv"][:1], np.float64)
        e4 = np.concatenate([e, np.tile([0.0, 0.0, 0.0, 1.0], (len(e), 1, 1))], 1)
        inv = np.linalg.inv(e4)
        g = np.asarray(c["pose_field"][:1], np.float64)
        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        if np.abs(inv - g).max() < 1e-6:
            return "opencv"
        if np.abs(inv @ flip - g).max() < 1e-6:
            return "opengl"
        raise ValueError(f"{self.dir}: camera {camera}: cam2world_gl is neither inv(extrinsic_cv) nor its OpenGL form")

    def c2w_cv(self, camera: str, declared: str = "auto") -> np.ndarray:
        """(T, 4, 4) camera-to-world matrices in OpenCV axes (+x right, +y down, +z forward)."""
        c = self.cams[camera]
        conv = self.pose_convention(camera, declared)
        if conv == "extrinsic":
            e = np.asarray(c["extrinsic_cv"], np.float64)
            e4 = np.concatenate([e, np.tile([0.0, 0.0, 0.0, 1.0], (len(e), 1, 1))], 1)
            return np.linalg.inv(e4)
        g = np.asarray(c["pose_field"], np.float64)
        if conv == "opencv":
            return g
        g = g.copy()                                                       # OpenGL -> OpenCV: flip the y and z axes
        g[:, :3, 1] *= -1
        g[:, :3, 2] *= -1
        return g

    def is_static(self, camera: str, tol: float = 1e-6) -> bool:
        """True when the camera's pose does not change over the episode."""
        c = self.cams[camera]
        g = c["pose_field"] if c["pose_field"] is not None else c["extrinsic_cv"]
        g = np.asarray(g, np.float64)
        return bool(np.abs(g - g[:1]).max() <= tol)

    # ------------------------------------------------------------------------------------------------ media
    def frames(self, camera: str) -> np.ndarray:
        """(T, H, W, 3) uint8 RGB of the recorded mp4 (OpenCV's decoder)."""
        import cv2
        cap = cv2.VideoCapture(str(self.video_path(camera)))
        out = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            out.append(bgr[..., ::-1])
        cap.release()
        if len(out) != self.T:
            raise ValueError(f"{self.video_path(camera)}: {len(out)} frames, the h5 has {self.T}")
        return np.stack(out)

    def frame0(self, camera: str) -> np.ndarray:
        """(H, W, 3) uint8 RGB of the first recorded frame."""
        import cv2
        cap = cv2.VideoCapture(str(self.video_path(camera)))
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"{self.video_path(camera)}: cannot read the first frame")
        return bgr[..., ::-1].copy()

    def video_size(self, camera: str) -> tuple:
        """(width, height) of the recorded video."""
        import cv2
        cap = cv2.VideoCapture(str(self.video_path(camera)))
        wh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return wh

    def times(self, n: int | None = None) -> list:
        """Frame times in seconds: frame index x the policy step (falls back to the video frame rate)."""
        dt = self.policy_dt
        if dt is None:
            dt = 1.0 / float(video_rate(self.video_path(self.cameras[0])))
        return [i * dt for i in range(self.T if n is None else n)]

    def object_names(self, categories: dict | None = None) -> dict:
        """{asset uid: category} for naming objects: an optional table (``categories``) plus the distractor categories
        that result.json records."""
        cats = dict(categories or {})
        cats.update({d["uid"]: d.get("category") for d in (self.result.get("variation") or {}).get("distractors", [])
                     if d.get("uid") and d.get("category")})
        return cats


def video_rate(path):
    """The frame rate of a video (a Fraction), kept for the re-rendered file."""
    from fractions import Fraction

    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        r = s.average_rate or s.base_rate or Fraction(15)
    return Fraction(r)


def load_categories(path: str | None) -> dict:
    """An optional {asset uid: category} JSON (e.g. built from the asset library's metadata)."""
    if not path:
        return {}
    return json.loads(Path(path).read_text())
