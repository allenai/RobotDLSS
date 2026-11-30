"""``python -m rerender check``: is the dataset readable and is the replay pixel-aligned with the recorded videos?

Checks, for one episode: the MuJoCo version, the cameras (static or moving, axis convention of the pose field,
centred pinhole), the instance-id rules (which bodies became the robot, the object to move, the receptacle, other
objects, the support), the object nouns used in the prompts, and the replay against the recorded video at the first,
middle and last frame (PSNR and edge recall per camera).  With ``--out``, writes check.jpg: per camera the recorded
frame 0, the replayed frame 0, its instance ids and its depth.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PSNR_MIN = 25.0              # the replay renders with MuJoCo's default look, the recording may use other lighting /
EDGES_MIN = 0.8              # textures; misaligned replays give ~12-18 dB and an edge recall of ~0.3-0.5


def _colour_ids(ids: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(0)
    lut = rng.integers(40, 255, (256, 3)).astype(np.uint8)
    lut[0] = (0, 0, 0)
    lut[1] = (230, 230, 230)
    return lut[ids]


def _colour_depth(d: np.ndarray) -> np.ndarray:
    import cv2
    ok = np.isfinite(d) & (d > 0)
    x = np.zeros(d.shape, np.uint8)
    if ok.any():
        lo, hi = np.percentile(d[ok], [1, 99])
        x[ok] = np.clip(255 * (1 - (d[ok] - lo) / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)
    return cv2.applyColorMap(x, cv2.COLORMAP_VIRIDIS)[..., ::-1]


def check_episode(a) -> dict:
    from . import config, dataset, replay, step0
    preset = config.load_preset(a.preset)
    split = dataset.Split(a.split, dataset.parse_path_map(a.path_map))
    eps = split.episodes()
    e = next((x for x in eps if x.key == a.episode), None) if a.episode else eps[0]
    if e is None:
        raise KeyError(f"episode {a.episode!r} not in the split")
    ep = dataset.Episode(e.dir, e.h5, e.traj, key=e.key, cameras=preset.cameras)
    out = dict(key=e.key, dir=str(ep.dir), frames=ep.T, prompt=ep.prompt, policy_dt_s=ep.policy_dt,
               mujoco_model_version=ep.result.get("mujoco_version"))
    problems = []
    try:
        out["mujoco"] = replay.check_mujoco_version(ep)
    except RuntimeError as err:
        out["problems"] = [str(err)]
        out["ok"] = False
        return out
    cams = {}
    for c in ep.cameras:
        cams[c] = dict(static=ep.is_static(c), pose_field=ep.pose_convention(c, a.pose_convention),
                       focal=round(float(ep.cams[c]["K"][0][0, 0]), 2), size=list(ep.video_size(c)),
                       video=ep.cams[c]["video"])
    out["cameras"] = cams
    rep = replay.Replayer(ep, preset, pose_convention=a.pose_convention, categories=dataset.load_categories(a.categories))
    try:
        out["instances"] = rep.instances
        roles = {t["role"] for t in rep.instances}
        if not (rep.lut == 1).any():
            problems.append("no geom has id 1 (robot): check the preset's id rules")
        for role in ("pickup", "receptacle"):
            if role not in roles:
                problems.append(f"no body with role {role!r}: object close-ups fall back to other objects")
        out["nouns"] = dict(zip(("pickup", "receptacle"), step0.object_nouns(rep)))
        frames = sorted({0, ep.T // 2, ep.T - 1})
        align, gb, rec = replay.check_alignment(ep, rep, frames)
        out["alignment"] = align
        for c, r in align.items():
            if r["psnr"] < PSNR_MIN or r["edge_recall"] < EDGES_MIN:
                problems.append(f"camera {c}: replay vs video {r['psnr']} dB, edge recall {r['edge_recall']}: "
                                f"the replay is not aligned (camera convention, states, or the wrong seed folder)")
        cover = {}
        for c in ep.cameras:
            ids = gb[c]["ids"][0]
            cover[c] = dict(robot=round(float((ids == 1).mean()), 3), objects=round(float((ids >= 10).mean()), 3),
                            background=round(float((ids == 0).mean()), 3))
        out["id_coverage_frame0"] = cover
        if getattr(a, "out", ""):
            import cv2
            rows = []
            for c in ep.cameras:
                tiles = [rec[c][0], gb[c]["rgb"][0], _colour_ids(gb[c]["ids"][0]), _colour_depth(gb[c]["depth"][0])]
                h = 184
                tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h), interpolation=cv2.INTER_AREA) for t in tiles]
                row = np.concatenate(tiles, 1)
                cv2.putText(row, c, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
                rows.append(row)
            Path(a.out).mkdir(parents=True, exist_ok=True)
            p = Path(a.out) / "check.jpg"
            cv2.imwrite(str(p), np.concatenate(rows, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            out["picture"] = str(p)
    finally:
        rep.close()
    out["problems"] = problems
    out["ok"] = not any("not aligned" in p or "id 1" in p for p in problems)
    return out
