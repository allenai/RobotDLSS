"""The step-0 views of an episode: the inputs of the reference generation.

  * every recorded camera at frame 0 (kind "frame"): RGB = frame 0 of the recorded video, ids from the replay;
  * virtual close-up cameras (kind "crop") of the object to move, the receptacle and the nearest other object(s),
    rendered by the replay's free camera from the far side of the object (the arm does not occlude it), choosing the
    least occluded of eight directions by segmentation probes.

Object nouns come from a {uid: category} table when one is given, else from the task prompt: the first "the X" is the
object to move, the last "the Y" the receptacle ("drop the cork into the mug" -> "cork", "mug").
"""
from __future__ import annotations

import re

import numpy as np

_STOP = r"(?:into|onto|inside|in|on|next to|beside|near|under|over|behind|in front of|from|to|with|and|so|until|then)"


def prompt_nouns(prompt: str) -> tuple:
    """("the X" first, "the Y" last) of a task prompt; "object" / "container" when absent."""
    p = " " + (prompt or "").lower().strip().rstrip(".") + " "
    found = [m.group(1).strip() for m in re.finditer(rf"\bthe ([a-z0-9][a-z0-9 \-']*?)(?= {_STOP}\b| ?[,.;]| $)", p)]
    found = [f for f in found if f]
    pick = found[0] if found else "object"
    place = found[-1] if len(found) > 1 else "container"
    return pick, place


def object_nouns(rep) -> tuple:
    """(noun of the object to move, noun of the receptacle): their categories when known, else the prompt's nouns."""
    by_role = {}
    for t in rep.instances:
        by_role.setdefault(t["role"], t)
    fp, fl = prompt_nouns(rep.ep.prompt)
    pick = (by_role.get("pickup") or {}).get("category") or fp
    place = (by_role.get("receptacle") or {}).get("category") or fl
    return str(pick), str(place)


def body_sphere(model, data, root: int):
    """Centre and radius of the world bounding box of every geom under a root body."""
    gs = [g for g in range(model.ngeom) if int(model.body_rootid[model.geom_bodyid[g]]) == root]
    if not gs:
        return np.asarray(data.xpos[root], float), 0.05
    pts = []
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    for g in gs:
        a = np.asarray(model.geom_aabb[g], float)                     # local centre (3) + half sizes (3)
        R = np.asarray(data.geom_xmat[g], float).reshape(3, 3)
        loc = a[:3][None] + signs * a[3:][None]
        pts.append(np.asarray(data.geom_xpos[g], float)[None] + loc @ R.T)
    pts = np.concatenate(pts)
    lo, hi = pts.min(0), pts.max(0)
    return (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2)


def closeup_pose(center, radius, base_xy, elev_deg: float, azim_deg: float, fov_deg: float, fill: float):
    """A camera looking at a sphere from the side opposite the robot base; the sphere fills ``fill`` of the height."""
    d_h = np.asarray(center[:2], float) - np.asarray(base_xy[:2], float)
    d_h = d_h / (np.linalg.norm(d_h) + 1e-9)
    d_h = -d_h
    a = np.radians(azim_deg)
    d_h = np.array([np.cos(a) * d_h[0] - np.sin(a) * d_h[1], np.sin(a) * d_h[0] + np.cos(a) * d_h[1]])
    e = np.radians(elev_deg)
    dist = max(radius, 0.03) / np.tan(np.radians(fov_deg) / 2) / max(fill, 0.1)
    back = np.array([-d_h[0] * np.cos(e), -d_h[1] * np.cos(e), np.sin(e)])
    pos = np.asarray(center, float) + dist * back
    fwd = np.asarray(center, float) - pos
    fwd /= np.linalg.norm(fwd)
    return pos.astype(np.float32), fwd.astype(np.float32), np.array([0, 0, 1], np.float32)


def views(rep, frame0: dict, compose: dict, fov_close: float = 40.0) -> dict:
    """{name: dict(rgb, ids, kind, ...)} at frame 0; ``frame0`` = {camera: recorded RGB (H, W, 3)}."""
    import mujoco
    ep = rep.ep
    rep.set_frame(0)
    H, W = rep.height, rep.width
    out = {}
    for c in ep.cameras:
        res = rep.render(*rep.camera_args(c, 0), depth=False, size=rep.size_of[c])
        out[c] = dict(rgb=frame0[c], ids=res["ids"], kind="frame", camera=c)
    model, data = rep.model, rep.data
    roots = {t["id"]: t for t in rep.instances}
    root_body = {rid: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, t["root"]) for rid, t in roots.items()}
    first = {}
    for t in rep.instances:
        first.setdefault(t["role"], t["id"])
    pick_id, place_id = first.get("pickup"), first.get("receptacle")
    base_xy = ep.base_xy
    if base_xy is None:                                                # no robot base pose: the robot's root body
        robot = [g for g in range(model.ngeom) if rep.lut[g] == 1]
        base_xy = np.asarray(data.xpos[int(model.body_rootid[model.geom_bodyid[robot[0]]])][:2]) if robot else np.zeros(2)
    targets = [(r, i) for r, i in (("pickup", pick_id), ("receptacle", place_id)) if i is not None]
    others = [rid for rid, t in roots.items() if t["role"] == "object"]
    anchor = pick_id if pick_id is not None else place_id if place_id is not None else (others[0] if others else None)
    if anchor is not None and others:
        pc, _ = body_sphere(model, data, root_body[anchor])
        others.sort(key=lambda rid: np.linalg.norm(body_sphere(model, data, root_body[rid])[0] - pc))
        n_other = compose.get("distractors", 0) + (2 - len(targets))      # the nearest other objects fill the slots
        targets += [("object", rid) for rid in others[:max(n_other, 0)]]  # of a missing pickup / receptacle
    first_t = next((t for t in targets if t[1] is not None), None)
    while first_t is not None and len(targets) < 3:                    # always 3 close-ups (fixed layout)
        targets.append(("pickup", first_t[1]))
    seen = {}
    for role, rid in targets:
        if rid is None:
            continue
        k = seen.get(rid, 0)
        seen[rid] = k + 1
        center, radius = body_sphere(model, data, root_body[rid])
        radius = float(np.clip(radius, 0.04, 0.2))
        best = None
        for dj in (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0):
            pos, fwd, up = closeup_pose(center, radius, base_xy, compose.get("closeup_elev_deg", 55),
                                        compose.get("closeup_azim_jitter_deg", 0) + dj + 90.0 * k, fov_close,
                                        compose.get("closeup_scale", 0.6))
            vis = int((rep.render(pos, fwd, up, fov_close, depth=False)["ids"] == rid).sum())
            if best is None or vis > best[0] * 1.15:
                best = (vis, pos, fwd, up, dj)
            if vis > 0.12 * H * W:
                break
        vis, pos, fwd, up, dj = best
        res = rep.render(pos, fwd, up, fov_close, rgb=True, depth=False)
        t = roots[rid]
        out[f"closeup_{role}_{rid}" + (f"_{k}" if k else "")] = dict(
            rgb=res["rgb"], ids=res["ids"], kind="crop", role=role, iid=int(rid), name=t.get("category") or t["uid"],
            visible_px=int((res["ids"] == rid).sum()), azim_offset=dj)
    return out
