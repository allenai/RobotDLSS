"""Reference pictures for one episode and one appearance copy, written as a RobotDLSS reference folder (refs.json).

    step-0 views (recorded frames + virtual close-ups, with ids)
      --FLUX.2 [klein] 4B image edits--> "photos" with the copy's look
      --layout check (edge recall vs the simulated view)--> scene group: 3 whole frames with id maps (the aligned
        frame of their static camera)
      --colour checks (table colour across frames; each close-up vs the same object in the frames)--> 3 object
        close-ups (crop + mask + id)
      + 1 robot close-up (one of your robot photos, or a cut of the robot from an edited frame)
      --> refs.json (7 references, fixed sizes: one compiled layout for the fast renderer)

Every decision and check result is written to refs.json["record"].
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import styles as V
from .replay import edge_recall

FLUX_REPO = "black-forest-labs/FLUX.2-klein-4B"
FLUX_FILES = ["model_index.json", "transformer/*", "vae/*", "scheduler/*", "text_encoder/*", "tokenizer/*"]
CROP = 256                   # close-up size (fixed layout)
LAYOUT_MIN = 0.45            # edge recall below this: the edit moved the layout -> the frame gets no id map
LAYOUT_MIN_CROP = 0.55       # close-ups: stricter (redo with another seed, then drop)
LICENCE = "generated with FLUX.2 [klein] 4B (Apache-2.0)"


# ------------------------------------------------------------------------------------------------ the image editor
def load_editor(flux: str = FLUX_REPO, device: str = "cuda"):
    """FLUX.2 [klein] 4B image-editing pipeline (diffusers), bf16, from a local folder or a Hub repository."""
    import os

    import torch
    from diffusers import Flux2KleinPipeline
    path = flux
    if not os.path.isdir(flux):
        from huggingface_hub import snapshot_download
        path = snapshot_download(flux, allow_patterns=FLUX_FILES)
    pipe = Flux2KleinPipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def edit(pipe, img: np.ndarray, prompt: str, seed: int, steps: int = 4, second=None) -> np.ndarray:
    """One edit of ``img`` (H, W, 3) uint8; ``second``: an optional second input image (the style anchor)."""
    import torch
    from PIL import Image
    H, W = img.shape[:2]
    g = torch.Generator(device=pipe.device).manual_seed(int(seed))
    images = [Image.fromarray(img)] + ([second] if second is not None else [])
    out = pipe(image=images, prompt=prompt, height=H, width=W, num_inference_steps=steps, guidance_scale=1.0,
               generator=g).images[0]
    out = np.asarray(out.convert("RGB"))
    if out.shape[:2] != (H, W):
        import cv2
        out = cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA)
    return out


# ------------------------------------------------------------------------------------------------ helpers
def _crop_square(img, mask, margin=0.2, min_px=96):
    ys, xs = np.nonzero(mask)
    if len(ys) < 30:
        return None
    H, W = mask.shape
    side = max(min_px, int(max(np.ptp(ys) + 1, np.ptp(xs) + 1) * (1 + 2 * margin)))
    side = min(side, H, W)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    y0 = int(np.clip(cy - side // 2, 0, H - side))
    x0 = int(np.clip(cx - side // 2, 0, W - side))
    return img[y0:y0 + side, x0:x0 + side], mask[y0:y0 + side, x0:x0 + side]


def _square(img, mask, size=CROP):
    from PIL import Image
    ci = np.asarray(Image.fromarray(img).resize((size, size), Image.BICUBIC))
    cm = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)) > 127
    return ci, cm


def _save(img, path):
    from PIL import Image
    Image.fromarray(img).save(path)


def _support_ids(instances: list, views: dict, scene_names: list) -> tuple:
    """Ids of the support surfaces (role "support" in the preset); without one, the largest object id that covers at
    least 3 % of every scene frame."""
    ids = [int(t["id"]) for t in instances if t.get("role") == "support"]
    if ids:
        return ids, "preset"
    best = None
    for i in range(12, 255):
        fr = [float((views[n]["ids"] == i).mean()) for n in scene_names]
        if fr and min(fr) >= 0.03 and (best is None or sum(fr) > best[1]):
            best = (i, sum(fr))
    return ([best[0]], "largest_shared") if best else ([], "none")


def _table_check(views, edited, layout, scene_names, hero, instances, follow, seed, redo, max_dab=20.0) -> dict:
    """The support surface must have the same colour in every scene frame: median a*b* vs the reference frame
    <= ``max_dab``, else re-edit (new seed, up to ``redo`` times), else drop the frame."""
    sids, how = _support_ids(instances, views, scene_names)

    def chroma(n):
        return {i: V.surface_chroma(edited[n], views[n]["ids"] == i) for i in sids}

    def spread(n, ref):
        a, b = chroma(n), chroma(ref)
        d = [float(np.hypot(*(a[i][1:] - b[i][1:]))) for i in sids if a[i] is not None and b[i] is not None]
        return max(d) if d else None
    area = {n: sum(int((views[n]["ids"] == i).sum()) for i in sids) for n in scene_names}
    ref = hero if any(V.surface_chroma(edited[hero], views[hero]["ids"] == i) is not None for i in sids) else \
        max(scene_names, key=lambda n: area[n])
    before = {n: spread(n, ref) for n in scene_names if n != ref}
    after, redos, dropped = dict(before), {}, []
    for n in scene_names:
        if n == ref or after.get(n) is None or after[n] <= max_dab:
            continue
        for r in range(redo):
            edited[n] = follow(n, seed + 301 + r)
            layout[n] = edge_recall(views[n]["rgb"], edited[n])
            redos[n] = r + 1
            after[n] = spread(n, ref)
            if after[n] is None or after[n] <= max_dab:
                break
        if after[n] is not None and after[n] > max_dab and n != hero:
            dropped.append(n)
    rnd = lambda d: {k: (round(x, 1) if x is not None else None) for k, x in d.items()}  # noqa: E731
    vals_b = [x for x in before.values() if x is not None]
    vals_a = [x for n, x in after.items() if x is not None and n not in dropped]
    return dict(support_ids=sids, how=how, ref=ref, before=rnd(before), after=rnd(after), redo=redos, dropped=dropped,
                spread_before=round(max(vals_b), 1) if vals_b else None,
                spread_after=round(max(vals_a), 1) if vals_a else (0.0 if vals_b else None), max_dab=max_dab)


# ------------------------------------------------------------------------------------------------ robot photos
def load_robot_photos(folder: str | None) -> list:
    """Your robot photos: a folder with refs.json in the RobotDLSS reference format.  Each entry is a photo of
    the real robot with its pixels labelled: ``mask`` + ``"iid": 1`` (kinds crop / isolated), or an ``iid_map`` whose
    robot pixels are 1 (kinds frame / overview).  -> [dict(name, rgb, mask, source)]"""
    if not folder:
        return []
    import cv2
    root = Path(folder)
    doc = json.loads((root / "refs.json").read_text())
    out = []
    for i, r in enumerate(doc["refs"]):
        img = cv2.imread(str(root / r["file"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"{root / r['file']}: cannot read")
        img = img[..., ::-1].copy()
        if r.get("mask"):
            if int(r.get("iid", 1)) != 1:
                continue                                                 # not a robot photo
            m = cv2.imread(str(root / r["mask"]), cv2.IMREAD_GRAYSCALE) > 127
        elif r.get("iid_map"):
            m = cv2.imread(str(root / r["iid_map"]), cv2.IMREAD_UNCHANGED) == 1
        else:
            raise ValueError(f"{root}/refs.json entry {i}: a robot photo needs a mask (iid 1) or an iid_map")
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape != img.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        if m.sum() < 100:
            raise ValueError(f"{root / r['file']}: fewer than 100 robot pixels")
        out.append(dict(name=Path(r["file"]).stem, rgb=img, mask=m, source=r.get("source") or f"robot photo {r['file']}",
                        licence=r.get("licence")))
    if not out:
        raise ValueError(f"{root}/refs.json: no robot photo (entries with iid 1 or an iid_map)")
    return out


def robot_crop(photo: dict, margin: float = 0.06, square: int = CROP) -> tuple:
    """Crop a robot photo to its mask box (+ margin), pad to a square, resize to ``square``."""
    import cv2
    img, m = photo["rgb"], photo["mask"]
    ys, xs = np.nonzero(m)
    H, W = m.shape
    dy, dx = int(margin * H), int(margin * W)
    y0, y1 = max(0, ys.min() - dy), min(H, ys.max() + dy + 1)
    x0, x1 = max(0, xs.min() - dx), min(W, xs.max() + dx + 1)
    crop, mc = img[y0:y1, x0:x1], m[y0:y1, x0:x1]
    s = 512 / max(crop.shape[:2])
    if s < 1:
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
        mc = cv2.resize(mc.astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    h, w = crop.shape[:2]
    S = max(h, w)
    pi = np.zeros((S, S, 3), np.uint8)
    pm = np.zeros((S, S), bool)
    oy, ox = (S - h) // 2, (S - w) // 2
    pi[oy:oy + h, ox:ox + w] = crop
    pm[oy:oy + h, ox:ox + w] = mc
    crop = cv2.resize(pi, (square, square), interpolation=cv2.INTER_AREA)
    mc = cv2.resize(pm.astype(np.uint8), (square, square), interpolation=cv2.INTER_NEAREST) > 0
    return crop, mc


# ------------------------------------------------------------------------------------------------ one copy
def build(pipe, views: dict, variant: dict, out_dir: str, instances: list, static_cameras=(),
          robot_photos: list | None = None, robot_description: str = "", steps: int = 4, redo: int = 2,
          keep_debug: bool = False) -> dict:
    """Write one copy's reference folder (``out_dir``/refs.json + pictures) from its step-0 ``views``
    (step0.views) and its look ``variant`` (styles.sample); returns the refs.json document."""
    import torch
    from PIL import Image
    v = variant
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pick, place = v["objects"]["pickup"]["name"], v["objects"]["receptacle"]["name"]
    scene_names = [n for n in v["compose"]["scene_views"] if n in views]
    if not scene_names:                                                    # static cameras first, then any camera
        frames = [n for n, d in views.items() if d["kind"] == "frame"]
        scene_names = ([n for n in frames if n in static_cameras] + [n for n in frames if n not in static_cameras])[:3]
    if not scene_names:
        raise ValueError("no camera view for the scene references")
    hero = scene_names[0]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    edited, layout = {}, {}
    edited[hero] = edit(pipe, views[hero]["rgb"], V.scene_prompt(v, robot_description), v["seed"], steps)
    hero_pil = Image.fromarray(edited[hero])

    def follow(n, seed):
        im = views[n]["rgb"]
        if views[n]["kind"] == "crop":                                     # close-ups: single-image edit
            role = views[n].get("role", "object")
            noun = pick if role == "pickup" else place if role == "receptacle" else "object"
            return edit(pipe, im, V.closeup_prompt(v, noun, role), seed, steps)
        return edit(pipe, im, V.follow_prompt(v, "a view of the same room from another camera"), seed, steps,
                    second=hero_pil)

    closeups = [n for n, d in views.items() if d["kind"] == "crop"]
    for n in scene_names[1:] + closeups:
        edited[n] = follow(n, v["seed"] + 1)
    for n in edited:
        layout[n] = edge_recall(views[n]["rgb"], edited[n])
    for n in closeups:                                                     # layout moved: redo with another seed
        for r in range(redo):
            if layout[n] >= LAYOUT_MIN_CROP:
                break
            edited[n] = follow(n, v["seed"] + 101 + r)
            layout[n] = edge_recall(views[n]["rgb"], edited[n])
    table = _table_check(views, edited, layout, scene_names, hero, instances, follow, v["seed"], redo)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gen_s = time.time() - t0
    refs, checks = [], {}
    # scene group: whole frames with their simulated id maps; a static camera's frame is its aligned frame
    scene_imgs, scene_ids = [], []
    for n in scene_names:
        if n in table["dropped"]:                                         # table colour still off: the anchor frame
            k = sum(1 for x in refs if x.get("repeat_of"))                # again in this slot, under its own file
            fn = f"frame_{hero}_repeat{k}.png"                            # name (one refs.json entry per file)
            _save(edited[hero], out / fn)
            r = dict(file=fn, kind="frame", domain="generated", camera=hero, repeat_of=f"frame_{hero}.png",
                     layout=round(float(layout[hero]), 3),
                     source=f"anchor frame repeated: the edit of {n} kept a different table colour", licence=LICENCE)
            if layout[hero] >= LAYOUT_MIN:
                _save(views[hero]["ids"], out / f"frame_{hero}_repeat{k}_iid.png")
                r["iid_map"] = f"frame_{hero}_repeat{k}_iid.png"
            refs.append(r)
            continue
        fn = f"frame_{n}.png"
        _save(edited[n], out / fn)
        r = dict(file=fn, kind="frame", domain="generated", camera=n, layout=round(float(layout[n]), 3),
                 source=f"FLUX.2 [klein] edit of the step-0 view of camera {n}", licence=LICENCE)
        if layout[n] >= LAYOUT_MIN:
            _save(views[n]["ids"], out / f"frame_{n}_iid.png")
            r["iid_map"] = f"frame_{n}_iid.png"
            scene_imgs.append(edited[n])
            scene_ids.append(views[n]["ids"])
            if n in static_cameras:
                r["camera_of"] = n
        refs.append(r)
    # object close-ups + consistency with the scene frames
    for n in closeups:
        d = views[n]
        iid = int(d["iid"])
        mask = d["ids"] == iid
        c = _crop_square(edited[n], mask)
        chk = dict(layout=round(float(layout[n]), 3), visible_px=int(mask.sum()))
        if c is None or layout[n] < LAYOUT_MIN_CROP:
            chk.update(passed=False, reason="not visible" if c is None else "layout moved")
            checks[n] = chk
            continue
        cons = V.consistency(c[0], c[1], scene_imgs, [ids == iid for ids in scene_ids])
        chk.update(cons)
        checks[n] = chk
        if not cons["passed"]:
            continue
        ci, cm = _square(*c)
        fn = f"crop_{n}.png"
        _save(ci, out / fn)
        _save((cm * 255).astype(np.uint8), out / f"crop_{n}_mask.png")
        refs.append(dict(file=fn, kind="crop", mask=f"crop_{n}_mask.png", iid=iid, role=d["role"], name=d.get("name"),
                         domain="generated", source=f"FLUX.2 [klein] edit of a virtual close-up camera ({n})",
                         licence=LICENCE))
    # keep 3 close-ups: a dropped close-up is replaced by a cut of the same object from the scene frame where it is
    # largest (consistent by construction); only if the object is too small everywhere, another close-up is repeated
    have = {r.get("iid") for r in refs if r["kind"] == "crop"}
    for n in closeups:
        d = views[n]
        iid = int(d["iid"])
        if checks.get(n, {}).get("passed") or (iid in have and n.endswith(("_1", "_2"))):
            continue
        best = None
        for im, ids in zip(scene_imgs, scene_ids):
            m = ids == iid
            if m.sum() >= 150 and (best is None or m.sum() > best[1].sum()):
                best = (im, m)
        if best is None:
            continue
        c = _crop_square(best[0], best[1], margin=0.35, min_px=48)
        if c is None:
            continue
        ci, cm = _square(*c)
        fn = f"cut_{n}.png"
        _save(ci, out / fn)
        _save((cm * 255).astype(np.uint8), out / f"cut_{n}_mask.png")
        refs.append(dict(file=fn, kind="crop", mask=f"cut_{n}_mask.png", iid=iid, role=d["role"], name=d.get("name"),
                         domain="generated", source=f"cut of the {d['role']} object from an edited scene frame "
                         f"(close-up {n} dropped)", licence=LICENCE))
        checks.setdefault(n, {})["replaced_by_scene_cut"] = True
        have.add(iid)
    crops = [r for r in refs if r["kind"] == "crop"]
    k = 0
    while crops and len(crops) < 3:
        dup = dict(crops[k % len(crops)], source=crops[k % len(crops)]["source"] + " (repeated to keep 3 close-ups)")
        refs.append(dup)
        crops.append(dup)
        k += 1
    # the robot: one of your photos, else a cut of the robot from the edited scene frame where it is largest
    robot = []
    if robot_photos:
        idx = (v.get("robot") or [0])[0] % len(robot_photos)
        p = robot_photos[idx]
        ci, cm = robot_crop(p)
        fn = f"robot_{p['name']}.png"
        _save(ci, out / fn)
        _save((cm * 255).astype(np.uint8), out / f"robot_{p['name']}_mask.png")
        robot.append(dict(file=fn, kind="crop", mask=f"robot_{p['name']}_mask.png", iid=1, domain="real",
                          source=p["source"], **({"licence": p["licence"]} if p.get("licence") else {})))
    else:
        best = None
        for im, ids in zip(scene_imgs, scene_ids):
            m = ids == 1
            if m.sum() >= 150 and (best is None or m.sum() > best[1].sum()):
                best = (im, m)
        if best is not None:
            c = _crop_square(best[0], best[1], margin=0.1, min_px=64)
            if c is not None:
                ci, cm = _square(*c)
                _save(ci, out / "cut_robot.png")
                _save((cm * 255).astype(np.uint8), out / "cut_robot_mask.png")
                robot.append(dict(file="cut_robot.png", kind="crop", mask="cut_robot_mask.png", iid=1,
                                  domain="generated", source="cut of the robot from an edited scene frame "
                                  "(no robot photos given)", licence=LICENCE))
    if robot:
        while sum(r["kind"] == "crop" for r in refs) < 3:                  # no object close-up at all
            refs.append(dict(robot[0], source=robot[0]["source"] + " (repeated to keep 3 close-ups)"))
    elif crops:
        robot = [dict(crops[0], source=crops[0]["source"] + " (repeated: no robot reference)")]
    refs += robot
    rec = dict(variant=v, layout={k: round(float(x), 3) for k, x in layout.items()}, checks=checks, gen_s=round(gen_s, 2),
               n_refs=len(refs), hero=hero, table_check=table, robot="photo" if robot_photos else "cut")
    doc = dict(refs=refs, record=rec)
    (out / "refs.json").write_text(json.dumps(doc, indent=1, default=str))
    if keep_debug:                                                         # the step-0 views and their edits
        for n in edited:
            Image.fromarray(views[n]["rgb"]).save(out / f"_sim_{n}.jpg", quality=90)
            Image.fromarray(edited[n]).save(out / f"_edit_{n}.jpg", quality=90)
    return doc
