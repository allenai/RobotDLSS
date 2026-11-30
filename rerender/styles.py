"""Seeded appearance draws for the re-rendered copies, the prompts of the image editor, and the colour checks that
keep the reference pictures of one copy consistent.

Each copy ``k`` of an episode draws its look from independent, seeded axes (seed = hash of episode key, copy and
axis, so a run is reproducible and one axis can be pinned while another varies):

    scene    table / counter material, walls, floor, furniture
    light    lighting and camera look
    objects  colour / material of the object to move and of the receptacle (geometry is fixed by the simulation);
             attributes that the task text names are kept ("the red mug" stays red)
    robot    which of your robot photos are used
    compose  which step-0 views form the scene group, close-up framing, extra object close-ups

``pin`` fixes axes, e.g. ``{"light": {"lighting": "...", "look": "..."}}``.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

SCENE = {
    "surface": ["light birch wood", "dark walnut wood", "white laminate", "grey granite stone", "butcher-block oak",
                "matte black laminate", "pale beech wood", "white marble", "light grey concrete", "cherry wood"],
    "walls": ["white painted walls", "light grey walls", "warm beige walls", "pale blue painted walls",
              "off-white walls with subtle plaster texture", "sage green walls", "white tiled backsplash and walls",
              "light wood panelling"],
    "floor": ["light oak hardwood floor", "grey ceramic tile floor", "dark walnut floor", "beige carpet",
              "polished concrete floor", "white vinyl floor", "terracotta tile floor"],
    "furniture": ["simple modern furniture", "rustic wooden furniture", "white kitchen cabinets", "dark cabinets",
                  "office furniture"],
}
LIGHT = {
    "lighting": ["soft daylight from a window", "warm indoor lamp light in the evening", "cool overcast daylight",
                 "bright overhead fluorescent office lighting", "mixed warm lamp light and daylight",
                 "neutral ceiling lights", "late afternoon sunlight with long soft shadows"],
    "look": ["photographed with a consumer RGB camera, slight sensor noise", "sharp, well exposed photo",
             "webcam-like photo with mild softness and slight noise", "photo with natural shadows and reflections",
             "slightly underexposed indoor photo"],
}
OBJ_COLOURS = ["red", "dark red", "orange", "yellow", "green", "dark green", "light blue", "navy blue", "purple", "pink",
               "white", "black", "grey", "brown", "beige", "teal"]
OBJ_MATERIALS = ["glossy ceramic", "matte ceramic", "brushed metal", "polished steel", "clear glass", "frosted glass",
                 "smooth plastic", "matte plastic", "natural wood", "painted wood", "woven", "stoneware"]
# a plain office / lab look, drawn for a share of the copies
OFFICE = dict(surface="light birch wood", walls="white painted walls", floor="grey ceramic tile floor",
              furniture="office furniture", lighting="bright overhead fluorescent office lighting",
              look="photographed with a consumer RGB camera, slight sensor noise")

COLOUR_WORDS = {"red", "orange", "yellow", "green", "blue", "purple", "violet", "pink", "white", "black", "grey", "gray",
                "brown", "beige", "teal", "cyan", "magenta", "silver", "gold", "golden", "dark", "light", "navy", "tan",
                "cream", "maroon", "turquoise", "colorful", "colourful", "multicolored", "transparent", "clear"}
MATERIAL_WORDS = {"metal", "metallic", "steel", "iron", "aluminum", "aluminium", "copper", "brass", "wood", "wooden",
                  "plastic", "glass", "ceramic", "porcelain", "clay", "stone", "marble", "paper", "cardboard", "rubber",
                  "fabric", "cloth", "leather", "wicker", "woven", "polished", "glossy", "matte", "shiny", "textured",
                  "striped", "patterned", "floral", "dotted", "checkered"}


def _rng(key: str, copy: int, axis: str, salt: str = "") -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(f"{salt}{key}#{copy}#{axis}".encode()).hexdigest()[:12], 16))


def named_attributes(texts) -> dict:
    """{"colour": [...], "material": [...]}: colour and material words that the given texts name."""
    words = set()
    for e in texts or []:
        words |= set(re.findall(r"[a-z]+", str(e).lower()))
    return dict(colour=sorted(words & COLOUR_WORDS), material=sorted(words & MATERIAL_WORDS))


def sample(key: str, copy: int, pick: str, place: str, guard_texts=(), scene_views=(), n_robot_photos: int = 0,
           pin: dict | None = None, office_share: float = 0.2, obj_change_p: float = 0.7, salt: str = "") -> dict:
    """The look of copy ``copy`` of episode ``key``.  ``pick`` / ``place``: nouns of the object to move and of the
    receptacle; ``guard_texts``: texts whose colour / material words must be kept (the task prompt);
    ``scene_views``: the cameras the scene group is drawn from; ``n_robot_photos``: how many robot photos
    were given.  The layout is fixed: 3 scene views, 3 object close-ups, 1 robot photo (7 references), so that the fast
    renderer compiles one program for every episode."""
    pin = pin or {}
    out = dict(copy=copy)
    r = _rng(key, copy, "scene", salt)
    office = bool(r.random() < office_share)
    out["scene"] = ({k: OFFICE[k] for k in SCENE} if office else {k: v[int(r.integers(len(v)))] for k, v in SCENE.items()})
    out["scene"]["office"] = office
    r = _rng(key, copy, "light", salt)
    out["light"] = ({k: OFFICE[k] for k in LIGHT} if office else {k: v[int(r.integers(len(v)))] for k, v in LIGHT.items()})
    r = _rng(key, copy, "objects", salt)
    objs = {}
    for role, noun in (("pickup", pick), ("receptacle", place)):
        keep = named_attributes(list(guard_texts) + [noun])
        o = dict(name=noun, keep=keep, change=bool(r.random() < obj_change_p))
        if o["change"]:
            o["colour"] = None if keep["colour"] else OBJ_COLOURS[int(r.integers(len(OBJ_COLOURS)))]
            o["material"] = None if keep["material"] else OBJ_MATERIALS[int(r.integers(len(OBJ_MATERIALS)))]
        objs[role] = o
    out["objects"] = objs
    r = _rng(key, copy, "robot", salt)
    out["robot"] = [int(r.integers(n_robot_photos))] if n_robot_photos else []
    r = _rng(key, copy, "compose", salt)
    views = [str(v) for v in r.permutation(list(scene_views))[:3]] if len(scene_views) else []
    out["compose"] = dict(scene_views=views, closeup_scale=float(r.uniform(0.55, 0.8)),
                          closeup_elev_deg=float(r.uniform(50, 75)), closeup_azim_jitter_deg=float(r.uniform(-35, 35)),
                          distractors=1)
    out["seed"] = int(hashlib.sha256(f"{salt}{key}#{copy}#edit".encode()).hexdigest()[:8], 16)
    for axis, val in pin.items():
        if isinstance(val, dict) and isinstance(out.get(axis), dict):
            out[axis].update(val)
        else:
            out[axis] = val
    return out


def object_phrase(o: dict) -> str:
    noun = o["name"]
    if not o.get("change"):
        return f"the {noun} keeps its look"
    bits = [b for b in (o.get("colour"), o.get("material")) if b]
    return f"the {noun} is {' '.join(bits)}" if bits else f"the {noun} keeps its look"


def scene_prompt(v: dict, robot_description: str) -> str:
    s, li, o = v["scene"], v["light"], v["objects"]
    return (f"Turn this simulator rendering of a robot in a room into a real photograph. Keep the camera viewpoint and the "
            f"exact position, size and shape of every object and of the robot arm unchanged. Make every material and the "
            f"lighting look real: {s['surface']} tables and counters, {s['walls']}, {s['floor']}, {s['furniture']}, "
            f"{li['lighting']}. {robot_description} "
            f"{object_phrase(o['pickup']).capitalize()}; {object_phrase(o['receptacle'])}; the other household "
            f"objects get realistic materials. {li['look']}.")


def follow_prompt(v: dict, what: str) -> str:
    """Prompt for a second scene view, edited with the first edited view as a second input image."""
    o = v["objects"]
    return (f"Turn the first image, a simulator rendering ({what}), into a real photograph. Use exactly the same room, "
            f"materials, colours and lighting as the second image, which shows this scene from another camera; "
            f"{object_phrase(o['pickup'])} and {object_phrase(o['receptacle'])}, as in the second image. Keep "
            f"the first image's viewpoint, framing and layout unchanged: every object stays in the same place, with the "
            f"same size and shape.")


def closeup_prompt(v: dict, noun: str, role: str) -> str:
    """Close-ups are edited on their own (with a scene picture as a second input the editor tends to copy the scene
    instead of keeping the close-up), with the same style words; their consistency is checked by colour."""
    s, li, o = v["scene"], v["light"], v["objects"]
    obj = object_phrase(o[role]) if role in o else f"the {noun} gets a realistic material"
    return (f"Turn this simulator close-up into a real photograph of the same objects on a {s['surface']} surface, "
            f"{li['lighting']}. {obj[0].upper() + obj[1:]}; the other objects get realistic materials. Keep the viewpoint, "
            f"framing and layout exactly unchanged: every object stays in the same place, with the same size and shape. "
            f"{li['look']}.")


# ---------------------------------------------------------------------------------------------- consistency checks
def lab_median(img: np.ndarray, mask: np.ndarray):
    import cv2
    if mask.sum() < 1:
        return None
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3)[mask.reshape(-1)].astype(np.float32)
    lab[:, 0] *= 100 / 255.0
    lab[:, 1:] -= 128
    return np.median(lab, 0)


def consistency(closeup: np.ndarray, closeup_mask: np.ndarray, scene_imgs: list, scene_masks: list,
                min_px: int = 150, max_dab: float = 20.0, max_dl: float = 35.0) -> dict:
    """Does an object's close-up show the same appearance as that object in the scene pictures of the same copy?
    Median CIELAB colour of the object's pixels (masks eroded by 1 px) in the close-up vs in every scene picture where
    it covers at least ``min_px`` pixels.  Shading differs between viewpoints, so the test is on chroma (a*, b*: median
    distance <= ``max_dab``) with a loose lightness bound (|dL*| <= ``max_dl``).  No scene picture shows the object:
    passed (nothing to contradict), flagged ``unchecked``."""
    import cv2
    k = np.ones((3, 3), np.uint8)
    c = lab_median(closeup, cv2.erode(closeup_mask.astype(np.uint8), k) > 0)
    dab, dl = [], []
    for im, m in zip(scene_imgs, scene_masks):
        m = cv2.erode(m.astype(np.uint8), k) > 0
        if m.sum() >= min_px and c is not None:
            sl = lab_median(im, m)
            dab.append(float(np.linalg.norm(c[1:] - sl[1:])))
            dl.append(float(c[0] - sl[0]))
    if not dab:
        return dict(passed=True, unchecked=True, delta_ab=None, delta_l=None, n=0)
    a, li = float(np.median(dab)), float(np.median(dl))
    return dict(passed=(a <= max_dab and abs(li) <= max_dl), unchecked=False, delta_ab=round(a, 1),
                delta_l=round(li, 1), n=len(dab))


def surface_chroma(img: np.ndarray, mask: np.ndarray, min_px: int = 500):
    """Median CIELAB (L, a, b) of a support surface (eroded mask), or None when it covers fewer than ``min_px``."""
    import cv2
    m = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return lab_median(img, m) if m.sum() >= min_px else None
