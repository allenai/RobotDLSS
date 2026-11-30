"""Dataset presets: which cameras to render and how MuJoCo bodies become RobotDLSS instance ids.

A preset is a small JSON file (``presets/<name>.json`` or any path)::

    {
      "name": "my-scenes",
      "cameras": ["front", "wrist"],                 # render order; null = every camera with a video in the h5
      "scene_views": ["front"],                      # cameras whose step-0 view may become a scene reference;
                                                     # null = every static camera
      "ids": [                                       # first matching rule wins; matched on the ROOT body name
        {"match": "^robot/", "id": 1, "role": "robot"},
        {"match": "^object_to_move/", "id": 10, "role": "pickup"},
        {"match": "^bowl/", "id": 11, "role": "receptacle"},
        {"match": "^clutter_(\\d+)/", "id": 20, "add_group": 1, "role": "object"},
        {"match": "^table/", "id": 40, "role": "support"}
      ],
      "default_id": 0,                               # every other body: modelled background
      "near_m": 0.005, "far_m": 80.0,                # depth clip planes in metres
      "robot_description": "The robot is ...",       # one sentence for the image-editing prompts
      "robot_photos": "robot_photos/my_robot"        # default --robot-refs folder (optional), relative to the
    }                                                # preset file or to this package; "" = none

Roles: ``robot`` (id 1), ``pickup`` (the object the task moves), ``receptacle`` (where it goes), ``object`` (any other
object), ``support`` (the surface the objects stand on; its colour is kept consistent across the reference pictures),
``background`` (id 0).  Ids follow the RobotDLSS convention: 0 modelled background, 1 robot, 10..254 objects.
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PRESETS = PACKAGE / "presets"
ROLES = ("robot", "pickup", "receptacle", "object", "support", "background")


@dataclasses.dataclass
class IdRule:
    match: str
    id: int
    role: str = "object"
    add_group: int = 0                      # > 0: id + int(that regex group) (numbered bodies)

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"id rule {self.match!r}: role {self.role!r} is not one of {ROLES}")
        self._rx = re.compile(self.match)

    def apply(self, name: str):
        m = self._rx.search(name)
        if not m:
            return None
        rid = int(self.id)
        if self.add_group:
            g = m.group(self.add_group)
            rid += int(g) if g else 0
        return rid


@dataclasses.dataclass
class Preset:
    name: str
    cameras: list | None = None
    scene_views: list | None = None
    ids: list = dataclasses.field(default_factory=list)
    default_id: int = 0
    near_m: float = 0.005
    far_m: float = 80.0
    robot_description: str = "The robot is a real robot arm with its real gripper."
    robot_photos: str = ""
    description: str = ""
    path: str = ""

    def __post_init__(self):
        self.ids = [r if isinstance(r, IdRule) else IdRule(**r) for r in self.ids]

    def id_of(self, root_name: str) -> tuple:
        """(RobotDLSS id, role) of a root body name."""
        for r in self.ids:
            rid = r.apply(root_name)
            if rid is not None:
                if not 0 <= rid <= 254:
                    raise ValueError(f"body {root_name!r}: id {rid} outside 0..254 (rule {r.match!r})")
                return rid, r.role
        return int(self.default_id), "background"

    def robot_photos_dir(self) -> str:
        """The preset's robot photo folder as a path ("" when it has none): relative paths are looked up next to the
        preset file, then in this package (``rerender/robot_photos/...``)."""
        if not self.robot_photos:
            return ""
        p = Path(self.robot_photos)
        cands = [p] if p.is_absolute() else [Path(self.path).resolve().parent / p if self.path else None, PACKAGE / p]
        for c in cands:
            if c is not None and (c / "refs.json").exists():
                return str(c)
        raise FileNotFoundError(f"preset {self.name!r}: robot_photos {self.robot_photos!r} has no refs.json "
                                f"(looked in {[str(c) for c in cands if c is not None]})")


def load_preset(spec: str | None = None) -> Preset:
    """A preset by name (``presets/<name>.json``) or by path; default ``molmospaces``."""
    spec = spec or "molmospaces"
    p = Path(spec)
    if not p.suffix:
        p = PRESETS / f"{spec}.json"
    if not p.exists():
        names = sorted(x.stem for x in PRESETS.glob("*.json"))
        raise FileNotFoundError(f"preset {spec!r} not found (built-in presets: {names}; or give a path to a .json)")
    doc = json.loads(p.read_text())
    known = {f.name for f in dataclasses.fields(Preset)}
    unknown = set(doc) - known
    if unknown:
        raise ValueError(f"{p}: unknown preset keys {sorted(unknown)}")
    return Preset(**doc, path=str(p)) if "path" not in doc else Preset(**doc)
