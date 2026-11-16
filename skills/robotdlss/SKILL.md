---
name: robotdlss
description: Render simulated robot videos into photorealistic, pixel-aligned frames with RobotDLSS using reference photos. Use when the user wants to render, re-render or translate simulator data (MuJoCo, Isaac Sim / Isaac Lab, ManiSkill / SAPIEN, robosuite, MolmoSpaces) to a realistic look, close the visual sim-to-real gap for policy training or evaluation, prepare RobotDLSS inputs (clip folder, depth, instance ids, camera poses, refs.json, reference photos), or debug a RobotDLSS render that looks wrong. Also use when the user mentions RobotDLSS, the `robotdlss` package or command, or the RobotDLSS-MolmoSpaces dataset.
---

# RobotDLSS

RobotDLSS takes one simulated episode (1 to 3 cameras: RGB, optional depth, instance ids, camera poses) and 1 to 8
reference photos of the target scene, robot and objects. It returns photorealistic frames that keep the simulated
layout. Package `robotdlss`; command `robotdlss` (same as `python -m robotdlss`).

Docs are in the RobotDLSS repository under `docs/` (index: `docs/llms.txt`). Read the page named in each step when
you need detail. Install and the example clip (`examples/lab_clip`, downloaded from the model repository):
`docs/quickstart.md`. Do not invent functions or flags: the whole API is in `docs/python-api.md` and `docs/cli.md`.

## Rules

- Never ask the user for a Hugging Face token. They run `hf auth login` in their own terminal.
- GPU work needs one NVIDIA GPU with 17 GiB or more free (a 24 GB card or larger). `robotdlss check` and all export work need no GPU.
- Use `--speed balanced` for tests. Use `fast` only in a long-lived process with a fixed layout.
- Look at pictures. `check.jpg` and the first rendered frames catch errors that no message reports.

## Workflow

### 1. Decide the inputs

Read the user's simulator code. Per camera and frame you need:

| field | format | note |
|---|---|---|
| `rgb` | `(T, H, W, 3)` uint8 | required |
| `depth` | `(T, H, W)` float, metres, planar z | not ray distance; 0 / inf / nan = no hit |
| `ids` | `(T, H, W)` uint8 | 0 background, 1 robot, 10..254 objects, 255 unknown; 2..9 reserved |
| `focal` | pixels of the `W x H` image | square pixels, centred principal point |
| `cam_to_world` | `(4, 4)` or `(T, 4, 4)`, metres | `"opencv"` or `"opengl"` axes, declared per clip |
| `static` | bool | True when the camera does not move |

Depth, ids and poses are optional but each improves the result (no poses: leave `cam_to_world` out, never guess).
All cameras of one episode go into one clip. Detail: `docs/inputs.md`.

### 2. Export one short episode

Start with 30 to 100 frames. Build one `robotdlss.View` per camera and write a clip folder:

```python
from robotdlss import View, save_clip
views = [View(rgb=rgb, depth=depth, ids=ids, focal=focal, cam_to_world=c2w, static=True, name="front")]
save_clip("my_clip", views, fps=15, convention="opengl", refs_from="my_refs")
```

Simulator notes (recipes in `docs/inputs.md`, MuJoCo script in `examples/export_mujoco.py`):

- MuJoCo: `mujoco.Renderer` depth is already metres along the optical axis; segmentation gives geom ids, map geom
  to body to your ids; `cam_xpos` / `cam_xmat` with `convention="opengl"`; `focal = 0.5 * H / tan(fovy / 2)`.
- Isaac Lab: `distance_to_image_plane` (not `distance_to_camera`); `pos_w` + `quat_w_ros` with `"opencv"`.
- ManiSkill: depth is int16 millimetres, divide by 1000; `cam2world_gl` with `"opengl"`.

### 3. Prepare the references

Folder `my_clip/refs/` with photos, masks, id maps and `refs.json`. Ask the user once for real photos: the empty
workspace from each static camera, one close-up per object, one or two close-ups of the robot. Without real photos,
generate references from the first simulated frame with an image-editing model (`docs/references.md`).

```json
{"refs": [
  {"file": "front_empty.jpg", "kind": "frame", "iid_map": "front_empty_iid.png", "camera_of": "front"},
  {"file": "mug.jpg", "kind": "crop", "mask": "mug_mask.png", "iid": 10},
  {"file": "robot_arm.jpg", "kind": "crop", "mask": "robot_arm_mask.png", "iid": 1},
  {"file": "phone_wide.jpg", "kind": "overview", "iid_map": "phone_wide_iid.png"}
]}
```

- Kinds: `frame`, `overview` (whole pictures, with `iid_map`), `crop`, `isolated` (one instance, with `mask` + `iid`).
- At most 8 are used, in order: same-camera frames, then overviews, then close-ups. Aim for 4 to 8.
- Ids in the labels are the ids of the simulated frames.
- `camera_of` marks a photo pixel-aligned with a static clip camera. It is the most valuable reference. It must not
  be a frame of the clip and should show the empty workspace.
- References must agree with each other (lighting, table colour, scene state).

### 4. Check

```bash
robotdlss check my_clip
```

Fix every `PROBLEM` (it also catches a `camera_of` on a moving camera or with another aspect ratio). Read every
`note`. Open `my_clip/check.jpg`: outlines must sit on the robot and objects, and
the same object must have the same number in the simulated frame and in the references. Message list:
`docs/cli.md`.

Verify the camera convention yourself; no check reports it. Project a known world point into frame 0:

```python
x, y, z = (np.linalg.inv(c2w) @ np.append(p_world, 1.0))[:3]
if convention == "opengl":
    y, z = -y, -z
u, v = focal * x / z + (W - 1) / 2, focal * y / z + (H - 1) / 2
```

Pass: `z > 0`, `(u, v)` is on the object in the RGB, and `depth[0, v, u]` is slightly smaller than `z`.

### 5. Render

```bash
robotdlss render my_clip --out out/test --speed balanced --max-frames 16 --png    # look at the PNGs first
robotdlss render my_clip --out out/my_clip --speed balanced
```

Python, for batches (load once, loop over clips):

```python
from robotdlss import RobotDLSS
model = RobotDLSS.from_pretrained(speed="fast")
for clip_dir in clip_dirs:
    res, info = model.render_clip(clip_dir, f"out/{name_of(clip_dir)}", short_side=256)
```

With `fast`, keep resolution, number of cameras and number and order of references the same for every clip of a
process; clips are padded to multiples of 64 frames automatically. Detail: `docs/tips.md`.

### 6. Verify

- Compare input and output frames side by side: same layout, appearance from the references.
- Read `render_info.json`: `refs_used`, `aligned` (your `camera_of` photos; none in `refs_without_their_camera`), `infill_share`
  (0 unless the simulator leaves background unmodelled).
- Watch a static region of the video for flicker and compare the first and last frame for drift.
- Tell the user what you assumed and which reference would improve the result.

## Common mistakes

| symptom | cause |
|---|---|
| object looks like another object | ids differ between frames and references, or two objects share an id |
| object or robot looks generic or simulated | no reference labelled with its id (robot = 1) |
| `depth range ... does not look like metres` | millimetres or a raw depth buffer |
| geometry warped near image borders | ray distance instead of planar depth |
| cameras disagree on colours, no error | wrong `convention` or poses in different world frames |
| regions repainted, simulated colours ignored | in-fill pixels (depth invalid and id 255); check `infill_share`, or `--no-infill` |
| grey or smeared background | in-fill pixels without a reference that shows the background |
| first clip takes minutes | `fast` compiles; use `balanced` for tests |
| every clip takes minutes | layout changes between clips with `fast` |
| output smaller than input | expected: `short_side` 256 by default; use 384 or 512 |
| flicker | `--per-frame` / `temporal=False`, or conflicting references |

## Limits

The model follows the simulated geometry and copies the references. It does not add objects, fix wrong references
or render frame by frame in a control loop (clips only). Text, transparent and deformable objects are weak points.
Speed on one H100 at 448 x 256 with `fast`: about 13 FPS through `render()` (14.5 FPS of model computation), plus
CPU time for input preparation.
