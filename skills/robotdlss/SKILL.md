---
name: robotdlss
description: Render simulated robot videos into photorealistic, pixel-aligned frames with RobotDLSS using reference photos. Use when the user wants to render, re-render or translate simulator data (MuJoCo, Isaac Sim / Isaac Lab, ManiSkill / SAPIEN, robosuite, MolmoSpaces) to a realistic look, close the visual sim-to-real gap for policy training or evaluation, render frame by frame inside a running simulation or control loop with the smaller distilled models, prepare RobotDLSS inputs (clip folder, depth, instance ids, camera poses, refs.json, reference photos), render long episodes with the long-term memory, re-render a whole MuJoCo dataset (MolmoSpaces layout: h5 + states.npz + model.mjb per episode) into photorealistic videos and a new split, set up a new real workspace or deployment scene from phone or robot-camera photos (reference photos, masks, camera calibration), or debug a RobotDLSS render that looks wrong. Also use when the user mentions RobotDLSS, the `robotdlss` package or command, or the RobotDLSS-MolmoSpaces dataset.
---

# RobotDLSS

RobotDLSS takes one simulated episode (1 to 5 cameras: RGB, optional depth, instance ids, camera poses) and 1 to 8
reference photos of the target scene, robot and objects. It returns photorealistic frames that keep the simulated
layout. Package `robotdlss`; command `robotdlss` (same as `python -m robotdlss`).

Docs are in the RobotDLSS repository under `docs/` (index: `docs/llms.txt`). Read the page named in each step when
you need detail. Install and the example clip (`examples/lab_clip`, downloaded from the model repository):
`docs/quickstart.md`. Example scenes to copy (bimanual with moving wrist cameras, humanoid, deformable rope; each
with its references and the reasons for them): `docs/examples.md`. Do not invent functions or flags: the whole API is in `docs/python-api.md` and `docs/cli.md`.

## Rules

- The repositories are public: no Hugging Face login is needed. Never ask the user for a token; if they want one (for
  higher download limits), they run `hf auth login` in their own terminal.
- GPU work needs one NVIDIA GPU with 17 GiB or more free (a 24 GB card or larger; the distilled models need about 3 GiB). `robotdlss check` and all export work need no GPU.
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
- `K` + `c2w` (optional) give a photo a measured camera: `K` in the photo's pixels, `c2w` camera-to-world in the
  clip's world frame and axis convention. Only from a verified calibration; `camera_of` takes precedence.
  Detail: `docs/references.md`.
- References must agree with each other (lighting, table colour, scene state).

**New real workspace** (the user photographs a new deployment scene with a phone and the robot's cameras): follow
`docs/new-scene.md`. In short:

- A few photos are enough to start: the empty workspace (from a robot camera if possible), the robot, the most
  important object. 4 to 8 for renders you keep; more viewpoints help but cost labelling and render time.
- Re-save phone photos upright (EXIF orientation) before labelling.
- Labels are optional. If you make them (promptable segmentation such as SAM 2, one box per instance), use the ids of
  the simulated segmentation, show the user the overlays, and leave unclear instances unlabelled: a wrong id is worse
  than none.
- Camera calibration is optional, and one camera is enough. It places the simulated camera; the photo from that
  calibrated static camera then becomes its aligned frame (`camera_of`) after the outline check passes. Another photo
  with known intrinsics and pose (a wrist-camera photo with a pose from forward kinematics) can carry `K` (its pixels)
  and `c2w` (the clip's world frame and convention) in `refs.json`. Photos of uncalibrated cameras are `overview`;
  never guess `K` or `c2w`.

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

Long episodes: once a short clip looks right, render the **whole episode in one call**. Each camera keeps a
long-term memory of its own earlier output frames (on by default; `--no-memory` / `memory=False` turns it off), and
the memory lives for one call. Splitting an episode into several calls loses it at every cut. Use
`--reanchor-every-s N` only when a camera moves to a different part of the scene. Detail: `docs/tips.md#long-clips`.

Inside a running simulation or control loop (closed-loop policy evaluation, interactive tools), use a distilled
model: `distilled-l`, `distilled-m` or `distilled-s` (large, medium, small: faster and less detailed than the full
model, the smaller the faster; one camera at a time; depth and camera poses required every frame). Detail:
`docs/distilled.md`.

```python
model = RobotDLSS.from_pretrained(variant="distilled-l")
stream = model.open_stream(references="my_refs", focal=focal, name="front", convention="opengl")
frame = stream.step(rgb, depth, ids, c2w, time=t)        # call once per simulation step, first frame first
```

Command line: `robotdlss render my_clip --out out/distilled --variant distilled-l`. Use the full model for datasets and
anything where quality matters more than speed.

### 6. Verify

- Compare input and output frames side by side: same layout, appearance from the references.
- Read `render_info.json`: `refs_used`, `aligned` (your `camera_of` photos; none in `refs_without_their_camera`), `infill_share`
  (0 unless the simulator leaves background unmodelled).
- Watch a static region of the video for flicker and compare the first and last frame for drift. In a long episode,
  find a place the camera sees twice and compare the two moments. `render_info.json` `memory` lists the frames each
  camera kept in its memory.
- Tell the user what you assumed and which reference would improve the result.

## Re-render a whole MuJoCo dataset

Use this when the user has a dataset in the MolmoSpaces layout (a split folder with `split-manifest.json`, `train/`,
`val/`; per episode `trajectories_*.h5`, the recorded mp4s, `extras/seed_*/{states.npz, model.mjb(.gz),
result.json}`) and wants all of it re-rendered. The workflow is `python -m rerender` in the folder `rerender/` of
the repository. Detail: `docs/rerender.md`.

1. **Install** the extras and the MuJoCo version that wrote the models (from any episode's `result.json`,
   `mujoco_version`): `pip install -e ".[video,rerender]"` and `pip install "mujoco==<version>"`. Set
   `MUJOCO_GL=egl`.
2. **Check one episode** (no GPU needed): `python -m rerender check --split $SPLIT --out $OUT/_check`. Fix every
   entry of `problems`. `alignment` must show about 30 dB or more and an edge recall of 0.97 or more for every
   camera; open `check.jpg` and confirm the robot (white-grey) and the objects (coloured) in the id picture. If the
   bodies are named differently from the `molmospaces` preset, copy `rerender/presets/molmospaces.json`, adapt
   `cameras` and the `ids` rules, and pass `--preset`.
3. **Robot photos**: the `molmospaces` preset uses the shipped photos of a real Franka arm with a Robotiq 2F-85
   gripper (`rerender/robot_photos/franka_robotiq/`). If the user's robot looks different, ask once for two to four
   photos of their real arm and gripper with masks, as a reference folder (`refs.json` entries with
   `"kind": "crop"`, `"mask"`, `"iid": 1`), passed with `--robot-refs DIR`. `--robot-refs none` cuts the robot from
   an edited frame instead; say that real photos give a more faithful robot.
4. **Preview references**: `python -m rerender run --split $SPLIT --out $OUT --copies 0,1 --gpus 0
   --max-episodes 4 --refs-only [--robot-refs DIR]`. Look at `$OUT/_side/copy*/<key>/` (three scene frames, three
   object close-ups, one robot picture per copy).
5. **Smoke test** on one GPU: the same command without `--refs-only`, with `--refs-from $OUT/_side`. Then
   `python -m rerender compare --out $OUT --page $OUT/_compare --copies 0,1` and look at the videos: same layout as
   the recording, the copy's look, no flicker, objects keep their identity.
6. **Tell the user the cost before the full run**: padded frames (each episode rounded up to a multiple of 64) x
   cameras x copies x about 75 ms on an H100 (rendering about 50 ms plus input preparation; 5 cameras rendered
   together), plus 2 to 4 s per episode and copy for references. For scale: 2.0 M frames x 5 cameras x 2 copies took
   about 430 H100-hours. Use 80 GB GPUs (peak about 45 GiB per worker).
7. **Full run**: `python -m rerender run ... --gpus all`; on several machines one `run` per machine with
   `--worker-offset` and `--n-workers` (or one `worker` per GPU). Progress: `python -m rerender status --out $OUT`;
   stop: `touch $OUT/_control/STOP`; resume: run the same command again.
8. **New split**: `python -m rerender split --out $OUT --split $SPLIT --out-base <dir> --copies 0,1`. Report the
   `missing` counts and the frame check to the user.

Rules for this workflow:

- Never write into the source dataset; `--out` must be a new folder.
- Do not trust camera field names: `check` reports the convention it found for every camera (`pose_field`).
- Keep `--copies`, the preset and the robot-photo folder the same for every machine of one run.
- Failed episodes are in `$OUT/_failed/<key>.json` with the traceback; rerun them with `--episodes k1,k2` after
  fixing the cause (delete their `_failed` files first).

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
| look jumps at points of a long episode | the episode was split into several render calls; render it in one call (the memory lives for one call) |
| `the distilled models need depth and cam_to_world` | a distilled variant without depth or poses; use the full model, or export both |
| distilled frames softer than the full model's | expected; use `distilled-l`, or the full model where quality matters |

## Limits

The model follows the simulated geometry and copies the references. It does not add objects or fix wrong
references. The full model renders whole clips; frame by frame in a control loop needs a distilled variant
(`open_stream`). Text, transparent and deformable objects are weak points.
Speed on one H100 at 448 x 256 with `fast`: about 12 FPS through `render()` for streamed video, plus CPU time for
input preparation. Distilled models at 512 x 512 on one L40S: about 44, 69 and 131 frames per second
(`distilled-l`, `-m`, `-s`); `distilled-s` flickers more on some clips.
