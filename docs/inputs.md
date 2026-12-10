# Inputs: the clip folder and the `View` fields

After this page you can export one simulated episode from your simulator in the format RobotDLSS reads, and verify it.

One *clip* is one episode: 1 to 5 cameras with the same number of frames, plus one set of reference photos
([references.md](https://allenai.github.io/RobotDLSS/docs/references.md)). Give it either as a folder on disk or as `robotdlss.View` objects in Python.
Both carry the same fields.

## What each camera provides

| field | shape, dtype, unit | required | rule |
|---|---|---|---|
| `rgb` | `(T, H, W, 3)` uint8 | yes | the simulator's colour render; any renderer, any look |
| `depth` | `(T, H, W)` float, metres | recommended | planar depth: distance along the optical axis (z), not along the ray; `0`, `inf` or `nan` = no hit |
| `ids` | `(T, H, W)` uint8 | recommended | instance ids, see [Instance ids](#instance-ids) |
| `normal` | `(T, H, W, 3)` float, unit vectors | no | camera-space surface normals in the clip's axis convention; computed from `depth` when missing; ignored without `depth` |
| `focal` | float, pixels | recommended | focal length in pixels of the given `W x H` image; without it a 60 degree horizontal field of view is assumed |
| `cam_to_world` | `(4, 4)` or `(T, 4, 4)` float | recommended | camera-to-world matrix, translation in metres; see [Cameras](#cameras). Leaving it out is supported ([Without camera poses](#without-camera-poses)) |
| `static` | bool | yes | `True` when the camera does not move during the clip |
| `name` | str | yes | unique camera name; references point to it with `camera_of` |

Camera model: ideal pinhole, square pixels (`fx = fy = focal`), principal point at the image centre, no distortion.
There is no `cx`, `cy` or `fy` input. If your camera differs, crop or resample the images (and depth and ids, with
nearest-neighbour sampling) to a centred pinhole first.

All frames of one camera have the same size. Different cameras may have different sizes and aspect ratios.

## The clip folder

```text
my_clip/
  clip.json
  cameras/<name>/rgb/000000.png, 000001.png, ...     (or cameras/<name>/rgb.mp4)
  cameras/<name>/depth.npz        key "depth"   (T, H, W) float16 / float32, metres        [optional]
  cameras/<name>/ids.npz          key "ids"     (T, H, W) uint8                            [optional]
  cameras/<name>/normal.npz       key "normal"  (T, H, W, 3) float16 / float32             [optional]
  cameras/<name>/cam_to_world.npy (4, 4) or (T, 4, 4)                                      [optional]
  refs/refs.json + the reference photos, masks and id maps
```

`clip.json`:

```json
{
  "format": "robotdlss-clip-v1",
  "fps": 15.0,
  "convention": "opengl",
  "cameras": [
    {"name": "front", "static": true, "focal": 611.2},
    {"name": "wrist", "static": false, "focal": 462.0}
  ]
}
```

| key | meaning |
|---|---|
| `format` | must be exactly `"robotdlss-clip-v1"` |
| `fps` | frame rate of the stored frames, in Hz (default 10 when missing) |
| `convention` | `"opencv"` (default) or `"opengl"`: the axis convention of every `cam_to_world.npy` and `normal.npz` of this clip |
| `cameras` | list, in render order; each entry has `name`, `static` (default false) and `focal` (pixels; may be null) |
| `times` | optional list of `T` frame times in seconds (default: frame index / `fps`); use it for uneven frame spacing |

Rules of the loader:

- RGB frames are read from `rgb/` in sorted file-name order (`.png`, `.jpg`, `.jpeg`). Zero-pad the numbers.
  When `rgb/` is absent, `rgb.mp4` is read. Prefer PNG: video compression changes the input.
- The first camera in `clip.json` defines `T`. Every other camera must have the same number of frames.
- `.npz` arrays are read from the named key and cut to the first `T` frames.
- Write `depth.npz` as float32. float16 has a resolution of about 2 mm at 3 m.

Write the folder with `robotdlss.save_clip` rather than by hand:

```python
from robotdlss import View, save_clip

views = [
    View(rgb=rgb_front, depth=depth_front, ids=ids_front, focal=611.2, cam_to_world=c2w_front, static=True, name="front"),
    View(rgb=rgb_wrist, depth=depth_wrist, ids=ids_wrist, focal=462.0, cam_to_world=c2w_wrist, static=False, name="wrist"),
]
save_clip("my_clip", views, fps=15, convention="opengl", refs_from="my_refs")   # refs_from: folder with refs.json
```

`save_clip` raises `ValueError` when `ids` holds values outside `0..255`: map the simulator's ids to the table below
first. For uneven frame spacing pass `times=<seconds per frame>`; it is stored in `clip.json`.

## Instance ids

| id | meaning |
|---|---|
| `0` | modelled background: table, walls, floor, fixed furniture |
| `1` | the robot: every link, gripper included; all robots share id 1 |
| `2`..`9` | reserved; do not use |
| `10`..`254` | objects: one id per object, constant over the clip |
| `255` | unknown: pixels the simulator does not model, or that you cannot label |

The ids connect the simulated frames to the references: object 10 in `ids` takes its appearance from the reference
photos labelled 10. Use the same number in both places.

Without `ids`, references are matched by image content only. That works for simple scenes and fails when two objects
look alike in the simulator.

### In-fill

A pixel with invalid depth (`0`, `inf`, `nan`) and id `255` is an in-fill pixel: the model paints it from the
references instead of translating the simulated colour. Use this for background that the simulator does not model.

- It needs a reference that shows that background, best a photo taken from the same static camera
  ([references.md](https://allenai.github.io/RobotDLSS/docs/references.md#the-aligned-frame-camera_of)).
- Paint in-fill pixels flat mid-grey `(128, 128, 128)` in `rgb`. This is the form the model saw most often.
- In-fill applies only to views that have `depth`. A view without depth is never marked as in-fill, because
  nothing tells modelled from unmodelled pixels.
- `infill=False` (command line: `--no-infill`) turns in-fill off for the whole call.
- `render_info.json` reports the in-fill share per camera as `infill_share`.

## Cameras

`cam_to_world` maps camera coordinates to world coordinates: `X_world = R @ X_cam + t`, with `R` the upper-left 3 x 3
block and `t` the last column, in metres. The axis convention is declared once per clip:

| `convention` | camera axes | typical source |
|---|---|---|
| `"opencv"` (default) | +x right, +y down, +z forward (into the scene) | OpenCV, ROS optical frames, COLMAP |
| `"opengl"` | +x right, +y up, the camera looks along -z | MuJoCo `cam_xpos` / `cam_xmat`, OpenGL, Blender, USD |

The package converts internally. The same convention applies to the `c2w` of reference photos with a measured camera
([references.md](https://allenai.github.io/RobotDLSS/docs/references.md#photos-with-a-known-camera-k-c2w)). The world frame is arbitrary: only the relative poses between the cameras, and over
time, matter. Consequences:

- Several cameras: all poses must be in the same world frame.
- A moving camera needs one pose per frame, `(T, 4, 4)`.
- Unknown poses: leave `cam_to_world` out. Never pass a guessed pose.

### Without camera poses

Rendering without `cam_to_world` is supported. It is a weaker mode:

| camera | what it still has | what is lost |
|---|---|---|
| static, no pose | its intrinsics (`focal`) and its aligned frame: a `camera_of` photo is still used | ray geometry between this camera and the other cameras, and between this camera and references of other viewpoints; matching falls back to image content and instance ids |
| moving, no pose | nothing camera-related | the same, plus the camera's own motion; it cannot have an aligned frame in any case |

Depth, ids and the aligned frame matter more than poses. A single static camera with depth, ids and an aligned
frame loses little. Several cameras without poses agree less with each other on colours and textures.

**A wrong convention does not raise an error.** The picture still renders; consistency between cameras and the use of
reference photos with cameras get weaker. Always run the check below.

### Verify the camera

Project a world point whose position you know (an object's centre, the robot base) into frame 0 and compare with the
image and the depth. This one test covers the axis convention, the focal length, the depth unit and planar versus
ray depth.

```python
import numpy as np

def project(p_world, cam_to_world, focal, W, H, convention):
    """World point (3,) -> pixel column u, pixel row v, planar depth z in metres."""
    x, y, z = (np.linalg.inv(cam_to_world) @ np.append(p_world, 1.0))[:3]
    if convention == "opengl":          # +y up, looking along -z  ->  +y down, +z forward
        y, z = -y, -z
    return focal * x / z + (W - 1) / 2, focal * y / z + (H - 1) / 2, z

u, v, z = project(object_position_world, c2w[0], focal, W, H, convention="opengl")
print(u, v, z, depth[0, int(round(v)), int(round(u))], ids[0, int(round(v)), int(round(u))])
```

Pass when: `z > 0`; `(u, v)` lies inside the image and on the object in `rgb[0]`; `ids` at that pixel is the object's
id; `depth` at that pixel is smaller than `z` by less than the object's size (the surface is in front of the centre).
Repeat with a point far from the image centre: planar and ray depth differ most there.

Quick sanity checks without a known point:

- Forward axis: `forward = c2w[:3, 2]` for `"opencv"`, `-c2w[:3, 2]` for `"opengl"`. The vector from the camera
  position `c2w[:3, 3]` to the scene centre must have a positive dot product with `forward`.
- Up axis: for an upright camera, `-c2w[:3, 1]` (`"opencv"`) or `c2w[:3, 1]` (`"opengl"`) has a positive dot
  product with the world's up direction.
- Two cameras: unproject both depth maps to world points; the table plane must coincide.

If your depth is ray distance `d` (distance from the camera centre), convert it:

```python
v, u = np.mgrid[0:H, 0:W]
xn, yn = (u - (W - 1) / 2) / focal, (v - (H - 1) / 2) / focal
depth = d / np.sqrt(1.0 + xn**2 + yn**2)
```

## Output size

The output is not the input size. Each camera is rendered at `short_side` (default 256) times its own aspect ratio,
both sides multiples of 16: `long = round(short_side * long_in / short_in / 16) * 16`.

| input `W x H` | `short_side=256` | `short_side=384` | `short_side=512` |
|---|---|---|---|
| 1280 x 720, 640 x 360 | 448 x 256 | 688 x 384 | 912 x 512 |
| 640 x 480 | 336 x 256 | 512 x 384 | 688 x 512 |
| 512 x 512 | 256 x 256 | 384 x 384 | 512 x 512 |

The input is centre-cropped to the output aspect (a few pixels at most) and area-resampled. To overlay input and
output, resample the input the same way ([tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#judge-the-output-quickly)). Render the simulator at the
output size or larger; a larger render is fine.

## Export recipes

The recipes show one frame of one camera. Stack frames to `(T, ...)` arrays, build one `View` per camera and call
`save_clip`. Lines marked *verify* depend on the simulator version: print shapes, dtypes and value ranges once.

### MuJoCo

Complete script: [`examples/export_mujoco.py`](https://github.com/allenai/RobotDLSS/blob/main/examples/export_mujoco.py). Convention: `"opengl"`.

```python
import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
H, W = 360, 640
model.vis.global_.offheight = max(model.vis.global_.offheight, H)   # offscreen buffer must fit the image
model.vis.global_.offwidth = max(model.vis.global_.offwidth, W)
renderer = mujoco.Renderer(model, height=H, width=W)
cam = "front"
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)

data.qpos[:] = qpos_t
mujoco.mj_forward(model, data)

renderer.update_scene(data, camera=cam)
rgb = renderer.render().copy()                        # (H, W, 3) uint8

renderer.enable_depth_rendering()
renderer.update_scene(data, camera=cam)
depth = renderer.render().copy()                      # (H, W) float32, metres along the optical axis
renderer.disable_depth_rendering()

renderer.enable_segmentation_rendering()
renderer.update_scene(data, camera=cam)
seg = renderer.render().copy()                        # (H, W, 2) int32: [..., 0] object id, [..., 1] object type
renderer.disable_segmentation_rendering()

is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
geom = np.where(is_geom, seg[..., 0], 0)
ids = np.where(is_geom, geom_to_id[geom], 255).astype(np.uint8)   # geom_to_id: (ngeom,) uint8, built once (below)
depth[seg[..., 0] < 0] = 0.0                          # nothing rendered at this pixel: no hit

c2w = np.eye(4)
c2w[:3, :3] = data.cam_xmat[cam_id].reshape(3, 3)     # camera axes in the world: +x right, +y up, looks along -z
c2w[:3, 3] = data.cam_xpos[cam_id]
focal = 0.5 * H / np.tan(0.5 * np.radians(model.cam_fovy[cam_id]))   # fovy is the vertical field of view, degrees
```

Segmentation ids to RobotDLSS ids: MuJoCo labels geoms. Map each geom to its body, walk up the body tree until you
reach a body you named, and assign that id.

```python
ROBOT_BODIES = ["link0"]                 # root body of the robot: its whole subtree becomes id 1
OBJECT_BODIES = {"mug": 10, "bowl": 11}  # body name -> id; the body's whole subtree gets the id

body_to_id = np.zeros(model.nbody, np.uint8)          # default 0: modelled background
named = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n): 1 for n in ROBOT_BODIES}
named.update({mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n): i for n, i in OBJECT_BODIES.items()})
for b in range(model.nbody):
    p = b
    while p != 0 and p not in named:
        p = model.body_parentid[p]
    body_to_id[b] = named.get(p, 0)
geom_to_id = body_to_id[model.geom_bodyid]
```

Notes:

- With `enable_depth_rendering()`, `mujoco.Renderer` returns linear depth in metres along the optical axis. No
  conversion is needed. Pixels where nothing was hit come back at the far-plane distance
  (`model.vis.map.zfar * model.stat.extent`); set them to 0 as shown.
- If you read the raw OpenGL depth buffer yourself (`mjr_readPixels`), you must linearise it with the near and far
  planes `model.vis.map.znear * model.stat.extent` and `model.vis.map.zfar * model.stat.extent`. The mapping depends
  on the MuJoCo version (recent versions use a reversed depth buffer). *Verify*: copy the conversion from
  `mujoco/renderer.py` of your installed version instead of writing your own.
- `cam_fovy` gives the focal length only for cameras defined by `fovy`. For cameras defined with explicit intrinsics
  or a shifted principal point (`cam_intrinsic`, `cam_sensorsize`), *verify* the focal length and resample to a
  centred pinhole when the principal point is off-centre.
- Headless machines: set `MUJOCO_GL=egl` before `import mujoco`.
- A camera is static when its pose is the same in every frame. Compare the poses; do not guess from the name.
- robosuite, dm_control, MolmoSpaces and other MuJoCo-based simulators: get the `MjModel` and `MjData` and use this
  recipe. Their own render wrappers may return vertically flipped images or a normalised depth buffer. *Verify*
  before using them.

### Isaac Lab and Omniverse Replicator

Convention: `"opencv"` with `quat_w_ros`, or `"opengl"` with `quat_w_opengl`. Not `quat_w_world`.

```python
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg            # older releases: omni.isaac.lab.sensors

camera_cfg = CameraCfg(
    prim_path="{ENV_REGEX_NS}/front_cam",
    width=640, height=360,
    data_types=["rgb", "distance_to_image_plane", "instance_id_segmentation_fast"],
    colorize_instance_id_segmentation=False,      # integer ids, not colours
    spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955),
)

# after a simulation step, for environment index e:
out = camera.data.output
rgb = out["rgb"][e, ..., :3].cpu().numpy()                          # (H, W, 3) uint8
depth = out["distance_to_image_plane"][e, ..., 0].cpu().numpy()     # (H, W) float32 metres, planar; inf = no hit
seg = out["instance_id_segmentation_fast"][e, ..., 0].cpu().numpy() # (H, W) integer ids of this render
K = camera.data.intrinsic_matrices[e].cpu().numpy()                 # (3, 3) pixels
pos = camera.data.pos_w[e].cpu().numpy()                            # (3,) metres
quat = camera.data.quat_w_ros[e].cpu().numpy()                      # (4,) as (w, x, y, z), OpenCV axes

def quat_to_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

c2w = np.eye(4)
c2w[:3, :3] = quat_to_matrix(quat)
c2w[:3, 3] = pos
focal = float(K[0, 0])
```

Notes:

- Use `distance_to_image_plane`. `distance_to_camera` is ray distance; convert it with the formula above or do not
  use it.
- The segmentation ids are not stable names. The mapping from id to prim path is in the camera's info dictionary
  (`camera.data.info`, entry `"idToLabels"` of the segmentation data type). *Verify* its exact structure by printing
  it: it differs between `Camera` and `TiledCamera` and between releases. Build the RobotDLSS ids from the prim
  paths: everything under the robot prim is `1`, each object prim gets its own id from 10, the rest is `0`.
  Rebuild the mapping whenever the id table changes.
- Check `K`: `K[0, 0]` and `K[1, 1]` must agree and `K[0, 2]`, `K[1, 2]` must be the image centre. Otherwise
  resample.
- Isaac Lab works in metres. For a stage with another unit (`metersPerUnit` not 1), scale depth and translations.
- Replicator annotators directly: use `distance_to_image_plane` and `instance_id_segmentation`, and take the pose
  from the `camera_params` annotator. USD matrices use the row-vector layout and the USD camera looks along -z with
  +y up: transpose the matrix, invert it if it is world-to-camera (`cameraViewTransform`), and use `"opengl"`.
  *Verify* with the projection test.

### ManiSkill and SAPIEN

Convention: `"opengl"` with `cam2world_gl`.

```python
import gymnasium as gym
import mani_skill.envs

env = gym.make("PickCube-v1", obs_mode="rgb+depth+segmentation", num_envs=1)
obs, _ = env.reset(seed=0)

cam = obs["sensor_data"]["base_camera"]
par = obs["sensor_param"]["base_camera"]
rgb = cam["rgb"][0].cpu().numpy()                          # (H, W, 3) uint8
depth = cam["depth"][0, ..., 0].cpu().numpy() / 1000.0     # int16 millimetres -> metres; 0 = no hit
seg = cam["segmentation"][0, ..., 0].cpu().numpy()         # (H, W) int16: one id per actor / link
c2w = par["cam2world_gl"][0].cpu().numpy()                 # (4, 4) camera-to-world, OpenGL axes
K = par["intrinsic_cv"][0].cpu().numpy()                   # (3, 3) pixels
focal = float(K[0, 0])

# segmentation ids -> RobotDLSS ids
id_map = env.unwrapped.segmentation_id_map                 # {segmentation id: Actor or Link}; 0 is the background
lut = np.zeros(int(max(id_map)) + 1, np.uint8)             # default 0: modelled background
for seg_id, obj in id_map.items():
    lut[seg_id] = my_id_for(obj)                           # yours: robot links -> 1, objects -> 10.., ground / table -> 0
ids = lut[seg]
```

Notes:

- `depth` is int16 millimetres along the optical axis in the default observation mode. Dividing by 1000 is the step
  most often forgotten. *Verify* the dtype in your version.
- `extrinsic_cv` is world-to-camera with OpenCV axes, `(3, 4)`. If you prefer it: append the row `[0, 0, 0, 1]`,
  invert, and use `"opencv"`. Do not mix it with `cam2world_gl`.
- Decide robot versus object from the objects in `segmentation_id_map` (`obj.name`, and whether it is a link of the
  robot articulation). *Verify* by printing the map once.
- SAPIEN directly: `camera.get_picture("Position")` returns camera-space points with OpenGL axes, so
  `depth = -position[..., 2]`; `camera.get_picture("Segmentation")` holds the per-actor id in channel 1;
  `camera.get_model_matrix()` is camera-to-world with OpenGL axes. *Verify* each with the projection test.

## Symptoms and causes

| symptom | likely cause |
|---|---|
| `check` prints `depth range ... does not look like metres` | depth in millimetres, or a raw depth buffer in `0..1` |
| output geometry is right at the image centre and warped near the borders | ray distance instead of planar depth |
| an object has the wrong colour or the look of another object | its id differs between `ids` and the references, or two objects share an id |
| an object is plausible but generic | no reference shows it; add a close-up with its id |
| the robot looks like the simulator's robot or like plastic | no reference with robot pixels labelled 1 |
| large regions are repainted and ignore the simulated colours | those pixels have invalid depth and id 255 and are in-filled; check `infill_share` in `render_info.json`, fix depth and ids, or pass `--no-infill` |
| the background stays grey or looks smeared | in-fill pixels, but no reference shows that background |
| cameras of one episode disagree about colours | wrong axis convention or poses in different world frames; run the projection test |
| the picture is upside down or mirrored | image flipped by the simulator's render wrapper |
| frames are in the wrong order | frame file names not zero-padded |
| `check` prints `ids [...] are reserved` | ids 2..9 used for objects; start objects at 10 |
| colours shift along the video | too few references, or a long clip; see [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#long-clips) |
| the output is 448 x 256 although the input is 1280 x 720 | expected; set `short_side` for a larger output |

## Related pages

- Reference photos and `refs.json`: [references.md](https://allenai.github.io/RobotDLSS/docs/references.md)
- Validation command: [cli.md](https://allenai.github.io/RobotDLSS/docs/cli.md#robotdlss-check)
- `View`, `save_clip`, `load_clip`: [python-api.md](https://allenai.github.io/RobotDLSS/docs/python-api.md)
