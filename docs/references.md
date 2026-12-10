# Reference photos

After this page you can take, label and list the reference photos of a scene, and check them before rendering.

The references decide what the output looks like. The simulated frames give layout and motion; the references give
appearance. The model copies what the references show, so a missing or mislabelled reference is the most common
cause of a bad render.

Setting up a new real workspace from a phone and the robot's cameras: [new-scene.md](https://allenai.github.io/RobotDLSS/docs/new-scene.md) is the short path,
with optional masks and camera calibration.

## What to provide

1 to 8 references are used, in the order of `refs.json`. Entries after the eighth are ignored. Order them by
usefulness: same-camera frames first, then scene overviews, then object close-ups. The model was trained with
4 to 8 references per clip; aim for that range.

A set that works for a tabletop scene with two static cameras, a wrist camera and three objects:

| # | photo | `kind` | labels |
|---|---|---|---|
| 1 | empty workspace from static camera 1 (the aligned frame) | `frame` | `iid_map`, `camera_of` |
| 2 | empty workspace from static camera 2 (the aligned frame of that camera) | `frame` | `iid_map`, `camera_of` |
| 3 to 5 | one close-up per object | `crop` | `mask` + `iid` |
| 6 | close-up of the robot arm and gripper | `crop` | `mask` + `iid: 1` |
| 7, 8 | wide photos of the workspace from other viewpoints | `overview` | `iid_map` |

The four kinds:

| `kind` | what it is | labels |
|---|---|---|
| `frame` | a whole picture from the viewpoint of one of the clip's cameras | `iid_map`; `camera_of` when pixel-aligned with a static camera |
| `overview` | a whole picture of the scene from any other viewpoint | `iid_map` |
| `crop` | a close-up of one instance in its surroundings | `mask` + `iid` |
| `isolated` | one instance on a plain ground | `mask` + `iid` |

## Taking the photos

- **Cover what the cameras see.** Every surface that appears in the simulated frames should appear in a reference:
  table top, walls or backdrop, floor, robot, every object. Regions that no reference shows are completed by the
  model from its prior.
- **Objects:** one close-up per object, from roughly the direction the cameras look at it. Add a second view when
  the clip shows another side (an object that gets flipped). The object should fill most of the photo: references
  are resized to a small working resolution, so a tight close-up carries more detail than a wide shot.
- **Robot:** one or two close-ups of the real arm and gripper, in a pose similar to the clip. Without them the robot
  keeps a simulated look.
- **Lighting:** use the lighting you want in the output, and the same lighting for all photos. Avoid blown-out
  highlights, motion blur and strong lens distortion. Phone photos are fine.
- **State of the scene:** photograph the workspace empty (without the task objects) for `frame` and `overview`
  photos. A scene photo that shows an object at a place where the clip does not have it invites the model to paint
  it there.
- **Size and format:** any resolution, PNG or JPEG. Masks and id maps must be PNG.

## Labelling

Use the same instance ids as the simulated frames ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#instance-ids)): `0` modelled background,
`1` robot, `10..254` the object's own number, `255` unknown.

- **Object photo (`crop`, `isolated`):** a `mask` and an `iid`. The mask is a single-channel PNG of the photo's size,
  255 on the instance and 0 elsewhere. `iid` is the instance's id; `1` for a robot photo.
- **Whole-scene photo (`frame`, `overview`):** an `iid_map`, a single-channel uint8 PNG of the photo's size:
  robot pixels 1, each object's pixels its id, everything else 0. Things the simulator does not have (a person, cables,
  a tool on the table) are 255. Without an `iid_map` the whole photo counts as unknown (255) and is matched by content
  only.

Any segmentation tool works: SAM with a box or click prompt, or a polygon tool. Build the id map from the masks:

```python
import cv2
import numpy as np

photo = cv2.imread("refs/front_empty.jpg")
iid_map = np.zeros(photo.shape[:2], np.uint8)                       # 0: modelled background
iid_map[cv2.imread("robot_mask.png", cv2.IMREAD_GRAYSCALE) > 127] = 1
iid_map[cv2.imread("mug_mask.png", cv2.IMREAD_GRAYSCALE) > 127] = 10
iid_map[cv2.imread("cables_mask.png", cv2.IMREAD_GRAYSCALE) > 127] = 255
cv2.imwrite("refs/front_empty_iid.png", iid_map)                    # PNG only: JPEG would corrupt the ids
```

## `refs.json`

One file, `refs/refs.json`, next to the photos. All paths are relative to the `refs/` folder.

```json
{"refs": [
  {"file": "front_empty.jpg", "kind": "frame", "iid_map": "front_empty_iid.png", "camera_of": "front"},
  {"file": "side_empty.jpg", "kind": "frame", "iid_map": "side_empty_iid.png", "camera_of": "side"},
  {"file": "mug.jpg", "kind": "crop", "mask": "mug_mask.png", "iid": 10},
  {"file": "bowl.jpg", "kind": "crop", "mask": "bowl_mask.png", "iid": 11},
  {"file": "block.jpg", "kind": "isolated", "mask": "block_mask.png", "iid": 12},
  {"file": "robot_arm.jpg", "kind": "crop", "mask": "robot_arm_mask.png", "iid": 1},
  {"file": "phone_left.jpg", "kind": "overview", "iid_map": "phone_left_iid.png"},
  {"file": "phone_right.jpg", "kind": "overview", "iid_map": "phone_right_iid.png"}
]}
```

| key | type | required | meaning |
|---|---|---|---|
| `file` | str | yes | the photo |
| `kind` | str | yes | `frame`, `overview`, `crop` or `isolated` |
| `mask` | str | for `crop`, `isolated` | PNG mask of one instance |
| `iid` | int | for `crop`, `isolated` | the id of that instance |
| `iid_map` | str | recommended for `frame`, `overview` | uint8 PNG id map |
| `camera_of` | str | optional, `frame` only | name of a static clip camera whose viewpoint the photo shares |
| `K` | 3 x 3 list | optional, with `c2w` | intrinsics of the photo, in its pixels ([photos with a known camera](#photos-with-a-known-camera-k-c2w)) |
| `c2w` | 4 x 4 list | optional, with `K` | camera-to-world pose of the photo, in the clip's world frame and axis convention |

Other keys, such as `source` or `licence`, are allowed and are a good place for provenance.

Overview photos are treated as one group that shows the scene. Photos with the same `iid` are treated as views of
one object.

## The aligned frame (`camera_of`)

`"camera_of": "<camera name>"` declares that the photo was taken from the viewpoint of that clip camera and is
pixel-aligned with its images. It becomes the *aligned frame* of that camera. It is the single most valuable
reference for a static camera: in our tests it was worth about 2.5 dB PSNR, most of it in the background.

Requirements:

- The camera is static (`static: true`). `robotdlss check` reports a `camera_of` that names a moving camera as a
  problem; `render` uses such a photo as a scene overview.
- The camera does not need a pose: a static camera without `cam_to_world` still uses its aligned frame.
- The photo has the camera's aspect ratio (within 1 %; `robotdlss check` tests this) and field of view; any
  resolution. A real photo must be undistorted and cropped to the simulated camera's pinhole.
- It is not one of the frames you are rendering, and it does not show the objects in the poses of the clip unless
  they really are there. Best: the empty workspace, robot parked or absent. Label visible robot pixels 1 in the
  `iid_map`.
- Give one aligned frame per static camera.

How to get one:

- **You have the real setup and the simulated camera is calibrated to the real one:** take a photo with the real
  camera. Check the alignment by drawing the simulated instance outlines of frame 0 over the photo: static objects
  must coincide (as a guide, mask overlap of 0.8 or more).
- **You have no real setup:** generate one from the simulated frame (next section). It is aligned by construction.
- **Neither:** leave `camera_of` out and give the photo as `overview`. Do not mark an approximately similar
  viewpoint as `camera_of`.

After rendering, `render_info.json` lists the aligned frames that were used under `aligned`.

**One reference folder for any subset of cameras.** A photo whose `camera_of` names a camera that is not rendered in
the current call is not an error: it is used as a plain scene overview and listed under
`refs_without_their_camera` in `render_info.json` (`robotdlss check` prints a note). Keep one `refs/` folder per
scene with the aligned photos of all static cameras, and render all cameras, or only some, with it.

## Photos with a known camera (`K`, `c2w`)

A photo whose intrinsics and pose are known in the clip's world can carry them: `K` and `c2w` in its `refs.json`
entry. The photo then has a measured camera, and the model relates it to the clip's cameras by their ray geometry,
not only by content and ids.

Use it for a photo from a calibrated camera that is not a static camera of the clip:

- the wrist camera, with its pose at the moment of the photo from the robot's forward kinematics and the hand-eye
  calibration;
- a calibrated camera that is not rendered in this clip;
- a phone photo registered to the robot's frame, for example with a marker board.

For a static camera of the clip, the aligned frame (`camera_of`) is stronger. An entry whose `camera_of` makes it an
aligned frame ignores `K` and `c2w`.

| key | format |
|---|---|
| `K` | 3 x 3, `[[fx, s, cx], [0, fy, cy], [0, 0, 1]]`, in pixels of the photo file as it is stored (upright; scale `K` with the photo when you resize it), with OpenCV's pixel convention: the centre of the top-left pixel is (0, 0), as `cv2.calibrateCamera` gives it. Any principal point and any aspect ratio |
| `c2w` | 4 x 4 camera-to-world matrix in metres, in the world frame of the clip's `cam_to_world` and in the clip's axis `convention`: the same rules as `cam_to_world` ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#cameras)) |

Rules:

- Give both keys or neither. They work with every `kind`.
- At least one camera of the clip has `cam_to_world`: the photo's pose is given in that world.
- The photo is a pinhole image: undistort it first.
- A wrong pose is worse than none. When you are not sure of the calibration, leave `K` and `c2w` out; the photo is
  then matched by content and ids. We have not measured the gain on real photos; the aligned frame stays the largest
  single gain.

Example: a wrist-camera photo, in a clip that declares `"opencv"`.

```json
{"file": "wrist_empty.png", "kind": "overview", "iid_map": "wrist_empty_iid.png",
 "K": [[386.2, 0.0, 321.4], [0.0, 386.2, 238.9], [0.0, 0.0, 1.0]],
 "c2w": [[0.0, -0.7071, 0.7071, 0.42], [-1.0, 0.0, 0.0, 0.0], [0.0, -0.7071, -0.7071, 0.61], [0.0, 0.0, 0.0, 1.0]]}
```

Verify `K` and `c2w` before rendering: project a world point whose position you know (the robot base, a marker) into
the photo.

```python
import numpy as np

K, c2w = np.array(entry["K"]), np.array(entry["c2w"])
x, y, z = (np.linalg.inv(c2w) @ np.append(p_world, 1.0))[:3]
if convention == "opengl":
    y, z = -y, -z
u, v = K[0, 0] * x / z + K[0, 1] * y / z + K[0, 2], K[1, 1] * y / z + K[1, 2]
```

Pass: `z > 0`, and `(u, v)` is on that point in the photo. `robotdlss check` validates both keys, prints
`measured camera` for each such photo, and notes a principal point far from the photo's centre (`K` for another
resolution) and a photo camera that faces away from the scene (the other axis convention). After rendering,
`render_info.json` lists these photos under `measured`.

## References without real photos

You can generate references with an image-editing model. This is how the
[RobotDLSS-MolmoSpaces dataset](https://allenai.github.io/RobotDLSS/docs/data.md) was made: about 500,000 episodes, each with its own generated appearance,
with FLUX.2 [klein] 4B as the editing model. The generated images set an appearance once per episode; RobotDLSS keeps
it consistent across frames and cameras. Use it for domain randomisation at scale, or when the real scene does not
exist.

The recipe, per episode:

1. **Render step 0** of the episode in the simulator from the cameras of the clip, with the segmentation. Add
   virtual close-up cameras aimed at each important object (picked object, receptacle) and render them too.
2. **Draw an appearance:** table surface, walls, floor, furniture style, lighting, optionally the colour or material
   of objects. Keep every attribute that the task instruction names (a "red mug" stays red).
3. **Edit the scene views.** Edit the first scene view with the full appearance prompt. Edit every other view with
   the edited first view as a second input image and the instruction to keep the same room, materials and lighting
   while keeping its own viewpoint and layout. Editing all views in one tiled image is faster but mixes content
   between tiles; we abandoned it.
4. **Reuse the simulator's segmentation as labels.** The edit must keep the layout. Measure how many edges of the
   simulated view are still present in the edited view (edge recall, 4 px tolerance). Give no id map to a scene view
   that fails; regenerate a close-up that fails.
5. **Edit the object close-ups** the same way. Their masks come from the segmentation of the virtual cameras.
6. **Use real photos for the robot**, with a robot mask (`iid: 1`). Generated robots tend to be wrong in detail, and
   the robot should look like the real one. A few photos of one robot serve every episode.
7. **Check consistency** (rules below) and write `refs.json`: the edited view of each static camera as `frame` with
   `camera_of`, edited views of moving cameras as `overview`, close-ups as `crop`.

We used seven references per episode: three scene views, three object close-ups and one robot photo. Generating
them took about 2 s per episode on one H100. Using only step 0 has a second benefit: the same recipe works online,
where only the first frame exists.

## Consistency rules

References must not contradict each other. The model cannot resolve a conflict; it averages or flickers.

- One scene, one state, one lighting across all scene photos. The table colour must agree between them.
- An object's close-up must match the same object in the scene photos. For generated references we compare the
  median CIELAB colour of the object's pixels in both (at least 150 px in the scene photo): chroma difference at
  most 20, lightness difference at most 35. A close-up that fails twice is replaced by a cut-out of the object from
  a scene view.
- One id, one physical object. Never label two different objects with the same id, and never give one object two
  ids.
- Remove outdated photos (old table cloth, an object that was replaced).
- No reference is a frame of the clip being rendered.

## Checklist

- [ ] 4 to 8 references, most useful first; at most 8 are used.
- [ ] Every object visible in the clip has a close-up with its id, or is clearly visible and labelled in a scene
      photo.
- [ ] The robot has a reference with robot pixels labelled 1.
- [ ] Every static camera has an aligned frame with `camera_of`, or you decided to do without.
- [ ] `K` / `c2w` only from a calibration that passes the projection test, in the clip's convention.
- [ ] Any background the simulator does not model is visible in a reference.
- [ ] Ids in the references equal the ids in the simulated frames.
- [ ] Masks and id maps are single-channel PNGs of the photo's size.
- [ ] Photos agree on lighting, table colour and scene state.
- [ ] `robotdlss check my_clip` prints `OK`, and `my_clip/check.jpg` shows the outlines on the right things
      ([cli.md](https://allenai.github.io/RobotDLSS/docs/cli.md#robotdlss-check)).
