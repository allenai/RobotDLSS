# A new real scene

After this page you can set up RobotDLSS for a new real workspace from a few photos taken with a phone and with the
robot's own cameras, with or without masks and camera calibration.

This is the usual path before a deployment in a new place: you have a simulation of the task, and you want its frames
to look like the real workspace. A few photos are enough for a first render. Masks, camera calibration and more
viewpoints are optional: each one improves the result, none is required.

To hand the whole setup to a coding agent, give it the photos and this prompt, from the root of this repository:

```text
Read docs/new-scene.md. The photos of my new workspace are in <folder>. Set up the references for my simulated clip
<clip folder> and render it with RobotDLSS.
```

The rest of this page is written for the user and the agent alike. [references.md](https://allenai.github.io/RobotDLSS/docs/references.md) has the full rules
for reference photos; this page is the short path for a new real scene.

## Overview

| step | needed | what it gives | who |
|---|---|---|---|
| [1. Take photos](#1-take-photos) | yes, at least one | the appearance that the output copies | the user: phone and robot cameras |
| [2. Label the photos](#2-label-the-photos-optional) | optional, recommended | each object and the robot take the look of the right thing | the agent, with a segmentation model; the user confirms |
| [3. Calibrate a camera](#3-calibrate-a-camera-optional) | optional | the photo of that camera becomes its aligned frame, the largest single gain; other calibrated photos get a measured camera | the user calibrates; the agent sets up the simulated camera and checks the alignment |
| [4. Check and render](#4-write-refsjson-check-and-render) | yes | the render | the agent |

## 1. Take photos

Two sources, both useful:

- **The robot's cameras.** They show the workspace exactly as the policy sees it. Save one image of the empty
  workspace from each static camera, through the robot's own camera driver, at the camera's native resolution.
  These images can become aligned frames ([step 3](#3-calibrate-a-camera-optional)).
- **A phone.** Wide views from other viewpoints, and close-ups of the objects and of the robot. Use the main lens
  (1x), not the ultra-wide one: strong lens distortion hurts.

What to photograph, most valuable first:

1. The empty workspace from each static robot camera: task objects removed, robot parked or out of view.
2. One close-up per task object, from roughly the direction the cameras look at it. The object fills most of the
   picture.
3. One or two close-ups of the real arm and gripper. Without them the robot keeps a simulated look.
4. One or two wide phone photos from other viewpoints, to show the table, walls and floor that the robot cameras do
   not cover.

Rules for every photo:

- Use the lighting you want in the output, and the same lighting for all photos.
- Scene photos show the empty workspace. A photo that shows an object where the clip does not have it invites the
  model to paint it there.
- No photo is a frame of the clip that you render.
- Any resolution; PNG or JPEG.

**Phone photos: store them upright.** Phones often save a rotation flag (EXIF orientation) instead of rotating the
pixels. RobotDLSS reads photos with OpenCV, which applies the flag; other tools, including some segmentation code, do
not, and their masks then do not fit the photo. Re-save every phone photo upright before labelling, so that every tool
sees the same pixels:

```python
from pathlib import Path
from PIL import Image, ImageOps

for p in Path("my_clip/refs").glob("*.jp*g"):
    ImageOps.exif_transpose(Image.open(p)).convert("RGB").save(p, quality=95)
```

### How many photos

More viewpoints help, but they are not required. Every photo costs labelling time, and every reference adds work to
each render call. At most 8 references are used; the model was trained with 4 to 8 per clip.

| set | photos | use it for |
|---|---|---|
| minimal | 1 to 3: one workspace view (from a robot camera if you can), the robot, the most important object | a first test, quick iterations |
| recommended | 4 to 8: the workspace from each static camera, one close-up per object, the robot, one wide view | the renders you keep |

Cover before you repeat. A photo of something that no reference shows yet (an object, a side of the table that a
camera sees) adds more than a second photo of something that is already covered.

## 2. Label the photos (optional)

Labels tell the model which pixels of a photo belong to which simulated thing. **The labels use the ids of the
simulated segmentation**: the mug that is `10` in the simulated `ids` is `10` in every mask and id map. The id rules
are in [inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#instance-ids): `0` modelled background, `1` robot, `10..254` objects, `255` unknown.

Unlabelled photos still help: a whole-scene photo without an id map counts as unknown (`255`) and is matched by
content only. Labels matter most for the robot (`1`) and for objects that look alike. A close-up needs a `mask` and
an `iid` to be a `crop`; without them give it as an `overview`.

**A wrong id is worse than no label**: the object then takes the look of another object. When an instance is unclear,
ask the user, or leave it unlabelled: no mask for it, and `255` (unknown) in an id map.

### Steps for an agent

1. **List the simulated ids** of the first frame and name each one from the user's export code (the mapping from
   simulator bodies to ids). Ask the user only when a name is unclear.

   ```python
   import numpy as np
   from robotdlss import load_clip

   clip = load_clip("my_clip", max_frames=1)
   for v in clip.views:
       print(v.name, np.unique(v.ids[0]) if v.ids is not None else "no ids")    # e.g. front [  0   1  10  11 255]
   ```

2. **Decide the kind of each photo** ([references.md](https://allenai.github.io/RobotDLSS/docs/references.md#what-to-provide)): whole-scene photos are `frame`
   (only with `camera_of`, [step 3](#3-calibrate-a-camera-optional)) or `overview`; close-ups of one instance are
   `crop`, or `isolated` on a plain ground.
3. **Segment each instance** with a promptable segmentation model such as SAM 2 (not part of `robotdlss`; install it
   separately). Look at the photo, prompt one instance at a time with a box around it, and add a point when the mask
   leaks.
4. **Write the labels** as single-channel PNGs of the photo's size: a `mask` (255 on the instance, 0 elsewhere) for a
   close-up; an `iid_map` for a whole-scene photo, with robot pixels `1`, each object its id, things the simulator
   does not have (a person, cables, a tool on the table) `255`, everything else `0`. Code:
   [references.md](https://allenai.github.io/RobotDLSS/docs/references.md#labelling).
5. **Show the user** every photo with its masks drawn in colour and the id written on each, and ask for a
   confirmation before rendering.
6. **Check** with `robotdlss check my_clip` and open `my_clip/check.jpg`. It draws the outlines on the simulated
   frame and on the references: the same object carries the same number in both.

## 3. Calibrate a camera (optional)

Camera parameters connect a photo to the simulation, in two ways:

- **A static camera of the clip** (the usual case). The parameters place the simulated camera where the real camera
  is, with the same field of view: they set its `cam_to_world` and `focal` ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#cameras)). A photo
  of the empty workspace from that real camera is then pixel-aligned with the simulated frames, and it becomes the
  camera's **aligned frame** (`"camera_of": "<camera name>"`). The aligned frame is the most valuable single
  reference: about 2.5 dB PSNR in our tests, most of it in the background
  ([references.md](https://allenai.github.io/RobotDLSS/docs/references.md#the-aligned-frame-camera_of)).
- **Any other calibrated photo**: a wrist-camera photo with its pose from the robot's forward kinematics, a calibrated
  camera that is not rendered, a phone photo registered with a marker board. Its entry in `refs.json` carries `K`
  (in the photo's pixels) and `c2w` (in the clip's world frame and axis convention), a **measured camera**
  ([references.md](https://allenai.github.io/RobotDLSS/docs/references.md#photos-with-a-known-camera-k-c2w)).

**One camera is enough.** Calibrate the static camera that matters most, usually the main camera of the policy.
Photos of uncalibrated cameras go in as `overview`, without camera parameters. A wrist camera moves and cannot have an
aligned frame; with a known pose its photos can have a measured camera.

Steps for the aligned frame:

1. **Intrinsics.** Read them from the camera driver (most depth cameras report them) or calibrate with a
   checkerboard (OpenCV). Record the image size, `fx`, `fy`, `cx`, `cy` and the distortion coefficients.
2. **Extrinsics.** The camera pose in the robot base frame, from a hand-eye calibration or a measured mount.
3. **Match the photo to the simulated camera.** RobotDLSS assumes a pinhole camera with square pixels and a centred
   principal point. Undistort the photo, crop it symmetrically around `(cx, cy)` so that the principal point is at
   the centre, and give it the simulated camera's aspect ratio (within 1 %; `robotdlss check` tests this). In the
   simulation, place the camera at the measured pose in the simulator's world frame and set `focal` to `fx` scaled
   to the simulated image width.
4. **Check the alignment.** Draw the simulated instance outlines of frame 0 over the photo. Static objects must
   coincide (as a guide, mask overlap of 0.8 or more). If they do not, give the photo as `overview`.
5. **Keep the numbers.** Save the calibration next to the photos, for example in `refs/cameras.json`. RobotDLSS does
   not read that file; it keeps the calibration for the next scene setup, and it gives `K` and `c2w` for other photos
   of a calibrated camera.

Without calibration everything still works; there is no aligned frame and no measured camera. Never mark a photo from
a roughly similar viewpoint as `camera_of`, and never guess `K` or `c2w`: a wrong camera is worse than none.

## 4. Write `refs.json`, check and render

A typical new scene: the front camera is calibrated, the side camera is not, two objects, phone photos of the
objects, the robot and the room.

```json
{"refs": [
  {"file": "front_empty.png", "kind": "frame", "iid_map": "front_empty_iid.png", "camera_of": "front"},
  {"file": "side_empty.png", "kind": "overview", "iid_map": "side_empty_iid.png"},
  {"file": "phone_wide.jpg", "kind": "overview", "iid_map": "phone_wide_iid.png"},
  {"file": "mug.jpg", "kind": "crop", "mask": "mug_mask.png", "iid": 10},
  {"file": "bowl.jpg", "kind": "crop", "mask": "bowl_mask.png", "iid": 11},
  {"file": "robot_arm.jpg", "kind": "crop", "mask": "robot_arm_mask.png", "iid": 1}
]}
```

Without labels, drop the `iid_map` keys, and give close-ups without masks as `overview`. A photo with a measured
camera adds `"K"` and `"c2w"` to its entry ([example](https://allenai.github.io/RobotDLSS/docs/references.md#photos-with-a-known-camera-k-c2w)). Order:
aligned frames first, then scene views, then close-ups; entries after the eighth are ignored.

Then:

```bash
robotdlss check my_clip                                                    # fix every PROBLEM, read every note
robotdlss render my_clip --out out/test --speed balanced --max-frames 16 --png
robotdlss render my_clip --out out/my_clip --speed balanced                # the whole episode in one call
```

Look at `check.jpg` and the first PNGs before the full render. `render_info.json` lists the references that were used
(`refs_used`), the aligned frames (`aligned`) and the photos with a measured camera (`measured`). When the result
looks wrong, see [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md).

## Checklist

- [ ] Photos of the empty workspace, the objects and the robot, under one lighting; phone photos stored upright.
- [ ] 1 to 8 references, most useful first; 4 to 8 for renders you keep.
- [ ] Labels, if any, use the simulated ids; the user confirmed the overlays; unclear instances left unlabelled.
- [ ] `camera_of` only for a calibrated static camera whose alignment check passed; `K` / `c2w` only from a
      calibration that passes the projection test.
- [ ] `robotdlss check my_clip` prints `OK`, and `check.jpg` shows the outlines on the right things.
- [ ] Tell the user which photo would improve the result most (often: an aligned frame, a robot close-up, or a
      close-up of an object that has none).
