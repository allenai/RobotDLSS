# Example scenes

After this page you can download ready-made clip folders of three robots from our project page, render them, and copy
their setup for a similar robot of your own.

Each example is a complete clip folder: simulated frames with depth, instance ids and camera poses, the reference
pictures with their labels in `refs/refs.json`, and a `README.md` that explains how the frames were made and why each
reference was chosen. They are the inputs behind three demos on the [project page](https://allenai.github.io/RobotDLSS),
rendered again with the public package and weights. Start from the example closest to your setup, read its README,
then replace its frames and pictures with yours.

| example | robot and cameras | what it shows | download |
|---|---|---|---|
| [`lab_clip`](https://github.com/allenai/RobotDLSS/blob/main/examples/README.md) | Franka FR3 in our lab; `front`, `side` static, `gripper` moving; 32 frames | the basics: aligned photos for both static cameras, close-ups of every object | 27 MiB |
| [`duobench`](#duobench-bimanual-fr3-duo-three-cameras) | bimanual FR3 Duo; `head` static, `left_wrist`, `right_wrist` moving; 265 frames | several cameras, two of them moving, in one call; references from the robot's own cameras taken during other tasks; the room as in-fill | 206 MiB |
| [`g1`](#g1-unitree-g1-humanoid-head-camera) | Unitree G1 humanoid with Dex3 hands; `head` static; 281 frames | a humanoid; an aligned frame from another episode of a public dataset; close-ups cut from dataset frames | 103 MiB |
| [`aloha_rope`](#aloha_rope-aloha-with-a-deformable-rope) | ALOHA, two ViperX arms; overhead `cam_high`; 212 frames | a deformable object; an object reference from a photo of another rope, masked by colour | 56 MiB |

All four come from the model repository on the Hugging Face Hub and unpack into `examples/<name>/`:

```bash
hf download allenai/RobotDLSS examples/duobench.tar --local-dir .     # or g1.tar, aloha_rope.tar, lab_clip.tar
tar xf examples/duobench.tar -C examples/
robotdlss check examples/duobench                                      # no GPU; writes examples/duobench/check.jpg
robotdlss render examples/duobench --out out/duobench --speed balanced --short-side 384
```

`check` validates the folder and draws the instance outlines of frame 0 and of every reference into `check.jpg`.
`render` needs one NVIDIA GPU ([quickstart.md](https://allenai.github.io/RobotDLSS/docs/quickstart.md)); at short side 384 with speed `balanced`, one B200
rendered `duobench` (3 cameras x 265 frames) in about 4 minutes and each of the others in about 1.5 minutes.
The images below are frames of these renders. The frames are JPEG (`rgb/*.jpg`) to keep the
downloads small; your own clips can use PNG.

The examples differ from the project-page videos in two ways: they are rendered by the public package at the
resolution you choose (the project-page videos were rendered at short side 640 by our research code), and the
`aloha_rope` rope reference is a different photo (the project page used a ShareAlike-licensed one).

## duobench: bimanual FR3 Duo, three cameras

A bimanual Franka FR3 Duo lifts two cups, pours marbles from one into the other and puts both back. The episode is a
teleoperated simulation episode of the [DuoBench](https://arxiv.org/abs/2606.11901) task `pour_marbles`, replayed in
DuoBench's MuJoCo scene and rendered at 896 x 512 for three cameras: the static `head` camera and the two wrist
cameras, which move with the grippers and so have one pose per frame. All three are rendered in one call, so they
agree on colours and textures.

![duobench: simulated frame (left) and RobotDLSS output (right) of the head camera, left wrist and right wrist](https://raw.githubusercontent.com/allenai/RobotDLSS/main/docs/assets/examples/duobench.jpg)

What to copy from it:

- **Several cameras, some moving.** One `cameras/<name>/` folder per camera, `"static": false` for the wrist
  cameras, `cam_to_world.npy` of shape `(T, 4, 4)` for each, all in one world frame. The poses come straight from
  MuJoCo (`cam_xpos`, `cam_xmat`), so `clip.json` declares `"convention": "opengl"`.
- **The room as in-fill.** The simulation models only the table and the frame around it. The checker floor, sky and
  curtains of the scene were removed from the render: those pixels have no depth, id 255 and grey colour, and the
  model paints the real lab into them from the references.
- **References from the robot's own cameras, taken during other tasks.** No real episode of this task exists, so the
  six references are real pictures from episodes of other tasks in the same lab: one head picture with a nearly empty
  table as the head camera's aligned frame (`camera_of: head`), two more head pictures and one picture per wrist
  camera as overviews, and a crop of both arms (`iid: 1`). Objects of the other tasks are labelled 255 in the id
  maps, so the model does not take them for parts of this scene.
- **Objects without a reference.** No picture shows the cups or the marbles; `check` notes it, and they are rendered
  from their simulated colours. With real objects, add one close-up per object.

## g1: Unitree G1 humanoid, head camera

A Unitree G1 with Dex3 hands puts a slice of bread into a toaster. The episode is a replay of episode 225 of the
public [G1_Dex3_ToastedBread_Dataset](https://huggingface.co/datasets/unitreerobotics/G1_Dex3_ToastedBread_Dataset)
in MuJoCo: the toaster, tray and slice were modelled from the recording, and the head camera's focal length and
mounting were fitted to the real head camera. One static head camera, 672 x 512.

![g1: simulated frame (left) and RobotDLSS output (right)](https://raw.githubusercontent.com/allenai/RobotDLSS/main/docs/assets/examples/g1.jpg)

What to copy from it:

- **An aligned frame from another episode.** The dataset's head camera never moves, so the first frame of another
  episode (240) is the head camera's aligned frame (`camera_of: head`). The real 640 x 480 frames were cropped to
  630 x 480 to match the simulated camera's field of view and aspect: `check` refuses a `camera_of` photo of
  another aspect. A second head frame (`frame` without `camera_of`, because its table edge is 21 px off) and a
  wrist-camera frame (`overview`) add the room and the hands at other moments.
- **Close-ups cut from dataset frames.** The robot's arm and hand, the toaster, the tray and the bread are crops of
  the same dataset frames, each with a mask and its id (`1`, `10`, `11`, `13`).
- **A product-style photo of the robot.** A public-domain photo of a G1 (CC0, Wikimedia Commons) adds the robot's
  materials. It is labelled `crop`, not `isolated`, because its background is a room, not a plain ground.
- The id maps of the whole-scene frames mark everything as 255: the objects of the other episodes are elsewhere, and
  the labels come from the crops. Labelling the robot 1 and the table 0 in those maps would be the next improvement.

## aloha_rope: ALOHA with a deformable rope

Two ViperX arms of an ALOHA station handle a rope modelled as a chain of 40 capsules (MuJoCo Menagerie's ALOHA
model). The overhead camera `cam_high` was fitted to the real camera of the public
[aloha_static_thread_velcro](https://huggingface.co/datasets/lerobot/aloha_static_thread_velcro) dataset; 896 x 512,
212 frames.

![aloha_rope: simulated frame (left) and RobotDLSS output (right), last frame](https://raw.githubusercontent.com/allenai/RobotDLSS/main/docs/assets/examples/aloha_rope.jpg)

What to copy from it:

- **A deformable object.** Depth and ids come from the simulated rope like for any rigid object (id 10); nothing
  else is needed.
- **Two real frames of the overhead camera** (from the dataset, at 0.5 s and 3.0 s) as `frame` references and a crop
  of the arms (`iid: 1`). The fitted camera is not pixel-aligned with the real one, so they are not `camera_of`.
- **An object reference that the real scene does not contain.** The dataset has no rope, so the rope's look comes
  from a photo of a blue rope (CC BY 4.0, Wikimedia Commons), cut out by colour (HSV threshold, morphology, largest
  component) and labelled `crop`, `iid: 10`. The simulated rope was coloured close to that blue, so the input and the
  reference agree. The photo shows a coiled rope; the model takes its colour and texture, not its shape.

## Turn an example into your own clip

1. Export your simulator's frames with depth, ids and poses ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md); MuJoCo:
   [`examples/export_mujoco.py`](https://github.com/allenai/RobotDLSS/blob/main/examples/export_mujoco.py)). Keep the example's ids: 0 background, 1 robot,
   10-254 objects, 255 for what the simulation does not model.
2. Take or pick the references the same way the example did ([references.md](https://allenai.github.io/RobotDLSS/docs/references.md); a new real workspace:
   [new-scene.md](https://allenai.github.io/RobotDLSS/docs/new-scene.md)), and write `refs.json` like the example's.
3. `robotdlss check`, look at `check.jpg`, then render.

Sources and licences are listed in each example's `README.md` and in the `licence` and `source` fields of its
`refs.json`: DuoBench data and assets Apache-2.0; G1_Dex3_ToastedBread_Dataset Apache-2.0; aloha_static_thread_velcro
Apache-2.0; robot models from MuJoCo Menagerie (Apache-2.0, G1 BSD-3-Clause); the G1 photo CC0; the rope photo
CC BY 4.0 ("Rope 20221203 102029.jpg" by Ka23 13, cropped, resized and masked).
