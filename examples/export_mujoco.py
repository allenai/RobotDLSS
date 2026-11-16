"""Export a MuJoCo model + qpos trajectory to a RobotDLSS clip folder (docs/inputs.md).

    MUJOCO_GL=egl python examples/export_mujoco.py \
        --model scene.xml --qpos trajectory.npy --cameras front wrist \
        --robot-body link0 --object mug=10 --object bowl=11 \
        --width 640 --height 360 --fps 15 --refs my_refs --out my_clip --check-body mug

Needs only `mujoco`, `numpy` and `robotdlss` (for View and save_clip).  No GPU is needed for RobotDLSS at this stage;
MuJoCo needs an OpenGL context (MUJOCO_GL=egl on headless machines).

For every frame and camera it writes
    rgb            (H, W, 3) uint8
    depth          (H, W) float32, metres along the optical axis; 0 = no hit
    ids            (H, W) uint8: 0 modelled background, 1 robot, 10..254 objects, 255 unknown
    cam_to_world   camera-to-world from cam_xpos / cam_xmat, convention "opengl"
and one focal length per camera from the camera's fovy.

Parts marked ADAPT are the ones you are expected to change for your scene.
"""
import argparse

import mujoco
import numpy as np

from robotdlss import View, save_clip

ROBOT_ID = 1
UNKNOWN_ID = 255
GREY = 128                      # colour written into in-fill pixels of the RGB


# ----------------------------------------------------------------------------------------------- ADAPT 1: the state
def set_state(model: mujoco.MjModel, data: mujoco.MjData, row: np.ndarray) -> None:
    """Put the simulation into the state of one exported frame.

    This version replays generalised positions: `row` is one row of the (T, nq) array given with --qpos.
    ADAPT when your trajectory is stored differently, for example
      - actions instead of states: set data.ctrl and call mujoco.mj_step the right number of times per frame;
      - mocap bodies: also set data.mocap_pos / data.mocap_quat;
      - a full physics state: use mujoco.mj_setState.
    """
    data.qpos[:] = row
    mujoco.mj_forward(model, data)


# ------------------------------------------------------------------------------------------- ADAPT 2: instance ids
def instance_tables(model: mujoco.MjModel, robot_bodies: list, object_bodies: dict, unmodelled_geoms: list) -> tuple:
    """-> (geom_to_id (ngeom,) uint8, geom_infill (ngeom,) bool).

    MuJoCo's segmentation labels geoms.  Each geom takes the id of the nearest named ancestor of its body:
    a robot root body gives 1, an object body gives its own id, anything else is modelled background (0).
    ADAPT the command-line lists (--robot-body, --object, --unmodelled-geom), or replace this function when your
    scene needs another rule (for example ids from geom groups or from name prefixes).
    """
    def body_id(name: str) -> int:
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if i < 0:
            raise SystemExit(f"body {name!r} is not in the model")
        return i

    named = {body_id(n): ROBOT_ID for n in robot_bodies}
    for name, iid in object_bodies.items():
        if not 10 <= iid <= 254:
            raise SystemExit(f"object {name!r}: id {iid} is outside 10..254")
        named[body_id(name)] = iid
    if len(set(object_bodies.values())) != len(object_bodies):
        raise SystemExit("two objects share an id: give every object its own id")

    body_to_id = np.zeros(model.nbody, np.uint8)                 # 0: modelled background
    for b in range(model.nbody):
        p = b
        while p != 0 and p not in named:                         # walk up to the world body
            p = int(model.body_parentid[p])
        body_to_id[b] = named.get(p, 0)
    geom_to_id = body_to_id[model.geom_bodyid].copy()

    geom_infill = np.zeros(model.ngeom, bool)                    # geoms to be painted from the references
    for name in unmodelled_geoms:
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if g < 0:
            raise SystemExit(f"geom {name!r} is not in the model")
        geom_infill[g] = True
    return geom_to_id, geom_infill


# ------------------------------------------------------------------------------------------------------- rendering
def render_camera(renderer: mujoco.Renderer, data: mujoco.MjData, camera: str, geom_to_id: np.ndarray,
                  geom_infill: np.ndarray) -> tuple:
    """One camera at the current state -> (rgb (H, W, 3) uint8, depth (H, W) float32 metres, ids (H, W) uint8)."""
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render().copy()

    renderer.enable_depth_rendering()                            # linear depth in metres along the optical axis
    renderer.update_scene(data, camera=camera)
    depth = renderer.render().astype(np.float32)
    renderer.disable_depth_rendering()

    renderer.enable_segmentation_rendering()                     # (H, W, 2) int32: object id, object type; -1 = nothing
    renderer.update_scene(data, camera=camera)
    seg = renderer.render()
    renderer.disable_segmentation_rendering()

    obj, typ = seg[..., 0], seg[..., 1]
    hit = obj >= 0
    is_geom = hit & (typ == int(mujoco.mjtObj.mjOBJ_GEOM))
    ids = np.full(obj.shape, UNKNOWN_ID, np.uint8)               # sites, tendons and other decorations stay unknown
    ids[is_geom] = geom_to_id[obj[is_geom]]

    infill = ~hit                                                # nothing rendered: sky / outside the scene
    infill[is_geom] |= geom_infill[obj[is_geom]]                 # geoms declared as unmodelled background
    ids[infill] = UNKNOWN_ID                                     # invalid depth + id 255 = in-fill (docs/inputs.md)
    depth[infill] = 0.0
    rgb[infill] = GREY
    return rgb, depth, ids


def camera_to_world(data: mujoco.MjData, cam_id: int) -> np.ndarray:
    """(4, 4) camera-to-world.  MuJoCo cameras: +x right, +y up, looking along -z  ->  convention "opengl"."""
    c2w = np.eye(4)
    c2w[:3, :3] = data.cam_xmat[cam_id].reshape(3, 3)
    c2w[:3, 3] = data.cam_xpos[cam_id]
    return c2w


def focal_pixels(model: mujoco.MjModel, cam_id: int, height: int) -> float:
    """Focal length in pixels from the vertical field of view (degrees).  Valid for cameras defined by fovy; for
    cameras with explicit intrinsics or a shifted principal point, compute it yourself and resample to a centred
    pinhole (docs/inputs.md)."""
    return 0.5 * height / float(np.tan(0.5 * np.radians(float(model.cam_fovy[cam_id]))))


# ------------------------------------------------------------------------------------------------------ self-check
def check_projection(model, data, body: str, views: list) -> None:
    """Project the body's position at frame 0 into every camera and compare with the exported depth and ids."""
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    if b < 0:
        raise SystemExit(f"--check-body: body {body!r} is not in the model")
    p_world = np.append(data.xpos[b], 1.0)
    print(f"projection check, body {body!r} at {np.round(data.xpos[b], 3).tolist()} (world, metres), frame 0")
    for v in views:
        H, W = v.rgb.shape[1:3]
        c2w = v.cam_to_world if v.cam_to_world.ndim == 2 else v.cam_to_world[0]
        x, y, z = (np.linalg.inv(c2w) @ p_world)[:3]
        y, z = -y, -z                                            # opengl -> +y down, +z forward
        if z <= 0:
            print(f"  {v.name}: behind the camera (z = {z:.3f} m)")
            continue
        col, row = v.focal * x / z + (W - 1) / 2, v.focal * y / z + (H - 1) / 2
        if not (0 <= col <= W - 1 and 0 <= row <= H - 1):
            print(f"  {v.name}: outside the image (pixel {col:.0f}, {row:.0f})")
            continue
        r, c = int(round(row)), int(round(col))
        print(f"  {v.name}: pixel ({col:.1f}, {row:.1f}), body centre at z = {z:.3f} m, exported depth "
              f"{v.depth[0, r, c]:.3f} m, exported id {int(v.ids[0, r, c])}")
    print("  pass when the id is the body's id and the depth is smaller than z by less than the object's size "
          "(or the body is hidden behind something nearer)")


# ------------------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="MJCF / URDF file of the scene")
    ap.add_argument("--qpos", required=True, help=".npy with (T, nq) generalised positions, one row per state")
    ap.add_argument("--cameras", nargs="+", required=True, help="names of 1 to 3 cameras of the model")
    ap.add_argument("--out", required=True, help="clip folder to write")
    ap.add_argument("--fps", type=float, required=True, help="frame rate of the EXPORTED frames, in Hz")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--every", type=int, default=1, help="export every n-th row of --qpos")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all")
    ap.add_argument("--robot-body", action="append", default=[], help="root body of a robot (id 1); repeatable")
    ap.add_argument("--object", action="append", default=[], metavar="BODY=ID",
                    help="object body and its id in 10..254; repeatable")
    ap.add_argument("--unmodelled-geom", action="append", default=[],
                    help="geom to be painted from the references (in-fill), e.g. a placeholder backdrop; repeatable")
    ap.add_argument("--refs", default=None, help="folder with refs.json to copy into the clip (docs/references.md)")
    ap.add_argument("--check-body", default=None, help="body whose position is projected into the cameras as a test")
    args = ap.parse_args()

    if not 1 <= len(args.cameras) <= 3:
        raise SystemExit("give 1 to 3 cameras per clip")
    objects = {}
    for item in args.object:
        name, _, iid = item.partition("=")
        objects[name] = int(iid)
    if not args.robot_body:
        print("warning: no --robot-body given; the robot will be labelled as background (0)")

    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), args.width)     # offscreen buffer must fit
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), args.height)

    rows = np.load(args.qpos)[:: args.every]
    if args.max_frames:
        rows = rows[: args.max_frames]
    if rows.ndim != 2 or rows.shape[1] != model.nq:
        raise SystemExit(f"--qpos must be (T, {model.nq}), got {rows.shape}")

    cam_ids = []
    for name in args.cameras:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cid < 0:
            raise SystemExit(f"camera {name!r} is not in the model")
        cam_ids.append(cid)

    geom_to_id, geom_infill = instance_tables(model, args.robot_body, objects, args.unmodelled_geom)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)

    store = {name: dict(rgb=[], depth=[], ids=[], pose=[]) for name in args.cameras}
    for t, row in enumerate(rows):
        set_state(model, data, row)
        for name, cid in zip(args.cameras, cam_ids):
            rgb, depth, ids = render_camera(renderer, data, name, geom_to_id, geom_infill)
            s = store[name]
            s["rgb"].append(rgb)
            s["depth"].append(depth)
            s["ids"].append(ids)
            s["pose"].append(camera_to_world(data, cid))
        if t % 50 == 0:
            print(f"frame {t + 1} / {len(rows)}")
    renderer.close()

    views = []
    for name, cid in zip(args.cameras, cam_ids):
        s = store[name]
        poses = np.stack(s["pose"])                                          # (T, 4, 4)
        static = bool(np.allclose(poses, poses[0], atol=1e-6))               # measured, not guessed from the name
        views.append(View(
            rgb=np.stack(s["rgb"]),                                          # (T, H, W, 3) uint8
            depth=np.stack(s["depth"]),                                      # (T, H, W) float32, metres
            ids=np.stack(s["ids"]),                                          # (T, H, W) uint8
            focal=focal_pixels(model, cid, args.height),
            cam_to_world=poses[0] if static else poses,
            static=static,
            name=name,
        ))
        d = views[-1].depth[0]
        ok = d > 0
        rng = f"{d[ok].min():.2f}..{d[ok].max():.2f} m" if ok.any() else "no valid pixel"
        print(f"camera {name}: {views[-1].rgb.shape}, static {static}, focal {views[-1].focal:.1f} px, "
              f"depth of frame 0 {rng}, ids {sorted(int(i) for i in np.unique(views[-1].ids[0]))}")

    if args.check_body:
        set_state(model, data, rows[0])
        check_projection(model, data, args.check_body, views)

    save_clip(args.out, views, fps=args.fps, convention="opengl", refs_from=args.refs)
    print(f"wrote {args.out}")
    if args.refs is None:
        print(f"next: put the references into {args.out}/refs (docs/references.md)")
    print(f"next: robotdlss check {args.out}   and look at {args.out}/check.jpg")


if __name__ == "__main__":
    main()
