"""The re-render worker (one process per GPU) and the local launcher.

Per episode:
  prep thread    the recorded videos, the replay (depth + ids of every frame and camera), the step-0 views of each copy
  main thread    per copy: the reference folder (FLUX.2 [klein] edits; or an existing folder with ``--refs-from``),
                 then RobotDLSS (all cameras together, long-term memory on)
  writer thread  the videos with the recorded names, frame counts and frame rate -> <out>/copy<k>/<key>/, the other
                 files of the episode folder hard-linked (or copied), the references -> <out>/_side/copy<k>/<key>/;
                 when every copy is written: <out>/_done/<key>.json and the claim is released

Coordination is through files, so workers on several machines can share one output folder:
  <out>/_claims/<key>.claim   taken with O_EXCL; a claim older than ``--stale-h`` hours, or one of this worker index
                              (a restarted worker), is taken over
  <out>/_done/<key>.json      the episode is finished (timings, references, render info)
  <out>/_failed/<key>.json    the last error (traceback); retried until ``--tries`` attempts
  <out>/_control/STOP         touch it: every worker exits before its next episode
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

RECYCLE_EXIT = 75            # exit code: "restart me" (after a long episode, with --recycle-after-frames)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


def write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str))
    os.replace(tmp, path)


def link_or_copy(src: Path, dst: Path, mode: str = "link") -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "exists"
    if mode == "link":
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return "copy"


class Claims:
    def __init__(self, root: Path, worker: int, stale_h: float):
        self.dir = root / "_claims"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.worker, self.stale = worker, stale_h * 3600
        for f in self.dir.glob("*.claim"):                       # a restarted worker: its own old claims are free
            try:
                if json.loads(f.read_text()).get("worker") == worker:
                    f.unlink()
            except Exception:
                pass

    def take(self, key: str) -> bool:
        f = self.dir / f"{key}.claim"
        for _ in range(2):
            try:
                fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, json.dumps(dict(worker=self.worker, host=socket.gethostname(), pid=os.getpid(),
                                             t=time.time())).encode())
                os.close(fd)
                return True
            except FileExistsError:
                try:
                    if time.time() - f.stat().st_mtime > self.stale:
                        f.rename(f.with_name(f"{f.name}.stale_{int(time.time())}"))
                        continue
                except FileNotFoundError:
                    continue
                return False
        return False

    def release(self, key: str) -> None:
        try:
            (self.dir / f"{key}.claim").unlink()
        except FileNotFoundError:
            pass


def keep_debug(key: str, frac: float) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 2 ** 32 < frac


def select_episodes(split, keys: str = "", subsets: str = "train,val") -> list:
    eps = [e for e in split.episodes() if e.subset in subsets.split(",")]
    if keys:
        want = [k for k in keys.split(",") if k]
        missing = sorted(set(want) - {e.key for e in eps})
        if missing:
            raise KeyError(f"episodes not in the split: {missing[:5]}")
        eps = [e for e in eps if e.key in set(want)]
    return eps


class Worker:
    def __init__(self, a):
        from . import config, dataset
        self.a = a
        self.root = Path(a.out)
        self.copies = [int(x) for x in a.copies.split(",") if x != ""]
        self.preset = config.load_preset(a.preset)
        self.categories = dataset.load_categories(a.categories)
        self.split = dataset.Split(a.split, dataset.parse_path_map(a.path_map))
        self.claims = Claims(self.root, a.worker, a.stale_h)
        eps = select_episodes(self.split, a.episodes, a.subsets)
        eps.sort(key=lambda e: hashlib.sha1(e.key.encode()).hexdigest())   # spread tasks over time and workers
        start = (a.worker * len(eps)) // max(a.n_workers, 1)
        self.episodes = eps[start:] + eps[:start]
        self.prep_q = queue.Queue(maxsize=1)
        self.write_q = queue.Queue(maxsize=2)
        self.pending = {}
        self.lock = threading.Lock()
        self.stats = dict(done=0, failed=0)
        self.failed_now = set()
        self.recycle = False
        self.robot_photos = None
        self.qa = self.root / "_qa" / f"worker{a.worker}.jsonl"
        self.qa.parent.mkdir(parents=True, exist_ok=True)

    def stopped(self) -> bool:
        return (self.root / "_control" / "STOP").exists()

    def todo(self, key: str) -> bool:
        if (self.root / ("_refs_done" if self.a.refs_only else "_done") / f"{key}.json").exists():
            return False
        f = self.root / "_failed" / f"{key}.json"
        if f.exists():
            try:
                if json.loads(f.read_text()).get("tries", 1) >= self.a.tries:
                    return False
            except Exception:
                pass
        return True

    def fail(self, key: str, stage: str, err: str) -> None:
        with self.lock:                                          # one failure per attempt (GPU and writer thread)
            if key in self.failed_now:
                return
            self.failed_now.add(key)
        f = self.root / "_failed" / f"{key}.json"
        tries = 1
        if f.exists():
            try:
                tries = json.loads(f.read_text()).get("tries", 0) + 1
            except Exception:
                pass
        write_json(f, dict(key=key, stage=stage, error=err, tries=tries, worker=self.a.worker, t=now()))
        with self.lock:
            self.stats["failed"] += 1
            self.pending.pop(key, None)
        self.claims.release(key)
        log(f"[fail] {key} at {stage}: {err.strip().splitlines()[-1] if err else ''}")

    # -------------------------------------------------------------------------------------------- prep thread
    def prep_loop(self):
        from . import dataset, replay, step0, styles
        n = 0
        for e in self.episodes:
            if self.stopped() or self.recycle or (self.a.max_episodes and n >= self.a.max_episodes):
                break
            if not self.todo(e.key) or not self.claims.take(e.key):
                continue
            n += 1
            try:
                t0 = time.time()
                ep = dataset.Episode(e.dir, e.h5, e.traj, key=e.key, cameras=self.preset.cameras)
                if self.a.refs_only:                               # references need frame 0 only
                    frames = {c: ep.frame0(c)[None] for c in ep.cameras}
                else:
                    frames = {c: ep.frames(c) for c in ep.cameras}
                t1 = time.time()
                rep = replay.Replayer(ep, self.preset, pose_convention=self.a.pose_convention,
                                      categories=self.categories)
                try:
                    gb = None if self.a.refs_only else replay.replay(ep, rep)
                    t2 = time.time()
                    static = {c: ep.is_static(c) for c in ep.cameras}
                    statics = [c for c in ep.cameras if static[c]]
                    scene_views = [c for c in (self.preset.scene_views or statics) if c in statics]
                    pick, place = step0.object_nouns(rep)
                    s0 = {}
                    if not self.a.refs_from:
                        for k in self.copies:
                            v = styles.sample(ep.key, k, pick, place, guard_texts=[ep.prompt], scene_views=scene_views,
                                              n_robot_photos=len(self.robot_photos or []), salt=self.a.seed_salt)
                            s0[k] = (v, step0.views(rep, {c: frames[c][0] for c in ep.cameras}, v["compose"]))
                    t3 = time.time()
                finally:
                    rep.close()
                timing = dict(load_s=round(t1 - t0, 1), replay_s=round(t2 - t1, 1), step0_s=round(t3 - t2, 1))
                self.prep_q.put(dict(ref=e, ep=ep, frames=frames, gb=gb, static=static, step0=s0,
                                     instances=rep.instances, timing=timing, t_start=t0))
                del gb, frames
            except Exception:
                self.fail(e.key, "prep", traceback.format_exc())
        self.prep_q.put(None)

    # -------------------------------------------------------------------------------------------- main thread (GPU)
    def side_dir(self, k: int, key: str) -> Path:
        return self.root / "_side" / f"copy{k}" / key

    def references(self, pipe, job: dict, k: int) -> tuple:
        """The copy's reference folder in <out>/_side/copy<k>/<key>/ -> (folder, summary)."""
        from . import refgen
        ep = job["ep"]
        side = self.side_dir(k, ep.key)
        tmp = side.with_name(f".{side.name}.{os.getpid()}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        if self.a.refs_from:
            src = Path(self.a.refs_from) / f"copy{k}" / ep.key
            shutil.copytree(src, tmp)
            doc = json.loads((tmp / "refs.json").read_text())
            summary = dict(source=str(src), n_refs=len(doc["refs"]))
        else:
            v, views = job["step0"][k]
            doc = refgen.build(pipe, views, v, str(tmp), job["instances"],
                               static_cameras=[c for c in ep.cameras if job["static"][c]],
                               robot_photos=self.robot_photos, robot_description=self.preset.robot_description,
                               steps=self.a.edit_steps, keep_debug=keep_debug(ep.key, self.a.keep_debug_frac))
            rec = doc.get("record", {})
            summary = dict(n_refs=rec.get("n_refs"), gen_s=rec.get("gen_s"), robot=rec.get("robot"),
                           checks={n: c.get("passed") for n, c in (rec.get("checks") or {}).items()},
                           table_dropped=(rec.get("table_check") or {}).get("dropped"))
        if side.exists():
            shutil.rmtree(side)
        os.replace(tmp, side)
        return side, summary

    def gpu_loop(self, renderer, pipe):
        from . import render
        while True:
            job = self.prep_q.get()
            if job is None:
                break
            ep = job["ep"]
            key = ep.key
            with self.lock:
                self.pending[key] = dict(left=set(self.copies), copies={}, job=job)
            for k in self.copies:
                stage = f"references c{k}"
                try:
                    t0 = time.time()
                    refs_dir, summary = self.references(pipe, job, k)
                    t1 = time.time()
                    if self.a.refs_only:
                        self.write_q.put(dict(key=key, copy=k, out=None, info=dict(refs=summary), job=job))
                        continue
                    stage = f"render c{k}"
                    out, info = render.render_episode(renderer, ep, job["frames"], job["gb"], job["static"],
                                                      str(refs_dir))
                    info.update(refs_s=round(t1 - t0, 1), refs=summary)
                    self.write_q.put(dict(key=key, copy=k, out=out, info=info, job=job))
                except Exception:
                    self.fail(key, stage, traceback.format_exc())
                    break
            job["frames"] = job["gb"] = job["step0"] = None
            if renderer is not None:
                try:
                    renderer.release()
                except Exception:
                    pass
                n_pad = -(-ep.T // 64) * 64
                if self.a.recycle_after_frames and n_pad >= self.a.recycle_after_frames:
                    self.recycle = True
        self.write_q.put(None)

    # -------------------------------------------------------------------------------------------- writer thread
    def write_loop(self):
        from . import dataset, render
        while True:
            w = self.write_q.get()
            if w is None:
                break
            key, k, job = w["key"], w["copy"], w["job"]
            with self.lock:
                if key not in self.pending:
                    continue
            try:
                t0 = time.time()
                ep = job["ep"]
                if w["out"] is not None:
                    dst = self.root / f"copy{k}" / key
                    rendered = set()
                    for cam in ep.cameras:
                        src = ep.video_path(cam)
                        render.write_mp4(w["out"][cam], dst / src.name, dataset.video_rate(src), crf=self.a.crf)
                        rendered.add(src.name)
                    for f in ep.dir.iterdir():                     # h5, records, videos that were not re-rendered
                        if f.is_file() and f.name not in rendered:
                            link_or_copy(f, dst / f.name, self.a.files)
                    if self.a.link_extras and (ep.dir / "extras").is_dir():
                        for f in (ep.dir / "extras").rglob("*"):
                            if f.is_file():
                                link_or_copy(f, dst / f.relative_to(ep.dir), self.a.files)
                w["info"]["write_s"] = round(time.time() - t0, 1)
                with self.lock:
                    p = self.pending.get(key)
                    if p is None:
                        continue
                    p["copies"][k] = w["info"]
                    p["left"].discard(k)
                    finished = not p["left"]
                if finished:
                    self.finish(key, job)
            except Exception:
                self.fail(key, f"write c{k}", traceback.format_exc())
            finally:
                w["out"] = None

    def finish(self, key: str, job: dict) -> None:
        with self.lock:
            p = self.pending.pop(key)
        ep = job["ep"]
        doc = dict(key=key, subset=job["ref"].subset, source=str(ep.dir), seed=ep.seed, frames=ep.T, prompt=ep.prompt,
                   cameras=ep.cameras, videos={c: ep.cams[c]["video"] for c in ep.cameras}, h5=ep.h5_path.name,
                   static=job["static"], instances=job["instances"], timing=job["timing"],
                   copies=p["copies"], refs_only=bool(self.a.refs_only), worker=self.a.worker,
                   host=socket.gethostname(), wall_s=round(time.time() - job["t_start"], 1), t=now())
        write_json(self.root / ("_refs_done" if self.a.refs_only else "_done") / f"{key}.json", doc)
        with open(self.qa, "a") as f:
            f.write(json.dumps(dict(key=key, frames=ep.T, wall_s=doc["wall_s"], timing=job["timing"],
                                    copies={c: {k: v for k, v in i.items() if k in (
                                        "ms_per_camera_frame", "render_s", "refs_s", "write_s", "padded_to",
                                        "gpu_peak_gib")}
                                            for c, i in p["copies"].items()})) + "\n")
        self.claims.release(key)
        with self.lock:
            self.stats["done"] += 1
        ms = [i.get("ms_per_camera_frame") for i in p["copies"].values()]
        log(f"[done] {key} T {ep.T} wall {doc['wall_s']} s timing {job['timing']} ms/camera-frame {ms} "
            f"total {self.stats['done']}")

    def run(self) -> int:
        import torch
        from . import refgen, render
        t0 = time.time()
        robot_refs = self.a.robot_refs or self.preset.robot_photos_dir()
        if robot_refs and robot_refs.lower() != "none":
            self.robot_photos = refgen.load_robot_photos(robot_refs)
            log(f"[robot photos] {len(self.robot_photos)} from {robot_refs}")
        else:
            log("[robot photos] none: the robot reference is cut from an edited scene frame")
        renderer = None
        if not self.a.refs_only:
            renderer = render.make_renderer(self.a.renderer, model=self.a.model, flux=self.a.flux, speed=self.a.speed,
                                            log=log)
        pipe = None if self.a.refs_from else refgen.load_editor(self.a.editor)
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        log(f"[worker {self.a.worker}/{self.a.n_workers}] {len(self.episodes)} episodes in the list, copies "
            f"{self.copies}, models loaded in {time.time() - t0:.0f} s, {gpu}")
        prep = threading.Thread(target=self.prep_loop, daemon=True)
        writer = threading.Thread(target=self.write_loop, daemon=True)
        prep.start()
        writer.start()
        self.gpu_loop(renderer, pipe)
        writer.join()
        log(f"[worker {self.a.worker}] finished: {self.stats}" + (" (recycling)" if self.recycle else ""))
        return RECYCLE_EXIT if self.recycle and not self.stopped() else 0


# ------------------------------------------------------------------------------------------------ local launcher
def gpu_list(spec: str) -> list:
    if spec and spec != "all":
        return [int(x) for x in spec.split(",") if x != ""]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        n = sum(1 for line in out.splitlines() if line.startswith("GPU "))
    except Exception:
        n = 0
    if n == 0:
        import torch
        n = torch.cuda.device_count()
    if n == 0:
        raise RuntimeError("no GPU found")
    return list(range(n))


def launch(a, worker_argv: list) -> int:
    """One worker process per GPU on this machine; a worker that crashes is restarted (up to ``--max-restarts``
    times), one that asks to be recycled is always restarted.  Returns when every worker has finished."""
    root = Path(a.out)
    (root / "_logs").mkdir(parents=True, exist_ok=True)
    gpus = gpu_list(a.gpus)
    n_workers = a.n_workers or len(gpus)
    procs, restarts = {}, {}

    def start(i, gpu):
        w = a.worker_offset + i
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu))
        env.setdefault("MUJOCO_GL", "egl")
        env.setdefault("PYOPENGL_PLATFORM", "egl")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        repo = str(Path(__file__).resolve().parent.parent)            # so that "-m rerender" resolves from any cwd
        env["PYTHONPATH"] = repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        logf = open(root / "_logs" / f"worker{w}.log", "a")
        cmd = [sys.executable, "-m", "rerender", "worker", "--worker", str(w), "--n-workers", str(n_workers)] + worker_argv
        p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        log(f"[run] worker {w} on GPU {gpu}: pid {p.pid}, log {root / '_logs' / f'worker{w}.log'}")
        return p, logf

    for i, gpu in enumerate(gpus):
        procs[i] = (gpu,) + start(i, gpu)
        restarts[i] = 0

    terminated = []

    def on_term(*_):
        # this machine is going away (e.g. preempted): end its workers only; their claims are freed when a worker with
        # the same index starts again, or taken over by others after --stale-h.  The STOP file stops every
        # machine and is written by hand only.
        terminated.append(True)
        for _, p, _ in procs.values():
            p.terminate()
        log("[run] SIGTERM: workers terminated")

    signal.signal(signal.SIGTERM, on_term)
    rc = 0
    while procs and not terminated:
        time.sleep(5)
        for i in list(procs):
            gpu, p, logf = procs[i]
            code = p.poll()
            if code is None:
                continue
            logf.close()
            stop = (root / "_control" / "STOP").exists()
            if code == 0 or stop:
                log(f"[run] worker {a.worker_offset + i} exited ({code})")
                del procs[i]
                rc = rc or (code if code not in (0, RECYCLE_EXIT) else 0)
            elif code == RECYCLE_EXIT or restarts[i] < a.max_restarts:
                if code != RECYCLE_EXIT:
                    restarts[i] += 1
                log(f"[run] worker {a.worker_offset + i} exited ({code}), restarting")
                procs[i] = (gpu,) + start(i, gpu)
            else:
                log(f"[run] worker {a.worker_offset + i} exited ({code}) after {restarts[i]} restarts: giving up")
                del procs[i]
                rc = code
    if terminated:
        for _, p, logf in procs.values():
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
            logf.close()
        return 143
    return rc


def status(root: str) -> dict:
    r = Path(root)
    done = list((r / "_done").glob("*.json"))
    failed = list((r / "_failed").glob("*.json"))
    claims = list((r / "_claims").glob("*.claim"))
    frames, render_s, ncf, peak = 0, 0.0, 0, 0.0
    for f in done:
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        frames += d.get("frames", 0)
        for c in d.get("copies", {}).values():
            if c.get("render_s") and c.get("padded_to"):
                render_s += c["render_s"]
                ncf += c["padded_to"] * len(d.get("cameras", []) or [1])
            peak = max(peak, c.get("gpu_peak_gib") or 0.0)
    fails = []
    for f in failed:
        try:
            d = json.loads(f.read_text())
            fails.append(dict(key=d["key"], stage=d.get("stage"), tries=d.get("tries"),
                              error=(d.get("error") or "").strip().splitlines()[-1:]))
        except Exception:
            pass
    return dict(done=len(done), frames_done=frames, failed=len(failed), in_progress=len(claims),
                ms_per_camera_frame=round(1000 * render_s / ncf, 1) if ncf else None, gpu_peak_gib=peak or None,
                stop_file=(r / "_control" / "STOP").exists(), failures=fails[:20])
