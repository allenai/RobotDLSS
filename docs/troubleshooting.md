# Troubleshooting

After this page you can resolve the common install, GPU, compile, memory and Hub errors.

Start with:

```bash
python -m robotdlss info
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
```

Wrong-looking output without an error is covered in [tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md) and the symptom table of
[inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#symptoms-and-causes).

## Install

| error or symptom | cause and fix |
|---|---|
| `robotdlss: command not found` | the virtual environment is not active, or the package is not installed. `source .venv/bin/activate`, or use `python -m robotdlss` |
| `ModuleNotFoundError: No module named 'robotdlss'` | run `uv pip install -e ".[video]"` from the repository root, inside the environment |
| `info` prints `torch is not installed` | `uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129` |
| `info` prints `cuda available False` | CPU-only torch build, no GPU, or a driver problem. Reinstall torch from the `cu129` index; check `nvidia-smi` |
| `info` prints `<package>: not installed` for `diffusers`, `transformers`, `peft` or `safetensors` | incomplete install: `uv pip install -e ".[video]"` again |
| `info` prints `triton: not installed` | Triton comes with the Linux CUDA builds of torch and is needed for `speed="fast"` only. Reinstall torch from the `cu129` index, or use `balanced` |
| `info` prints `av: not installed` | optional; without it results are written as PNG frames instead of mp4. Install the extra: `uv pip install -e ".[video]"`, or `uv pip install av` |
| errors inside `transformers` after an upgrade, or `info` shows transformers 5.x | transformers below 5 is required for now: `uv pip install "transformers>=4.57,<5"` |
| `git` asks for a password or fails with `Repository not found` during `uv pip install "robotdlss[video] @ git+https://..."` | a typo in the URL: it is `https://github.com/allenai/RobotDLSS`. Without git access from this machine, clone or download the repository elsewhere and install from the folder |
| `ImportError: libGL.so.1` when importing `cv2` | another package installed the non-headless OpenCV over the headless one: `uv pip uninstall opencv-python && uv pip install --reinstall opencv-python-headless` |

Tested versions: Python 3.12, torch 2.13.0 (`cu129`), triton 3.7.1, diffusers 0.39.0, transformers 4.57.6,
peft 0.21.0. The package accepts Python 3.10 or newer and torch 2.6 or newer; when something fails inside these
libraries, try the tested versions first.

## Hub access and downloads

| error pattern | cause and fix |
|---|---|
| `401 Client Error`, `RepositoryNotFoundError` or `Repository Not Found` for `allenai/RobotDLSS` | a typo in the repository id, or an invalid or expired token: the repositories are public and need no login, but a bad token is still sent. `unset HF_TOKEN` or run `hf auth logout`, then retry |
| `GatedRepoError` or `403` for `black-forest-labs/FLUX.2-klein-4B` | open the model page on the Hub with the same account and accept its terms |
| `FileNotFoundError: RobotDLSS model files not found: [...]` | `--model` / `model=` is a local folder without `config.json` and `model.safetensors` |
| `FileNotFoundError: <folder>: no transformer/ folder (expected a diffusers layout of FLUX.2 [klein] 4B)` | `--flux` / `flux=` is a local folder that is not the diffusers layout; it needs `transformer/`, `vae/`, `scheduler/` |
| download stalls or the disk fills up | about 13 GB go to the Hugging Face cache; `robotdlss info` prints the folder. Set `HF_HOME=/path/with/space` before the first run |
| `examples/lab_clip` does not exist | the example clip is not in the git repository: `hf download allenai/RobotDLSS examples/lab_clip.tar --local-dir .` then `tar xf examples/lab_clip.tar -C examples/` |
| no network on the GPU machine | download elsewhere and pass local folders ([python-api.md](https://allenai.github.io/RobotDLSS/docs/python-api.md#robotdlsshub)) |

Never paste a token into a chat or commit it to a file. `hf auth login` stores it for you.

## Loading the weights

| error pattern | cause and fix |
|---|---|
| `RuntimeError: weights do not match the model: N missing / M unexpected keys, e.g. ...` | code and weights are from different releases, for example a package older than 0.2.0 with the current weights (the unexpected keys start with `generator.mem_`, the long-term memory). Update the repository (`git pull`, then `pip install -e .`) and do not pin an old `revision` |
| `RuntimeError: conditioning tokens (...) do not fit the head (...)` | same cause |
| `ValueError: speed 'x': one of ('fast', 'balanced', 'exact', 'reference')` | typo in `speed` |

## GPU and compilation

| error or symptom | cause and fix |
|---|---|
| the first clip takes minutes with `speed="fast"` | expected: `torch.compile` (about 3 minutes for the example clip). Compilation runs on the CPU: on a machine whose CPUs are busy with other jobs it took 30 minutes in our tests. Use `speed="balanced"` for tests, and reserve CPU cores for the job on shared clusters |
| every clip takes minutes with `fast` | each clip has a new layout (size, number of cameras, references, length). Keep them fixed ([tips.md](https://allenai.github.io/RobotDLSS/docs/tips.md#batch-rendering-with-speedfast)), or use `balanced` |
| `fast` becomes slow after a few clips with different layouts (torch may print recompilation warnings) | the per-process limit of compiled variants is reached. One layout per process |
| `RuntimeError: CUDA error: device kernel image is invalid` on a Blackwell GPU | NVIDIA driver older than 580 with a CUDA 13 assembler. The package pins Triton's bundled CUDA 12 `ptxas` automatically (log line `[robotdlss] Triton ptxas pinned to ...`). If the line is missing, set `TRITON_PTXAS_BLACKWELL_PATH` to `<site-packages>/triton/backends/nvidia/bin/ptxas`, and set `TORCH_DISABLE_NATIVE_JIT=1` |
| compilation fails or hangs in `torch.compile` / Triton | run with `speed="balanced"` to confirm the rest works; then check the torch and triton versions |
| results differ slightly between GPUs or between `fast` and `reference` | expected: about 54 dB PSNR or more between paths on short clips, about 45 dB after several hundred streamed frames; not bit-identical across GPU models |

## Memory

| error or symptom | cause and fix |
|---|---|
| `torch.OutOfMemoryError: CUDA out of memory` | one camera at 448 x 256 needs about 17 GiB. Lower `short_side`, render fewer cameras per call, free the GPU (`nvidia-smi`), or use a larger GPU |
| out of memory only at `short_side=512` or with 3 cameras | expected on 24 GB cards; use 256 or 384, or split the cameras |
| the process is killed while loading a clip (host memory) | the whole clip is held in RAM. Use a machine with more RAM, or split the episode into shorter clips (each clip then starts with an empty long-term memory) or use `--max-frames` |

## Clip folder and references

| error pattern | cause and fix |
|---|---|
| `ValueError: .../clip.json: format must be 'robotdlss-clip-v1', got ...` | set `"format": "robotdlss-clip-v1"` |
| `FileNotFoundError: .../cameras/<name>: neither rgb/ nor rgb.mp4` | the camera name in `clip.json` has no folder, or the folder has no frames |
| `FileNotFoundError: .../rgb: no png / jpg frames` | wrong extension or empty folder |
| `ValueError: camera X: N frames, the first camera has T` | all cameras need the same number of frames |
| `ValueError: all views of one render call must have the same number of frames` | the same, in Python |
| `ValueError: view names must be unique: [...]` | give every `View` its own `name` |
| `ValueError: cam_to_world must be (4, 4) or (T, 4, 4), got ...` | wrong pose array shape, or a pose array with another length than the frames |
| `ValueError: convention 'x': 'opencv' or 'opengl'` | fix `convention` in `clip.json` or in the call |
| `ValueError: a camera_of photo must have the camera's aspect: ...` during `render` | crop the photo to the camera's aspect ratio (within 1 %); `robotdlss check <clip>` reports it as a `PROBLEM` beforehand |
| an aligned photo has no effect, no error | its `camera_of` names a camera that is not in this call, or a moving camera, so it is used as a scene overview. See `refs_without_their_camera` in `render_info.json`; fix the name or the camera's `static` flag |
| `ValueError: camera X: instance ids must be in 0..255, got ...` from `save_clip` | map the simulator's ids to 0, 1, 10..254, 255 before saving ([inputs.md](https://allenai.github.io/RobotDLSS/docs/inputs.md#instance-ids)) |
| `KeyError: 'kind'` or `KeyError: 'file'` | every entry of `refs.json` needs `file` and `kind` |
| `TypeError: render_clip takes [...] from the clip folder; do not pass them` | `times`, `convention` and `return_info` come from `clip.json`; remove them from the `render_clip` call |
| `robotdlss render` stops with `fix the problems above` | run `robotdlss check <clip>` and fix every `PROBLEM` ([cli.md](https://allenai.github.io/RobotDLSS/docs/cli.md#robotdlss-check)) |

## Still stuck

Collect this before opening an issue: the output of `python -m robotdlss info`, the output of
`robotdlss check <clip>`, `check.jpg`, `render_info.json`, the full error text, and one input frame with the matching
output frame.
