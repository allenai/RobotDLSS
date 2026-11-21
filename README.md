<p align="center">
  <a href="https://allenai.org"><img src="docs/assets/ai2_logo.svg" alt="Ai2 (Allen Institute for AI)" height="44"></a>
</p>

# RobotDLSS: Sim-to-Real Rendering from Reference Images

RobotDLSS turns a simulated robot video into photorealistic frames that are pixel-aligned with the simulation.
Inputs: the simulator's RGB (plus optional depth, instance ids and camera poses) and 1 to 8 reference photos of the
target scene, robot and objects.
One forward step per frame: 14.5 FPS of model computation on one H100 at 448 x 256.
Uses: turning simulated demonstrations into realistic training data for robot policies, and evaluating real-robot
policies in simulation.
This repository holds the inference code. The weights and a re-rendered dataset are on the Hugging Face Hub.

![Simulated input, reference photos and the RobotDLSS output](docs/assets/teaser.jpg)

Paper (arXiv link: coming soon) | [Project page](https://automatic-funicular-2my1k2w.pages.github.io/) (private for now) |
[Docs](docs/quickstart.md) |
[Model](https://huggingface.co/allenai/RobotDLSS) |
[Dataset](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces)

Xinyu Zhang<sup>1</sup>, Tobias Jülg<sup>2</sup>, Naman Shah<sup>1</sup>, Max Argus<sup>1</sup>, Jason Lee<sup>3</sup>,
Winson Han<sup>1</sup>, Sumeet Batra<sup>1</sup>, Rohun Tripathi<sup>1</sup>, Jiafei Duan<sup>4</sup>,
Dieter Fox<sup>1</sup>

<sup>1</sup>Allen Institute for AI, <sup>2</sup>University of Technology Nuremberg, <sup>3</sup>Stanford University,
<sup>4</sup>National University of Singapore

## Use it with your coding agent

Clone this repository, open it in your coding agent (Claude Code or similar) and paste:

```text
Read docs/quickstart.md in this repository and follow the instructions to render my first simulated clip with RobotDLSS.
```

The docs are plain Markdown, one task per page, with an index in [docs/llms.txt](docs/llms.txt).
A Claude Code skill is in [skills/robotdlss/SKILL.md](skills/robotdlss/SKILL.md); copy the folder to
`.claude/skills/robotdlss/` in your own project to make it available there.

## Install

With `uv`, from a clone (recommended: the docs and examples are then on disk for you and your agent):

```bash
git clone https://github.com/allenai/RobotDLSS.git
cd RobotDLSS
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
uv pip install -e ".[video]"
```

With `pip`:

```bash
git clone https://github.com/allenai/RobotDLSS.git
cd RobotDLSS
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
pip install -e ".[video]"
```

Without a clone, into an existing environment (the repository is private for now, so git needs your credentials):

```bash
uv pip install "robotdlss[video] @ git+https://github.com/allenai/RobotDLSS"
```

The extra `video` installs PyAV for mp4 output; without it results are written as PNG frames. The torch line installs
the tested build (2.13, CUDA 12.9); skip it to keep a torch you already have (2.6 or newer).

Log in to the Hugging Face Hub once, in your own terminal (the model repository is private for now):

```bash
hf auth login
```

Check the installation:

```bash
python -m robotdlss info
```

The first render downloads the RobotDLSS weights (about 4.8 GB) and the transformer and VAE of FLUX.2 [klein] 4B
(about 8 GB). The FLUX.2 text encoder is not needed and is not downloaded.

## Render

The example clip is stored in the model repository. Download and unpack it (3 cameras `front`, `side`, `gripper`;
32 frames at 25 fps; 896 x 512; 8 references):

```bash
hf download allenai/RobotDLSS examples/lab_clip.tar --local-dir .
tar xf examples/lab_clip.tar -C examples/
```

Command line (`robotdlss ...` and `python -m robotdlss ...` are the same program):

```bash
robotdlss render examples/lab_clip --out out/lab_clip --speed balanced
```

Python:

```python
from robotdlss import RobotDLSS, View

model = RobotDLSS.from_pretrained(speed="balanced")   # "fast" for batch rendering
out = model.render(
    views=[View(rgb=rgb, depth=depth, ids=ids, focal=fx, cam_to_world=c2w, static=True, name="front")],
    references="my_clip/refs",                        # a folder with refs.json and the photos
    fps=15,
    convention="opencv",                              # or "opengl" (MuJoCo cam_xmat)
)
frames = out["front"]                                 # (T, 256, w, 3) uint8
```

`rgb` is `(T, H, W, 3)` uint8, `depth` is `(T, H, W)` planar depth in metres, `ids` is `(T, H, W)` uint8 instance
ids. The exact formats are in [docs/inputs.md](docs/inputs.md); the reference photos are described in
[docs/references.md](docs/references.md).

## Documentation

| page | what it covers |
|---|---|
| [docs/quickstart.md](docs/quickstart.md) | first render, with a coding agent or by hand |
| [docs/inputs.md](docs/inputs.md) | the clip folder, the `View` fields, export recipes for MuJoCo, Isaac Lab, ManiSkill |
| [docs/references.md](docs/references.md) | taking, labelling and listing reference photos (`refs.json`) |
| [docs/tips.md](docs/tips.md) | failure modes ordered by impact, throughput rules, limits of the model |
| [docs/python-api.md](docs/python-api.md) | every public function and parameter |
| [docs/cli.md](docs/cli.md) | `robotdlss render`, `check`, `info` |
| [docs/data.md](docs/data.md) | the re-rendered MolmoSpaces dataset |
| [docs/troubleshooting.md](docs/troubleshooting.md) | install, GPU, compile, memory and Hub problems |
| [examples/README.md](examples/README.md) | runnable scripts, including a MuJoCo exporter |

## Requirements

| item | requirement |
|---|---|
| GPU | one NVIDIA GPU; about 17 GiB of GPU memory for one camera at 448 x 256; a 24 GB card or larger recommended |
| GPUs tested | H100 with this package; B200 and A100 with the same model code before it was packaged |
| OS | Linux |
| Python | 3.10 or newer; 3.12 tested |
| PyTorch | 2.13.0, CUDA 12.9 build (`cu129`) tested |
| Other libraries | tested with diffusers 0.39.0, transformers 4.57.6, peft 0.21.0; transformers below 5 is required for now |
| Disk | about 13 GB for the model files (Hugging Face cache) |
| Blackwell GPUs (for example B200) with NVIDIA driver older than 580 | supported; the package pins Triton's `ptxas` automatically; set `TORCH_DISABLE_NATIVE_JIT=1` |

There is no CPU mode for practical use. `robotdlss check` and `robotdlss info` run without a GPU.

## Speed

Measured on one H100, one camera, 448 x 256, 8 reference photos, after warm-up.

| speed setting | mode | model computation only (the paper's protocol) | through `render()` |
|---|---|---|---|
| `fast` (CUDA graphs + `torch.compile`) | streamed video (`temporal=True`, the default) | 14.5 FPS | 13 FPS |
| `fast` | independent frames (`temporal=False`) | 16.9 FPS | 15 FPS |
| `balanced` (CUDA graphs only) | streamed video | - | 9.3 FPS |
| `reference` (plain PyTorch) | streamed video | 4.3 FPS | 4.0 FPS |

The `render()` column is the GPU part of one call on a 128-frame clip: the model plus the copies to and from the GPU.
Three cameras rendered jointly at short side 256 take about 52 ms per camera-frame with `fast` (19 camera-frames per
second) and 75 ms with `balanced`.
Peak GPU memory for a 128-frame clip: 16.5 GiB for one camera, 27.7 GiB for three cameras.

Input preparation on the CPU (image resize, surface normals from depth) is extra: about 26 ms per camera-frame for
896 x 512 inputs. Pass the simulator's normals to skip the most expensive part.
The first clip of each new layout warms up: 1 to 3 minutes with `fast` (about 3 minutes for the 3-camera example
clip in a new environment) and 10 to 40 seconds with `balanced`.
See [docs/tips.md](docs/tips.md#batch-rendering-with-speedfast) before a large batch job.

## What is released

- Inference code: this repository.
- Weights: [`allenai/RobotDLSS`](https://huggingface.co/allenai/RobotDLSS).
- Data: [`allenai/RobotDLSS-MolmoSpaces`](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces), pick-and-place
  demonstrations re-rendered with RobotDLSS ([docs/data.md](docs/data.md)).

Training code is not released.

## Repository layout

| path | content |
|---|---|
| `robotdlss/` | the public API: `api.py` (`RobotDLSS`, `View`), `clip.py` (clip folders), `cli.py` (command line), `hub.py` (model files) |
| `robotdlss/_core/` | the network and the fast path. Extracted automatically from our research code and reduced to the paths that inference uses; code paths outside the tested inference modes raise `NotImplementedError` |
| `docs/` | the documentation, plain Markdown, with `llms.txt` |
| `examples/` | example scripts; the example clip is unpacked here |
| `skills/` | a Claude Code skill |
| `tests/` | tests |

Use the public API only. Names inside `robotdlss/_core/` may change without notice.

## Citation

```bibtex
@article{zhang2027robotdlss,
  title  = {RobotDLSS: Sim-to-Real Rendering from Reference Images},
  author = {Zhang, Xinyu and J{\"u}lg, Tobias and Shah, Naman and Argus, Max and Lee, Jason and Han, Winson and
            Batra, Sumeet and Tripathi, Rohun and Duan, Jiafei and Fox, Dieter},
  year   = {2027}
}
```

## Licence and notices

Research use; see `LICENSE` and `NOTICE`. The licence texts are not final.

- The dependencies are not part of this repository; you install them as requirements.
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) lists them with their licences and notices.
- The weights include a fine-tuned DINOv3 ViT-L backbone. The DINOv3 License applies to that part.
- FLUX.2 [klein] 4B is downloaded from its own repository
  ([`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)) and is licensed
  under Apache-2.0.
- The dataset has its own licence; see its dataset card.

DLSS is a trademark of NVIDIA Corporation. This project is not affiliated with or endorsed by NVIDIA.
