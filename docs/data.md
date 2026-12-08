# The RobotDLSS-MolmoSpaces dataset

After this page you know what the dataset contains, can download a few houses of it, and know where the full
description is.

Dataset: [`allenai/RobotDLSS-MolmoSpaces`](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces) on the
Hugging Face Hub. The dataset card there is the complete reference; this page is a summary.

## What it is

The MolmoBot pick-and-place demonstrations (source:
[`allenai/molmobot-data`](https://huggingface.co/datasets/allenai/molmobot-data), config
`FrankaPickAndPlaceOmniCamConfig`), with the camera frames re-rendered from simulation to a realistic appearance by
RobotDLSS. Actions, states and file names are those of the source data, so it replaces the simulator frames when
training a MolmoBot policy for a real robot.

| item | value |
|---|---|
| episodes | 521,555 (516,131 train + 5,424 held-out `val`) from 91,756 houses |
| appearance copies | 2 per episode (`appearance_0`, `appearance_1`): same motion, independently drawn look |
| cameras | 2 per copy: external `randomized_zed2_analogue_1` and wrist `wrist_camera_zed_mini` |
| video | H.264, 624 x 352, same file names and frame counts as the source |
| trajectories | the original `trajectories_*.h5` files, unmodified |
| size | about 1.26 TB |
| reference examples | for a 1 % sample of the episodes: all reference images, masks and the simulator views they were made from |

How it was made: each episode was replayed in the MolmoSpaces simulator to obtain depth and instance segmentation
for both cameras. For each appearance copy, seven reference images were prepared: three views of the scene at the
first step, edited to the drawn appearance with FLUX.2 [klein] 4B; three object close-ups; one photo of a real
Franka FR3 with a Robotiq 2F-85 gripper. RobotDLSS then rendered both cameras jointly. The recipe for the references
is described in [references.md](https://allenai.github.io/RobotDLSS/docs/references.md#references-without-real-photos).

## Things to know before using it

- **Effective resolution is 448 x 256**, upsampled to 624 x 352.
- **Effective frame rate is 7.5 fps.** Files keep the original frame count and 15 fps timing, but only even frames
  were rendered; every odd frame repeats the frame before it.
- **Only two of the six sensors are included.** The h5 files still name the videos of the other four sensors; those
  files are not in this dataset. Configure the loader to read only the two cameras above.
- **Not every trajectory of an h5 file is released** (about 4 % were dropped by a replay check). Use the episode
  index or the `valid_trajectory_index.json` that `tools/extract.py` writes.
- **`val` is this dataset's own held-out split**, taken from the source's train split.
- The dataset is meant for policies that run on real cameras. It is not a better training set for evaluation in
  simulation; the dataset card gives the numbers for both.

## Structure

```text
trajectories/{train,val}_shards/<NNNNN>.tar     h5 files, stored once
appearance_0/{train,val}_shards/<NNNNN>.tar     mp4s of copy 0
appearance_1/{train,val}_shards/<NNNNN>.tar     mp4s of copy 1
<family>/{train,val}_pkgs-*.parquet             byte offsets of every house package
refs_sample/shards/<NNNNN>.tar                  reference-image examples (1 %)
index/episodes/{train,val}-*.parquet            one row per episode
index/files.parquet, index/shards.parquet       sizes and sha256
index/summary.json                              totals and quality aggregates
records/appearance_<c>/<split>-<NNNNN>.parquet  full render record per episode
tools/download.py  tools/extract.py  tools/verify.py
```

A shard is a plain tar. Each member is one house, `part<k>_house_<i>.tar.zst`. The same shard id holds the same
houses in `trajectories/`, `appearance_0/` and `appearance_1/`. The package tables give byte offsets, so one house
can be fetched with one HTTP range request.

The episode index has one row per episode: location, task text, and for each copy the drawn appearance, replay
fidelity, reference checks and render facts.

```python
from datasets import load_dataset

episodes = load_dataset("allenai/RobotDLSS-MolmoSpaces", "episodes", split="val")
print(episodes[0]["key"], episodes[0]["task"])
```

## Download a few houses

```bash
uv pip install huggingface_hub pyarrow zstandard requests

# the tools
hf download allenai/RobotDLSS-MolmoSpaces --repo-type dataset --include "tools/*" --local-dir rdlss_molmospaces
cd rdlss_molmospaces

# 20 houses (about 250 MB), fetched with range requests, no shard download
python tools/extract.py --remote --out data --max-houses 20
```

Larger parts:

```bash
python tools/download.py --out repo --split val          # see --help: --families, --part, --max-shards
python tools/extract.py  --repo repo --out data
python tools/verify.py   --repo repo --data data         # sha256 of every extracted file
```

`extract.py` restores one tree per appearance copy in the layout the MolmoBot loader reads:

```text
data/appearance_0/part0/train/house_123/trajectories_batch_5_of_20.h5
data/appearance_0/part0/train/house_123/episode_00000000_randomized_zed2_analogue_1_batch_5_of_20.mp4
data/appearance_0/part0/train/house_123/episode_00000000_wrist_camera_zed_mini_batch_5_of_20.mp4
data/appearance_0/part0/train/valid_trajectory_index.json
data/appearance_1/...                           the second copy, same structure
```

## Reference examples

`refs_sample/` shows the whole chain for 1 % of the episodes: simulator view, edited reference images with id maps
and masks, `refs.json`. Use them as worked examples for [references.md](https://allenai.github.io/RobotDLSS/docs/references.md).

## Licence

Open Data Commons Attribution License (ODC-BY) 1.0, the licence of the source data; attribute both datasets. Some
scenes contain assets under non-commercial licences; the dataset card explains how to filter them. Please also cite
MolmoBot and MolmoSpaces, the source of the trajectories.

DLSS is a trademark of NVIDIA Corporation. This project is not affiliated with or endorsed by NVIDIA.

## Related pages

- How the references were generated: [references.md](https://allenai.github.io/RobotDLSS/docs/references.md#references-without-real-photos)
- Rendering your own data: [quickstart.md](https://allenai.github.io/RobotDLSS/docs/quickstart.md)
