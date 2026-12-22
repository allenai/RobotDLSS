"""Where the model files come from: a local folder or the Hugging Face Hub."""
from __future__ import annotations

import os

MODEL_REPO = "allenai/RobotDLSS"
FLUX_REPO = "black-forest-labs/FLUX.2-klein-4B"
MODEL_FILES = ["config.json", "model.safetensors"]
DISTILLED = ("distilled-30", "distilled-50", "distilled-100")      # Hub subfolders of the model repository
FLUX_FILES = ["model_index.json", "transformer/*", "vae/*", "scheduler/*"]


def resolve_model(model: str = MODEL_REPO, revision: str | None = None) -> tuple:
    """-> (config.json path, model.safetensors path).  ``model``: a local folder or a Hub repository id."""
    if not os.path.isdir(model):
        from huggingface_hub import snapshot_download

        model = snapshot_download(model, revision=revision, allow_patterns=MODEL_FILES)
    paths = [os.path.join(model, f) for f in MODEL_FILES]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"RobotDLSS model files not found: {missing}")
    return tuple(paths)


def resolve_flux(flux: str = FLUX_REPO) -> str:
    """-> a local diffusers folder of FLUX.2 [klein] 4B (transformer, VAE, scheduler; the text encoder is not needed)."""
    if not os.path.isdir(flux):
        from huggingface_hub import snapshot_download

        flux = snapshot_download(flux, allow_patterns=FLUX_FILES)
    for sub in ("transformer", "vae", "scheduler"):
        if not os.path.isdir(os.path.join(flux, sub)):
            raise FileNotFoundError(f"{flux}: no {sub}/ folder (expected a diffusers layout of FLUX.2 [klein] 4B)")
    return flux


def resolve_distilled(model: str = MODEL_REPO, variant: str = "distilled-30", revision: str | None = None) -> str:
    """-> a local folder with ``config.json`` and ``model.safetensors`` of a distilled variant.  ``model``: a Hub
    repository id (the variant is its subfolder ``<variant>/``), a local copy of the repository (with that subfolder)
    or the variant's folder itself."""
    if variant not in DISTILLED:
        raise ValueError(f"variant {variant!r}: one of {DISTILLED}")
    if os.path.isdir(model):
        folder = os.path.join(model, variant) if os.path.isdir(os.path.join(model, variant)) else model
    else:
        from huggingface_hub import snapshot_download

        root = snapshot_download(model, revision=revision, allow_patterns=[f"{variant}/{f}" for f in MODEL_FILES])
        folder = os.path.join(root, variant)
    missing = [f for f in MODEL_FILES if not os.path.isfile(os.path.join(folder, f))]
    if missing:
        raise FileNotFoundError(f"RobotDLSS {variant} files not found in {folder}: {missing}")
    return folder
