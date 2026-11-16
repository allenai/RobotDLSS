"""Where the model files come from: a local folder or the Hugging Face Hub."""
from __future__ import annotations

import os

MODEL_REPO = "allenai/RobotDLSS"
FLUX_REPO = "black-forest-labs/FLUX.2-klein-4B"
MODEL_FILES = ["config.json", "model.safetensors"]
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
