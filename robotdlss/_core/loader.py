"""Build the RobotDLSS network from its configuration, load the released weights, and install the fast path."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import torch

from . import fast as FA
from . import trunk as TRUNK
from . import model_head as MHEAD
from . import model as MODEL
from . import layers as M
from . import stream as S

SPEEDS = {
    "reference": None,
    "exact": dict(graphs=False),
    "balanced": dict(graphs=True),
    "fast": dict(graphs=True, compile_blocks="default", compile_flux="default"),
}
_TYPES = {"model": M.ModelConfig, "trunk": TRUNK.TrunkConfig, "head": MHEAD.HeadConfig}


def _decode(o):
    if isinstance(o, dict):
        if "__tuple__" in o:
            return tuple(_decode(v) for v in o["__tuple__"])
        return {k: _decode(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_decode(v) for v in o]
    return o


def _section(config: dict, key: str):
    doc = _decode(config[key])
    cls = _TYPES.get(key)
    if cls is None:
        return doc
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in doc.items() if k in known})


def build_model(config: dict, flux_dir: str) -> torch.nn.Module:
    """The network of a configuration document (``config.json`` of the model repository).  ``flux_dir``: a local
    diffusers folder of FLUX.2 [klein] 4B (``transformer/``, ``vae/``, ``scheduler/``); its frozen weights are read
    from there, everything trained comes from the RobotDLSS weights file."""
    torch.backends.cuda.enable_cudnn_sdp(False)
    model_cfg, trunk, head, stream = (_section(config, k) for k in ("model", "trunk", "head", "stream"))
    head.generator = dict(head.generator, path=str(flux_dir), empty_prompt=None)
    head.trunk_init = ""
    return MODEL.RobotDLSSModel(model_cfg, trunk, head, stream, load_trunk=False)


def load_weights(model: torch.nn.Module, path: str) -> dict:
    """Strict load of the released weights (EMA).  The file holds every trained tensor and the 16 learned conditioning
    tokens of the rendering head (``generator.prompt_embeds``); FLUX.2's frozen weights are not in it."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    sd = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = dict(f.metadata() or {})
    if "generator.prompt_embeds" in sd:
        prompt = sd.pop("generator.prompt_embeds").float()
    else:  # a training export: base + rms * delta
        base, rms, delta = (sd.pop(f"generator.{k}").float() for k in ("text_base", "text_rms", "text_delta"))
        prompt = base + rms * delta
    gen = model.generator
    if prompt.shape[1:] != gen.prompt_embeds.shape[1:]:
        raise RuntimeError(
            f"conditioning tokens {tuple(prompt.shape)} do not fit the head {tuple(gen.prompt_embeds.shape)}"
        )
    gen.prompt_embeds = prompt.to(gen.prompt_embeds.dtype)
    want = set(model.state_dict().keys())
    extra, missing = set(sd) - want, want - set(sd)
    if extra or missing:
        # transformers 5.x nests the ViT layers one level deeper (vit.layer.* -> vit.model.layer.*): same tensors
        ren = {}
        for k in extra:
            for a, b in ((".vit.", ".vit.model."), (".vit.model.", ".vit.")):
                if a in k and k.replace(a, b, 1) in missing:
                    ren[k] = k.replace(a, b, 1)
                    break
        if len(ren) != len(extra) or set(ren.values()) != missing:
            raise RuntimeError(
                f"weights do not match the model: {len(missing)} missing / {len(extra)} unexpected keys, e.g. "
                f"{sorted(missing)[:2]} / {sorted(extra)[:2]}"
            )
        sd = {ren.get(k, k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return meta


def load(config_path: str, weights_path: str, flux_dir: str, device: str = "cuda") -> tuple:
    config = json.loads(Path(config_path).read_text())
    model = build_model(config, flux_dir)
    meta = load_weights(model, weights_path)
    return model.to(torch.device(device)).eval(), meta


def make_fast(model, speed: str = "fast", log=print):
    """The execution path: "reference" (plain PyTorch), "exact" (caches, no graphs), "balanced" (+ CUDA graphs),
    "fast" (+ torch.compile; the first clip of every new size compiles for a few minutes)."""
    if speed not in SPEEDS:
        raise ValueError(f"speed {speed!r}: one of {list(SPEEDS)}")
    if SPEEDS[speed] is None:
        return None
    return FA.FastPath(model, FA.FastOptions(**SPEEDS[speed]), log=log)


@torch.no_grad()
def render(
    model, fast, batch: dict, times: list, temporal: bool = True, device=None, anchor_every_s=None, on_frame=None
) -> dict:
    """{view index: (T, 3, H, W) float in [0, 1] on the GPU}."""
    device = device or next(model.parameters()).device
    if fast is not None:
        return fast.render(
            batch,
            list(times),
            "R+A" if temporal else "R",
            device=device,
            anchor_every_s=anchor_every_s,
            on_frame=on_frame,
            keep_on_gpu=True,
        )
    return S.stream(
        model,
        batch,
        list(times),
        device,
        context=temporal,
        anchor_every_s=anchor_every_s,
        on_frame=on_frame,
        keep_on_gpu=True,
    )
