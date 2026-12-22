"""Build a distilled model from its configuration and load its weights (``config.json`` + ``model.safetensors``).

The trunk is the full model's trunk class at the distilled sizes: the first ``backbone_layers`` DINOv3 layers (the
weights file holds the kept layers, renumbered), ``blocks`` trunk blocks with ``block_mlp`` MLP channels, and the
blocks without the two sub-layers whose gates are zero in the released full model (history reads and FiLM), which
the distilled weights do not carry.  The rendering head is flux.DistilledFlux; the encoder, decoder and upsampler
are parts.Encoder / Decoder / Upsampler.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os

import torch
import torch.nn as nn

from .. import layers as M
from .. import model_head as MHEAD
from .. import trunk as TRUNK
from . import parts as P
from .config import DistilledConfig
from .flux import DistilledFlux


class LeanBlock(TRUNK.V4Block):
    """The trunk block without its history and FiLM sub-layers."""

    def forward(self, x, context, offset=None):
        gate, norm, query = self.gates, self.norms, context.query
        summary = context.reference_summary
        x = x + gate["reference_summary"] * self.reference_summary_attention(
            norm["reference_summary"](x), summary.layout, rope=context.rope, keys=summary.tokens,
            key_rope=summary.key_rope)
        x = x + gate["frame"] * self.frame_attention(norm["frame"](x), context.frame_segments, rope=context.rope)
        x = x + gate["cross_view"] * self.cross_view_attention(norm["cross_view"](x), context.cross_view_segments,
                                                               rope=context.rope)
        strength = None if context.id_strength is None else context.id_strength[self.index]
        read, evidence = self.reference_detail_attention(norm["reference_detail"](x), context.reference_detail, query,
                                                         offset=offset, return_evidence=True, id_strength=strength)
        x = x + gate["reference_detail"] * read
        return x + gate["mlp"] * self.mlp(norm["mlp"](x)), evidence


def _lean(block: TRUNK.V4Block, mlp: int) -> None:
    block.__class__ = LeanBlock
    for name in ("history_attention", "film_scale_shift", "film_write"):
        if hasattr(block, name):
            delattr(block, name)
    for name in ("history", "film"):
        if name in block.norms:
            del block.norms[name]
        if name in block.gates:
            del block.gates[name]
    block.use_film = False
    d = block.mlp[0].in_features
    if mlp and mlp != block.mlp[0].out_features:
        block.mlp[0], block.mlp[2] = nn.Linear(d, mlp), nn.Linear(mlp, d)


def _decode(o):
    if isinstance(o, dict):
        if "__tuple__" in o:
            return tuple(_decode(v) for v in o["__tuple__"])
        return {k: _decode(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_decode(v) for v in o]
    return o


def _dataclass(cls, doc: dict):
    """A configuration dataclass from a section of the full model's configuration (as loader._section)."""
    doc = _decode(doc)
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in doc.items() if k in known})


def build_trunk(cfg: DistilledConfig) -> nn.Module:
    keep = cfg.trunk_keep
    model_cfg = _dataclass(M.ModelConfig, {k: v for k, v in cfg.model.items() if k != "decoder_layers"})
    model_cfg = dataclasses.replace(model_cfg, depth=int(keep["blocks"]), decoder_layers=())
    trunk_cfg = _dataclass(TRUNK.TrunkConfig, cfg.trunk)
    tr = MHEAD.TrunkCore(model_cfg, trunk_cfg, bool(keep.get("group_refs", True)))
    vit = tr.backbone.vit
    if vit is not None:
        owner = vit if hasattr(vit, "layer") else vit.model
        owner.layer = nn.ModuleList(list(owner.layer)[: int(keep["backbone_layers"])])
    for i, b in enumerate(tr.blocks):
        b.index = i
        _lean(b, int(keep.get("block_mlp") or 0))
    return tr


class DistilledNet(nn.Module):
    def __init__(self, cfg: DistilledConfig):
        super().__init__()
        self.config = cfg
        self.trunk = build_trunk(cfg)
        self.generator = DistilledFlux(cfg.flux, cfg.memory_reader if cfg.memory else None)
        parts = P.build(cfg.parts)
        self.encoder, self.decoder, self.refiner = parts["encoder"], parts["decoder"], parts["refiner"]
        self.parts_dtype = torch.float32
        self._precision = None

    def set_precision(self, dtype, fp8: bool = False, parts_float32: bool = False) -> None:
        """Weights of the trunk and the head cast to the autocast dtype; FP8 linears in the head's blocks (optional);
        the encoder / decoder / upsampler in ``dtype`` (or float32, as TensorRT reads them).  Once per model."""
        want = (dtype, bool(fp8), bool(parts_float32))
        if self._precision == want:
            return
        if self._precision is not None:
            raise RuntimeError("this model was already prepared for another speed setting: load it again")
        from .runtime import cast_weights

        if dtype != torch.float32:
            cast_weights(self.trunk, dtype)
            cast_weights(self.generator, dtype)
        if fp8:
            from .accel import install_fp8

            install_fp8(self.generator)
        self.parts_dtype = torch.float32 if parts_float32 else dtype
        for m in (self.encoder, self.decoder, self.refiner):
            if m is not None:
                m.to(self.parts_dtype)
        self._precision = want

    def stream(self, speed: str = "fast", log=print, **overrides):
        """A streaming runtime (runtime.DistilledStream) for one camera at a time."""
        from .runtime import DistilledStream, Options

        o = dataclasses.replace(Options.for_speed(speed, next(self.parameters()).device), **overrides)
        if self._precision is None:
            dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[o.dtype]
            self.set_precision(dt, fp8=o.fp8, parts_float32=o.tensorrt)
        return DistilledStream(self, o, log=log)


@contextlib.contextmanager
def _no_init():
    """Skip the random initialization of new layers (every parameter is overwritten by the strict load that follows)."""
    names = ("uniform_", "normal_", "trunc_normal_", "kaiming_uniform_", "kaiming_normal_", "xavier_uniform_",
             "xavier_normal_", "zeros_", "ones_", "constant_", "orthogonal_")
    saved = {n: getattr(nn.init, n) for n in names if hasattr(nn.init, n)}
    try:
        for n in saved:
            setattr(nn.init, n, lambda t, *a, **k: t)
        yield
    finally:
        for n, f in saved.items():
            setattr(nn.init, n, f)


def _vit_rename(sd: dict, want: set) -> dict:
    """transformers 5.x nests the ViT layers one level deeper (vit.layer.* -> vit.model.layer.*): same tensors."""
    extra, missing = set(sd) - want, want - set(sd)
    if not extra and not missing:
        return sd
    ren = {}
    for k in extra:
        for a, b in ((".vit.", ".vit.model."), (".vit.model.", ".vit.")):
            if a in k and k.replace(a, b, 1) in missing:
                ren[k] = k.replace(a, b, 1)
                break
    if len(ren) != len(extra) or set(ren.values()) != missing:
        raise RuntimeError(f"weights do not match the model: {len(missing)} missing / {len(extra)} unexpected keys, e.g. "
                           f"{sorted(missing)[:3]} / {sorted(extra)[:3]}")
    return {ren.get(k, k): v for k, v in sd.items()}


def load(path: str, device: str = "cuda", weights: str | None = None) -> DistilledNet:
    """``path``: a folder with config.json + model.safetensors, or the config.json path (then ``weights``)."""
    from safetensors.torch import load_file

    if os.path.isdir(path):
        cfg_path, weights = os.path.join(path, "config.json"), os.path.join(path, "model.safetensors")
    else:
        cfg_path = path
    with open(cfg_path) as fh:
        cfg = DistilledConfig.from_doc(json.load(fh))
    torch.backends.cuda.enable_cudnn_sdp(False)
    with _no_init():
        net = DistilledNet(cfg)
    sd = load_file(str(weights))
    want = set(net.state_dict().keys())
    net.load_state_dict(_vit_rename(sd, want), strict=True)
    net.requires_grad_(False)
    return net.to(torch.device(device)).eval()
