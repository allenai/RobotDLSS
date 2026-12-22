"""The configuration document of a distilled model (``config.json`` next to its ``model.safetensors``).

A distilled model keeps the structure of the full RobotDLSS model -- the trunk that reads the simulated frame and the
references, then a one-step FLUX.2 rendering head with the anchor / previous-frame context and the long-term memory --
at a smaller size: fewer DINOv3 layers and trunk blocks, a narrower and shallower rendering head, small convolutional
networks in place of the FLUX.2 VAE, and an internal resolution below the output resolution (an upsampler brings the
picture to the output size, guided by the simulated frame).  This file says which sizes; every number comes from the
configuration, so one loader serves every variant.
"""
from __future__ import annotations

import dataclasses

from ...hub import DISTILLED as VARIANTS  # noqa: F401  (variant name = Hub subfolder; "full" is the repository root)

FORMAT = "robotdlss-distilled-v1"


def is_distilled(variant: str | None) -> bool:
    return variant is not None and variant != "full"


@dataclasses.dataclass
class FluxShape:
    """The rendering head.  ``source``: how the simulated frame's latent enters the transformer --
    "channels" (one token per position: [noise | source latent] embedded together), "tokens" (a second set of source
    tokens in the sequence, as in the full model) or "tokens+channels" (both)."""

    dim: int = 3072
    heads: int = 20
    head_dim: int = 128
    double: int = 5
    single: int = 6
    mlp: int = 3072
    text: str = "const"                       # "const": fixed text keys / values | "stream": a pruned text stream
    text_mlp: int = 0                         # "stream" only: SwiGLU width of the text stream
    n_text: int = 16
    source: str = "channels"
    source_scale: float = 0.0                 # "channels": weight of the source features on the joint tokens
    source_embedder: bool = False             # "tokens": a separate embedding of the source tokens
    o_bias: list = dataclasses.field(default_factory=list)      # per layer: the attention output has a bias
    ff_bias: list = dataclasses.field(default_factory=list)     # per double block: the MLP output has a bias
    cond_dim: int = 256
    feat_dim: int = 1024
    latent: int = 128
    rope_theta: int = 2000
    rope_axes: list = dataclasses.field(default_factory=lambda: [32, 32, 32, 32])
    context_freqs: int = 8

    @property
    def n_layers(self) -> int:
        return self.double + self.single


@dataclasses.dataclass
class DistilledConfig:
    variant: str
    inner_scale: float                        # internal resolution / output resolution (rounded to multiples of 16)
    prev_every: int                           # previous-frame context refreshed every k-th frame (0: never)
    memory: bool                              # the long-term memory
    model: dict                               # the full model's "model" section (trunk widths)
    trunk: dict                               # the full model's "trunk" section
    trunk_keep: dict                          # backbone_layers, blocks, block_mlp
    flux: FluxShape
    memory_reader: dict                       # the full model's "memory" section
    parts: dict                               # encoder, decoder, refiner (null: plain bicubic upsampling)
    info: dict = dataclasses.field(default_factory=dict)

    @staticmethod
    def from_doc(doc: dict) -> "DistilledConfig":
        if doc.get("format") != FORMAT:
            raise ValueError(f"not a distilled RobotDLSS configuration (format {doc.get('format')!r}, want {FORMAT!r})")
        d = {k: v for k, v in doc.items() if k != "format"}
        known = {f.name for f in dataclasses.fields(FluxShape)}
        d["flux"] = FluxShape(**{k: v for k, v in d["flux"].items() if k in known})
        known = {f.name for f in dataclasses.fields(DistilledConfig)}
        return DistilledConfig(**{k: v for k, v in d.items() if k in known})

    def to_doc(self) -> dict:
        return {"format": FORMAT, **dataclasses.asdict(self)}
