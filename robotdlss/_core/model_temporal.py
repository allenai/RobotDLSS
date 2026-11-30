from __future__ import annotations
import dataclasses
import math
import os
import torch
import torch.nn.functional as F
from . import model_head as MHEAD
from . import model_base as MBASE
from . import head_context as FC
from . import batching as R


@dataclasses.dataclass
class TemporalConfig:
    enabled: bool = False
    single_share: float = 0.0
    context_p: dict = dataclasses.field(default_factory=lambda: {"self": 0.5, "gt": 0.2, "none": 0.3})
    text_only_self: float = 0.7
    gt_noise: tuple = (0.6, 1.0)
    td_weight: float = 1.0
    td_max_gap_s: float = 0.5
    td_real: bool = True
    pair_weight: float = 1.0
    context_mask: float = 0.15
    context_mask_frac: tuple = (0.2, 0.5)
    context_shift: float = 0.05
    shift_px: tuple = (2, 6)
    infill_temporal: float = 0.0
    infill_visible: float = 0.7
    infill_side: tuple = (0.1, 0.4)
    infill_boxes: tuple = (1, 3)
    infill_keep_rgb: float = 0.3
    infill_protect: tuple = ()


def eval_noise(n: int, L: int, device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(0)
    return torch.randn((1, L, 128), generator=g).to(device).expand(n, -1, -1)


class TemporalModel(MHEAD.HeadModel):
    def __init__(self, cfg, trunk_cfg, head_cfg, stream_cfg: dict | None = None, load_trunk: bool = True):
        super().__init__(cfg, trunk_cfg, head_cfg, load_trunk)
        stream_cfg = dict(stream_cfg or {})
        self.temporal = TemporalConfig(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in (stream_cfg.get("temporal") or {}).items()}
        )
        ctx_cfg = FC.ContextConfig(**stream_cfg.get("context") or {}, enabled=self.temporal.enabled)
        FC.upgrade(self.generator, ctx_cfg)

    def forward(self, batch, **_ignored):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def _call_generator(
        self, batch, enc, key, feat, grid, idx, contexts, eval_noise_rows=False, cached=None, store=None, memory=None
    ):
        g = batch["views"][key]
        sel = torch.tensor(idx, device=g["src_rgb"].device)
        src = g["src_rgb"][:, -1].index_select(0, sel)
        if src.dtype == torch.uint8:
            src = src.float() / 255.0
        want = (src.shape[-2] // 16, src.shape[-1] // 16)
        feat = feat.index_select(0, sel.to(feat.device))
        if tuple(grid) != want:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        aligned = self.aligned_frames(batch).get(key, (None, None))
        a, a_valid = (x.index_select(0, sel) if x is not None else None for x in aligned)
        infill = (g["src_iid"][:, -1] == MBASE.E.IID_INFILL)[:, None].float().index_select(0, sel)
        extra = {}
        if (enc.get("inst_features") or {}).get(key) is not None:
            extra["inst"] = enc["inst_features"][key].index_select(0, sel)
        if (enc.get("text") or {}).get(key) is not None:
            prompt, bind = enc["text"][key]
            extra["prompt"] = prompt.index_select(0, sel)
            extra["bind"] = bind.index_select(0, sel) if bind is not None else None
        if memory is not None and any((bool(m) for m in memory)):
            extra["memory"] = list(memory)
        n_tok = want[0] * want[1]
        noise = eval_noise(len(idx), n_tok, src.device) if eval_noise_rows else None
        ctx = None
        if contexts and contexts[0]:
            ctx = []
            for j, grp in enumerate(contexts[0]):
                ctx.append(
                    dict(
                        z=torch.stack([c[j]["z"] for c in contexts]),
                        role=grp["role"],
                        dt=torch.tensor([c[j].get("dt", 0.0) for c in contexts], device=src.device),
                        level=torch.tensor([c[j].get("level", 1.0) for c in contexts], device=src.device),
                    )
                )
        return self.generator(
            src,
            feat,
            grid,
            noise=noise,
            infill=infill,
            aligned=a,
            aligned_valid=a_valid,
            context=ctx,
            cached=cached,
            store=store,
            return_tokens=True,
            **extra,
        )


@torch.no_grad()
def stream(
    model: TemporalModel,
    batch: dict,
    times: list,
    device,
    anchor_every_s: float | None = None,
    flux_memory: bool = True,
    banks_out: list | None = None,
) -> torch.Tensor:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
