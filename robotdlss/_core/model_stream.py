from __future__ import annotations
import os
import torch
from . import model_temporal as MTEMP
from . import history as TH
from . import content_gate as CG
from . import batching as R


class StreamModelBase(MTEMP.TemporalModel):
    def __init__(self, cfg, trunk_cfg, head_cfg, stream_cfg: dict | None = None, load_trunk: bool = True):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def forward(self, batch, **kw):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def encode(self, batch, *a, **kw):
        with TH.timed("encode"):
            return super().encode(batch, *a, **kw)

    def _call_generator(
        self, batch, enc, key, feat, grid, idx, contexts, eval_noise_rows=False, cached=None, store=None, memory=None
    ):
        mk = {"memory": memory} if memory is not None else {}
        labels = (self.__dict__.get("_cgate_rows") or {}).get(key)
        if labels is None or not CG.COLLECT["on"]:
            return super()._call_generator(
                batch, enc, key, feat, grid, idx, contexts, eval_noise_rows, cached, store, **mk
            )
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
