from __future__ import annotations
import dataclasses
import os
import torch
from . import model_temporal as MTEMP
from . import model_stream as MSTREAM
from . import history as TH
from . import content_gate as CG
from . import batching as R

COLLECT = {"on": False}


@dataclasses.dataclass
class StreamConfig:
    enabled: bool = False
    log_every: int = 0


_SUBCLASSES = {}


def _gates_getitem(self, key):
    base = next((c for c in type(self).__mro__[1:] if "__getitem__" in c.__dict__))
    p = base.__getitem__(self, key)
    return torch.zeros_like(p) if key == "history" else p


def install_read_off(model) -> int:
    n = 0
    for block in model.trunk.blocks:
        if getattr(block, "plain", False):
            continue
        gates = block.gates
        base = type(gates)
        key = (base, "ReadOff")
        if key not in _SUBCLASSES:
            _SUBCLASSES[key] = type(f"ReadOff{base.__name__}", (base,), {"__getitem__": _gates_getitem})
        gates.__class__ = _SUBCLASSES[key]
        params = (
            [gates._parameters["history"]]
            + list(block.history_attention.parameters())
            + list(block.norms["history"].parameters())
        )
        for p in params:
            p.requires_grad_(False)
            n += p.numel()
    zero_read_gates(model)
    return n


@torch.no_grad()
def zero_read_gates(model) -> float:
    ps = [b.gates._parameters["history"] for b in model.trunk.blocks if not getattr(b, "plain", False)]
    if not ps:
        return 0.0
    before = float(torch.stack([p.detach().float().abs().mean() for p in ps]).mean())
    for p in ps:
        p.zero_()
    return before


class RobotDLSSModel(MSTREAM.StreamModelBase):
    def __init__(self, cfg, trunk_cfg, head_cfg, stream_cfg: dict | None = None, load_trunk: bool = True):
        MTEMP.TemporalModel.__init__(self, cfg, trunk_cfg, head_cfg, stream_cfg, load_trunk)
        stream_cfg = dict(stream_cfg or {})
        if (stream_cfg.get("history") or {}).get("enabled") or (stream_cfg.get("memory") or {}).get("enabled"):
            raise ValueError(
                "stream_model has neither the trunk history (stream_cfg.history) nor the recurrent memory (stream_cfg.memory): set their enabled false"
            )
        self.stream_cfg = StreamConfig(**stream_cfg.get("stream") or {})
        self.history_cfg = TH.HistoryConfig(enabled=False, merge_anchor=True)
        self.history_params = 0
        self.read_frozen = install_read_off(self)
        self.__dict__["_stream_buf"] = {}
        self.__dict__["_loaded_gate"] = None

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.__dict__["_loaded_gate"] = zero_read_gates(self)
        return result

    def forward(self, batch, **kw):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def _call_generator(
        self, batch, enc, key, feat, grid, idx, contexts, eval_noise_rows=False, cached=None, store=None, memory=None
    ):
        res = super()._call_generator(
            batch,
            enc,
            key,
            feat,
            grid,
            idx,
            contexts,
            eval_noise_rows,
            cached,
            store,
            **{"memory": memory} if memory is not None else {},
        )
        cap = self.__dict__.get("_capture")
        if cap is not None and (not eval_noise_rows):
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        return res
