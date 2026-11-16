from __future__ import annotations
import dataclasses
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import batching as R
from . import encoder as E
from . import head_base as G
from . import head as FG


def generator_config(doc: dict):
    doc = dict(doc or {})
    kind = doc.pop("kind", "flux2_klein")
    if kind == "flux2_klein":
        return FG.FluxConfig(kind=kind, **doc)
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class BaseModel(nn.Module):
    ADDED_OPTION_PREFIXES = ()

    def __init__(self, cfg, base_cfg: V13Config):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        for key in [k for k in state if k[len(prefix) :] in self._frozen_keys]:
            del state[key]
        return state

    def load_state_dict(self, state, strict: bool = True, assign: bool = False):
        own = super().state_dict()
        full = {**{k: own[k] for k in self._frozen_keys if k not in state}, **state}
        return super().load_state_dict(full, strict=strict, assign=assign)

    @staticmethod
    def aligned_frames(batch) -> dict:
        refs = batch.get("refs") or {}
        index = {}
        for key, g in batch["views"].items():
            for row, (sample, slot) in enumerate(zip(g["sample"].tolist(), g["slot"].tolist())):
                index[sample, slot] = (key, row)
        out = {}
        for rkey, rg in refs.items():
            if "view_map_valid" not in rg or "same_view" not in rg:
                continue
            for j in torch.nonzero(rg["view_map_valid"] & (rg["same_view"] >= 0)).flatten().tolist():
                where = index.get((int(rg["sample"][j]), int(rg["same_view"][j])))
                if where is None:
                    continue
                key, row = where
                g = batch["views"][key]
                if key not in out:
                    N, _, _, H, W = g["src_rgb"].shape
                    out[key] = (
                        torch.zeros(N, 3, H, W, device=g["src_rgb"].device),
                        torch.zeros(N, 1, H, W, device=g["src_rgb"].device),
                    )
                aligned, valid = out[key]
                if bool(valid[row].any()):
                    continue
                H, W = g["src_rgb"].shape[-2:]
                theta = rg["view_map"][j, -1].float()[None]
                grid = F.affine_grid(theta, (1, 3, H, W), align_corners=False)
                pic = rg["rgb"][j].float()[None]
                aligned[row] = F.grid_sample(pic, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
                inside = F.grid_sample(
                    torch.ones_like(pic[:, :1]), grid, mode="nearest", padding_mode="zeros", align_corners=False
                )[0]
                valid[row] = (inside > 0.5).float()
        return out

    def forward(self, batch, **_ignored):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def encode(self, batch) -> dict:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
