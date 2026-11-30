from __future__ import annotations
import dataclasses
import glob
import json
import os
import re
import time
import numpy as np
import torch

FIELDS = ("material", "finish", "texture", "condition", "colour")


@dataclasses.dataclass
class TextConfig:
    enabled: bool = False
    captions: str = ""
    encoder: str = ""
    max_tokens: int = 512
    layers: tuple = (9, 18, 27)
    p_text_only: float = 0.25
    p_both: float = 0.25
    forms: tuple = (0.4, 0.3, 0.3)
    bind: bool = True
    reload_every: int = 500
    eval_mode: str = "refs"
    fallback_any: bool = False
    encoder_device: str = "same"
    vis: bool = False
    val_samples: str = ""
    val_modes: tuple = ("text_short", "text_detailed", "both_short")
    mode_losses: bool = False
    p_text_only_variant: float = -1.0
    p_both_variant: float = -1.0
    facts_p: float = 0.0
    pair_weight: float = 0.0
    pair_max: int = 2
    no_joint_text: bool = False
    no_infill_text_only: bool = False
    bind_drop_p: float = 0.0
    span_fix: bool = False
    caption_v3: dict = dataclasses.field(default_factory=dict)


class PromptBuilder:
    def __init__(self, cfg: TextConfig):
        self.cfg = cfg

    n_bind_dropped = 0


class PromptEncoder:
    def __init__(self, cfg: TextConfig):
        self.cfg, self.model, self.tok = (cfg, None, None)

    def load(self, device):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    @torch.no_grad()
    def __call__(self, prompts: list, spans: list, device, return_mask: bool = False) -> tuple:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
