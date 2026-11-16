from __future__ import annotations
import dataclasses
import os
import torch
import torch.nn as nn
from . import trunk as TRUNK
from . import conditioning as TC
from . import model_base as MBASE
from . import head as FG
from . import batching as R
from . import layers as M


@dataclasses.dataclass
class HeadConfig:
    trunk_init: str = ""
    trunk_weights: str = "ema"
    group_refs: bool = True
    generator: dict = dataclasses.field(default_factory=dict)
    backbone_lr_scale: float = 0.1
    trunk_lr_scale: float = 0.5
    new_lr_scale: float = 1.0
    unet_lr_scale: float = 1.0
    text: dict = dataclasses.field(default_factory=dict)
    regbias: dict = dataclasses.field(default_factory=dict)
    gate_lr_scale: float = 10.0
    pseudo_refs: dict = dataclasses.field(default_factory=dict)


class TrunkCore(TRUNK.Trunk):
    def __init__(self, cfg: M.ModelConfig, trunk_cfg: TRUNK.TrunkConfig, group_refs: bool = True):
        super().__init__(cfg, dataclasses.replace(trunk_cfg, output="direct", flow_head=False))
        del self.decoder
        self.decoder = None
        self.history_time = None
        self.decoder_layers = (self.cfg.depth - 1,)
        self.group_refs = group_refs

    def reference_groups(self, batch, device) -> list:
        groups = super().reference_groups(batch, device)
        if self.group_refs:
            for picture_group, refs in zip(groups, (batch.get("refs") or {}).values()):
                group = refs["group"].to(device).long() if "group" in refs else 5000 + refs["slot"].to(device).long()
                picture_group.seq = picture_group.sample.long() * 10000 + group
        pseudo = self.__dict__.get("_pseudo_state")
        if pseudo is not None:
            groups = groups + pseudo["module"].groups(self, batch, device)
        return groups

    def query_rays(self, batch, view_layout, trunk, cameras, device):
        query = super().query_rays(batch, view_layout, trunk, cameras, device)
        pseudo = self.__dict__.get("_pseudo_state")
        if pseudo is not None:
            query = pseudo["module"].query_side(self, batch, view_layout, trunk, query, device)
        return query

    def trunk_context(
        self, trunk, view_layout, cameras, query, reference_groups, history_groups, summaries, streaming, device
    ):
        context = super().trunk_context(
            trunk, view_layout, cameras, query, reference_groups, history_groups, summaries, streaming, device
        )
        pseudo = self.__dict__.get("_pseudo_state")
        if pseudo is not None:
            context = pseudo["module"].key_side(self, context, reference_groups, summaries)
        return context


def load_trunk_file(trunk: TrunkCore, path: str, weights: str = "ema") -> dict:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class HeadModel(MBASE.BaseModel):
    def __init__(self, cfg: M.ModelConfig, trunk_cfg: TRUNK.TrunkConfig, head_cfg: HeadConfig, load_trunk: bool = True):
        nn.Module.__init__(self)
        self.cfg, self.head_cfg = (cfg, head_cfg)
        self.trunk = TrunkCore(cfg, trunk_cfg, head_cfg.group_refs)
        gen_cfg = MBASE.generator_config(head_cfg.generator)
        if not isinstance(gen_cfg, FG.FluxConfig):
            raise ValueError("head_cfg.generator.kind: flux2_klein only")
        cnn = getattr(self.trunk, "instance_cnn", None)
        self.text_cfg = TC.TextConfig(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in (head_cfg.text or {}).items()}
        )
        bind_dim = cnn.code_dim if self.text_cfg.enabled and self.text_cfg.bind and (cnn is not None) else 0
        if self.text_cfg.enabled and self.text_cfg.bind and (cnn is None):
            raise ValueError("head_cfg.text.bind needs the trunk's instance CNN (its codes are the binding)")
        self.gen_cfg = dataclasses.replace(gen_cfg, feat_dim=self.trunk.cfg.dim, bind_dim=bind_dim)
        self.__dict__["_text"] = dict(
            bank=None,
            builder=TC.PromptBuilder(self.text_cfg),
            encoder=TC.PromptEncoder(self.text_cfg),
            plan=None,
            steps=0,
        )
        if self.gen_cfg.inst_dim and (cnn is None or self.gen_cfg.inst_dim != cnn.out.in_channels):
            raise ValueError(
                f"head_cfg.generator.inst_dim {self.gen_cfg.inst_dim}: the trunk's instance CNN gives {(cnn.out.in_channels if cnn is not None else 'nothing (trunk_cfg.instance_cnn 0)')} per patch"
            )
        self.generator = FG.FluxGenerator(self.gen_cfg)
        self.trunk_init = None
        if load_trunk and head_cfg.trunk_init:
            self.trunk_init = load_trunk_file(self.trunk, head_cfg.trunk_init, head_cfg.trunk_weights)
        pretrained = ["generator.transformer.", "generator.vae."]
        trainable = {name for name, p in self.named_parameters() if p.requires_grad}
        self._frozen_keys = {
            k for k in nn.Module.state_dict(self) if k.startswith(tuple(pretrained)) and k not in trainable
        }
        if (head_cfg.pseudo_refs or {}).get("enabled"):
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def forward(self, batch, **_ignored):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def text_plan(self, batch) -> tuple:
        cfg = self.text_cfg
        if not cfg.enabled:
            return (batch, None)
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def text_tensors(self, batch, device) -> dict:
        plan = self._text.get("plan")
        if plan is None:
            return {}
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def encode(self, batch) -> dict:
        views = {}
        for key, group in batch["views"].items():
            if "src_plucker" not in group:
                raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
            views[key] = group
        batch = {**batch, "views": views}
        trunk = self.trunk.run_trunk(batch)
        tokens = trunk["per_layer"][-1]
        keys, features, shapes = ([], [], [])
        for key, group in batch["views"].items():
            height, width = group["src_rgb"].shape[-2:]
            keys.append(key)
            features.append(tokens[key][:, -1])
            shapes.append((height // TRUNK.PATCH, width // TRUNK.PATCH))
        inst = {}
        cnn = getattr(self.trunk, "instance_cnn", None)
        if self.gen_cfg.inst_dim and cnn is not None:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        zero_loss = None
        if self.training and torch.is_grad_enabled():
            zero_loss = sum((p.sum() for p in self.parameters() if p.requires_grad)) * 0.0
        text = self.text_tensors(batch, features[0].device) if features else {}
        return dict(
            keys=keys,
            src_features=features,
            shapes=shapes,
            stats={},
            guide_loss=None,
            zero_loss=zero_loss,
            inst_features=inst,
            text=text,
        )
