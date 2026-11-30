from __future__ import annotations
import contextlib
import dataclasses
import math
import os
import time
from typing import TYPE_CHECKING, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from . import batching as R
from .common import lr_factor
from .tensor import offsets_of, ssim_map, stack_strips, to_uint8, warp_frame0_to_1
from torch.nn.attention.varlen import varlen_attn

if TYPE_CHECKING:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
PRETRAINED = os.environ.get("ROBOT_DLSS_PRETRAINED", "")
GBUFFERS = {"depth": 2, "normal": 4, "plucker": 6}


@dataclasses.dataclass
class ModelConfig:
    dim: int = 768
    depth: int = 12
    heads: int = 12
    mlp_ratio: float = 4.0
    qk_norm: bool = True
    registers: int = 0
    grad_checkpoint: bool = False
    backbone_checkpoint: bool = False
    backbone_checkpoint_tokens: int = 0
    decoder_checkpoint: bool = False
    backbone: str = "dinov3_vitb16"
    backbone_lora: int = 16
    patch: int = 16
    sidecar_channels: int = 8
    gbuffer_stem: int = 8
    class_embedding: int | None = None
    missing_rgb: bool = False
    match_labels: int = 16
    ref_layers: int = 2
    rope_base: float = 100.0
    rope_rescale: float = 2.0
    position_embedding: str | None = None
    position_embedding_init: str = "normal"
    view_embedding: int = 0
    view_embedding_refs: bool = True
    memory_pool: int = 1
    decoder_features: int = 256
    decoder_layers: tuple = ()
    skip_channels: int = 32
    same_view_fusion: bool = False
    same_view_window: int = 5
    same_view_prior: float = 3.0
    same_view_width: int = 256
    same_view_heads: int = 8
    same_view_max_refs: int = 2
    same_view_pixel_values: bool = True
    same_view_ncc: bool = True
    same_view_light: bool = True
    same_view_veto: bool = True
    same_view_veto_drop: float = 0.0
    same_view_depth: bool = True
    same_view_pixel_skip: bool = False


def rope_tables(positions: Float[Tensor, "S 2"], head_dim: int, base: float) -> Rope:
    frequencies = 1.0 / base ** torch.arange(0, 1, 4 / head_dim, device=positions.device, dtype=torch.float32)
    angles = (2 * math.pi * positions.float()[:, :, None] * frequencies[None, None]).flatten(1).tile(2)
    return (angles.cos(), angles.sin())


def apply_rope(x: Float[Tensor, "*b S Hd Dh"], rope: Rope) -> Float[Tensor, "*b S Hd Dh"]:
    cos, sin = rope
    first, second = x.float().chunk(2, -1)
    rotated_half = torch.cat([-second, first], -1)
    return (x.float() * cos[:, None] + rotated_half * sin[:, None]).to(x.dtype)


def varlen_attention(
    q: Float[Tensor, "Sq Hd Dq"],
    k: Float[Tensor, "Sk Hd Dq"],
    v: Float[Tensor, "Sk Hd Dv"],
    query_offsets: Int[Tensor, "G+1"],
    key_offsets: Int[Tensor, "G+1"],
    max_query_len: int,
    max_key_len: int,
    scale: float,
) -> Float[Tensor, "Sq Hd Dv"]:
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        return varlen_attn(q, k, v, query_offsets, key_offsets, max_query_len, max_key_len, scale=scale)
    query_starts, key_starts = (query_offsets.tolist(), key_offsets.tolist())
    outputs = []
    for i in range(len(query_starts) - 1):
        query_start, query_end, key_start, key_end = (
            query_starts[i],
            query_starts[i + 1],
            key_starts[i],
            key_starts[i + 1],
        )
        if query_end > query_start:
            out = F.scaled_dot_product_attention(
                q[query_start:query_end].transpose(0, 1),
                k[key_start:key_end].transpose(0, 1),
                v[key_start:key_end].transpose(0, 1),
                scale=scale,
            )
            outputs.append(out.transpose(0, 1))
    return torch.cat(outputs) if outputs else q.new_zeros(0, q.shape[1], v.shape[2])


@dataclasses.dataclass
class SelfSegments:
    offsets: Int[Tensor, "G+1"]
    max_len: int

    @staticmethod
    def of(offsets: Int[Tensor, "G+1"]) -> SelfSegments:
        offsets = torch.unique_consecutive(offsets)
        return SelfSegments(offsets.int(), int(offsets.diff().max()) if len(offsets) > 1 else 0)


@dataclasses.dataclass
class KeySegments:
    key_rows: Int[Tensor, "Sk"]
    query_offsets: Int[Tensor, "G+1"]
    max_query_len: int
    key_offsets: Int[Tensor, "G+1"]
    max_key_len: int

    @staticmethod
    def of(query_offsets: Int[Tensor, "G+1"], key_ranges: list[list[tuple[int, int]]]) -> KeySegments:
        assert len(key_ranges) == len(query_offsets) - 1
        rows, query_lengths = ([], [])
        for n_queries, ranges in zip(query_offsets.diff().tolist(), key_ranges):
            if n_queries:
                rows.append(
                    torch.cat(
                        [torch.zeros(1, dtype=torch.long)] + [torch.arange(start + 1, end + 1) for start, end in ranges]
                    )
                )
                query_lengths.append(n_queries)
        if not rows:
            rows, query_lengths = ([torch.zeros(0, dtype=torch.long)], [0])
        key_lengths = [len(r) for r in rows]
        device = query_offsets.device
        return KeySegments(
            torch.cat(rows).to(device),
            offsets_of(query_lengths).to(device),
            max(query_lengths),
            offsets_of(key_lengths).to(device),
            max(key_lengths),
        )


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool = True, null_key: bool = False, match: bool = False):
        super().__init__()
        self.heads, self.head_dim = (heads, dim // heads)
        self.to_q, self.to_kv, self.to_out = (nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim))
        self.q_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.null = nn.Parameter(torch.zeros(2, heads, self.head_dim)) if null_key else None
        self.match_q = nn.Linear(dim, heads) if match else None
        self.match_k = nn.Linear(dim, heads) if match else None

    def forward(
        self,
        x: Float[Tensor, "Sq D"],
        layout: SelfSegments | KeySegments,
        rope: QueryRope | None = None,
        keys: Float[Tensor, "Sk D"] | None = None,
        key_rope: KeyRope | None = None,
        key_bias: Float[Tensor, "Sk D"] | None = None,
        match: tuple[Float[Tensor, "Sq K"], Float[Tensor, "Sk K"]] | None = None,
        projection_cache: dict | None = None,
    ) -> Float[Tensor, "Sq D"]:
        n_queries = x.shape[0]
        source = x if keys is None else keys
        if key_bias is not None:
            source = source + key_bias
        q = self.q_norm(self.to_q(x).view(n_queries, self.heads, self.head_dim))
        if projection_cache is None:
            projected = self.to_kv(source)
        else:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        k, v = projected.view(len(source), 2, self.heads, self.head_dim).unbind(1)
        k, v = (self.k_norm(k), v.contiguous())
        if rope is not None:
            q, k = (apply_rope(q, rope), apply_rope(k, rope if keys is None else key_rope))
        q, k = (q.to(v.dtype), k.to(v.dtype))
        scale = self.head_dim ** (-0.5)
        null = None if self.null is None else (self.null[0], self.null[1])
        if match is not None and self.match_q is not None:
            q, k, v, null = self.append_matching(x, source, q, k, v, null, match, scale)
        if isinstance(layout, SelfSegments):
            out = varlen_attention(q, k, v, layout.offsets, layout.offsets, layout.max_len, layout.max_len, scale)
        else:
            k = torch.cat([null[0][None].to(k.dtype), k])[layout.key_rows]
            v = torch.cat([null[1][None].to(v.dtype), v])[layout.key_rows]
            out = varlen_attention(
                q, k, v, layout.query_offsets, layout.key_offsets, layout.max_query_len, layout.max_key_len, scale
            )
        return self.to_out(out[..., : self.head_dim].reshape(n_queries, -1))

    def append_matching(
        self,
        x: Float[Tensor, "Sq D"],
        source: Float[Tensor, "Sk D"],
        q: Float[Tensor, "Sq Hd Dh"],
        k: Float[Tensor, "Sk Hd Dh"],
        v: Float[Tensor, "Sk Hd Dh"],
        null,
        match,
        scale: float,
    ) -> tuple[Float[Tensor, "Sq Hd Dq"], Float[Tensor, "Sk Hd Dq"], Float[Tensor, "Sk Hd Dq"], tuple | None]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class Mlp(nn.Sequential):
    def __init__(self, dim: int, ratio: float):
        super().__init__(
            nn.Linear(dim, int(dim * ratio)), nn.GELU(approximate="tanh"), nn.Linear(int(dim * ratio), dim)
        )


IID_INFILL = 2


def class_of_id(n_classes: int) -> Int[Tensor, "256"]:
    assert n_classes in (4, 5, 6), f"class_embedding must be 4, 5, 6 or None, not {n_classes}"
    table = torch.full((256,), 3, dtype=torch.long)
    table[R.IID_BACKGROUND], table[R.IID_ROBOT], table[R.IID_FIRST_OBJECT : R.IID_INVALID] = (0, 1, 2)
    if n_classes >= 5:
        table[IID_INFILL] = 4
    if n_classes == 6:
        table[R.IID_IGNORE] = 5
    return table


def patch_class_shares(
    iid: Shaped[Tensor, "N H W"], id_to_class: Int[Tensor, "256"], n_classes: int, patch: int
) -> Float[Tensor, "N L C"]:
    n, height, width = iid.shape
    classes = id_to_class[iid.long()].view(n, height // patch, patch, width // patch, patch)
    classes = classes.permute(0, 1, 3, 2, 4).reshape(n, height // patch * (width // patch), patch * patch)
    counts = torch.zeros(*classes.shape[:2], n_classes, device=iid.device).scatter_add_(
        2, classes, torch.ones(classes.shape, device=iid.device)
    )
    return counts / (patch * patch)


class PositionEmbedding(nn.Module):
    def __init__(self, dim: int):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def init_weights(self, init: str):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    @staticmethod
    def term(mlp: nn.Module, grid_height: int, grid_width: int, device) -> Float[Tensor, "L D"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class Backbone(nn.Module):
    LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
    DINOV2 = {"dinov2r_vitl14": "dinov2-with-registers-large"}
    LORA_TARGETS_DINOV2 = ["query", "key", "value", "dense", "fc1", "fc2"]

    def __init__(self, name: str, lora: int = 0, checkpoint: bool = False):
        super().__init__()
        self.name, self.needs_grad, self.checkpoint = (name, bool(lora), checkpoint)
        self.kind = "conv" if name == "conv" else "dinov2" if name in self.DINOV2 else "dinov3"
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        if name == "conv":
            self.dim, self.vit, self.needs_grad = (384, None, True)
            self.conv = nn.Conv2d(3, 384, 16, 16)
            return
        if self.kind == "dinov2":
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        else:
            from transformers import DINOv3ViTModel

            self.vit = _empty_vit(DINOv3ViTModel, name)
        self.dim = self.vit.config.hidden_size
        self.n_prefix_tokens = 1 + self.vit.config.num_register_tokens
        self.vit.requires_grad_(False)
        if lora:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.vit is not None:
            self.vit.eval()
        return self

    def blocks(self) -> nn.ModuleList:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def forward(
        self, rgb: Float[Tensor, "N 3 H W"], layers=None
    ) -> Float[Tensor, "N L C"] | list[Float[Tensor, "N L C"]]:
        x = (rgb - self.mean) / self.std
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.needs_grad):
            if self.vit is None:
                y = self.conv(x).flatten(2).transpose(1, 2)
                return [y] * len(layers) if layers else y
            vit = self.vit
            if self.kind == "dinov2":
                return self._forward_dinov2(x, layers)
            hidden = vit.embeddings(x.to(vit.embeddings.patch_embeddings.weight.dtype))
            positions = vit.rope_embeddings(x)
            recompute = self.checkpoint and torch.is_grad_enabled()
            outputs = []
            for i, block in enumerate(vit.layer):
                if recompute:
                    hidden = torch.utils.checkpoint.checkpoint(
                        block, hidden, use_reentrant=False, position_embeddings=positions
                    )
                else:
                    hidden = block(hidden, position_embeddings=positions)
                if layers and i in layers:
                    outputs.append(hidden[:, self.n_prefix_tokens :])
            return outputs if layers else vit.norm(hidden)[:, self.n_prefix_tokens :]

    def _forward_dinov2(self, x: Float[Tensor, "N 3 H W"], layers=None):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class PatchEncoder(nn.Module):
    def __init__(self, in_channels: int, dim: int, patch: int, stem_channels: int):
        super().__init__()
        self.patch = patch
        self.stem = nn.Sequential(nn.Conv2d(in_channels, stem_channels, 3, padding=1), nn.GELU())
        self.project = nn.Linear(stem_channels * patch * patch, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Float[Tensor, "N C H W"]) -> Float[Tensor, "N L D"]:
        patches = F.pixel_unshuffle(self.stem(x), self.patch)
        return self.norm(self.project(patches.flatten(2).transpose(1, 2)))


DEPTH_RANGE = 2.5


def depth_input(depth: Float[Tensor, "*b 1 H W"], is_valid: Bool[Tensor, "*b 1 H W"]) -> Float[Tensor, "*b 2 H W"]:
    log_depth = torch.where(is_valid, depth.clamp_min(0.001).log(), torch.full_like(depth, float("nan")))
    median = torch.nanmedian(log_depth.flatten(-3), -1).values.nan_to_num(0.0)[..., None, None, None]
    relative = ((log_depth - median) / DEPTH_RANGE).clamp(-1.0, 1.0).nan_to_num(0.0)
    return torch.cat([relative, is_valid.to(depth.dtype)], -3)


class RgbEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, backbone_dim: int):
        super().__init__()
        self.patch = cfg.patch
        sidecar_width = cfg.sidecar_channels * cfg.patch * cfg.patch
        self.sidecar = nn.Sequential(nn.Conv2d(3, cfg.sidecar_channels, 3, padding=1), nn.GELU())
        self.dino_norm, self.sidecar_norm = (nn.LayerNorm(backbone_dim), nn.LayerNorm(sidecar_width))
        self.project = nn.Linear(backbone_dim + sidecar_width, cfg.dim)
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, rgb: Float[Tensor, "N 3 H W"], backbone: Backbone) -> Float[Tensor, "N L D"]:
        dino = backbone(rgb)
        sidecar = F.pixel_unshuffle(self.sidecar(rgb * 2 - 1), self.patch).flatten(2).transpose(1, 2)
        return self.norm(self.project(torch.cat([self.dino_norm(dino), self.sidecar_norm(sidecar)], -1)))


class GBufferEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.encoders = nn.ModuleDict(
            {name: PatchEncoder(channels, cfg.dim, cfg.patch, cfg.gbuffer_stem) for name, channels in GBUFFERS.items()}
        )
        self.missing = nn.ParameterDict({name: nn.Parameter(torch.zeros(cfg.dim)) for name in GBUFFERS})

    def forward(self, group: Group) -> Float[Tensor, "N*T L D"]:
        t = group["src_depth"].shape[1]
        inputs = dict(
            depth=depth_input(group["src_depth"], group["src_depth_valid"]),
            normal=torch.cat([group["src_normal"], group["src_normal_valid"].to(group["src_normal"].dtype)], 2),
            plucker=group["src_plucker"],
        )
        total = 0
        for name, x in inputs.items():
            is_present = group["src_has"][:, R.CH[name]].repeat_interleave(t)[:, None, None]
            encoded = self.encoders[name](x.flatten(0, 1))
            total = total + torch.where(is_present, encoded, self.missing[name].to(encoded.dtype))
        return total


class ReferenceBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def forward(self, x: Float[Tensor, "N L D"], rope: PictureRope) -> Float[Tensor, "N L D"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class ReferenceEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.kind_embedding = nn.Embedding(len(R.REF_KINDS), cfg.dim)
        self.blocks = nn.ModuleList((ReferenceBlock(cfg.dim, cfg.heads) for _ in range(cfg.ref_layers)))

    def forward(
        self, rgb_tokens: Float[Tensor, "N L D"], kind: Int[Tensor, "N"], rope: PictureRope
    ) -> Float[Tensor, "N L D"]:
        tokens = rgb_tokens + self.kind_embedding(kind)[:, None]
        for block in self.blocks:
            tokens = block(tokens, rope)
        return tokens


@dataclasses.dataclass
class ReferenceKeys:
    tokens: Float[Tensor, "Sr D"]
    match_shares: Float[Tensor, "Sr K"] | None
    layout: KeySegments
    projection_cache: dict | None = None
    reference_offsets: Int[Tensor, "R+1"] | None = None
    reference_grids: Int[Tensor, "R 2"] | None = None


@dataclasses.dataclass
class ReferenceReuse:
    inputs: tuple = ()
    versions: tuple = ()
    sample_offsets: Int[Tensor, "B+1"] | None = None
    keys: ReferenceKeys | None = None

    def store(self, batch: R.Batch, sample_offsets: Int[Tensor, "B+1"], keys: ReferenceKeys) -> ReferenceKeys:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class Block(nn.Module):
    SUBLAYERS = ("frame", "cross_view", "reference", "memory", "mlp")

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        dim, heads = (cfg.dim, cfg.heads)
        self.frame_attention = Attention(dim, heads, cfg.qk_norm)
        self.cross_view_attention = Attention(dim, heads, cfg.qk_norm)
        self.reference_attention = Attention(dim, heads, cfg.qk_norm, null_key=True, match=cfg.match_labels > 0)
        self.memory_attention = Attention(dim, heads, cfg.qk_norm, null_key=True)
        self.memory_time = nn.Linear(16, dim)
        self.mlp = Mlp(dim, cfg.mlp_ratio)
        self.norms = nn.ModuleDict({name: nn.LayerNorm(dim) for name in self.SUBLAYERS})
        self.gates = nn.ParameterDict({name: nn.Parameter(torch.zeros(dim)) for name in self.SUBLAYERS})

    def forward(self, x: Float[Tensor, "S D"], context: BlockContext) -> Float[Tensor, "S D"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class ResidualConvUnit(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1, self.conv2 = (
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: Float[Tensor, "N C H W"]) -> Float[Tensor, "N C H W"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class FusionBlock(nn.Module):
    def __init__(self, channels: int, takes_skip: bool = True):
        super().__init__()
        self.skip_unit = ResidualConvUnit(channels) if takes_skip else None
        self.refine_unit = ResidualConvUnit(channels)
        self.project = nn.Conv2d(channels, channels, 1)

    def forward(
        self, x: Float[Tensor, "N C H W"], skip: Float[Tensor, "N C H W"] | None = None, size=None
    ) -> Float[Tensor, "N C H2 W2"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class DPTDecoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        dim, features = (cfg.dim, cfg.decoder_features)
        channels = [max(dim // 8, 16), max(dim // 4, 16), max(dim // 2, 16), dim]
        self.project = nn.ModuleList((nn.Conv2d(dim, level_channels, 1) for level_channels in channels))
        self.resample = nn.ModuleList(
            [
                nn.ConvTranspose2d(channels[0], channels[0], 4, 4),
                nn.ConvTranspose2d(channels[1], channels[1], 2, 2),
                nn.Identity(),
                nn.Conv2d(channels[3], channels[3], 3, 2, 1),
            ]
        )
        self.to_features = nn.ModuleList(
            (nn.Conv2d(level_channels, features, 3, padding=1, bias=False) for level_channels in channels)
        )
        self.fusion = nn.ModuleList((FusionBlock(features, takes_skip=level < 3) for level in range(4)))
        self.head = nn.Sequential(nn.Conv2d(features, features // 2, 3, padding=1), nn.GELU())
        skip = cfg.skip_channels
        extra = 4 if cfg.same_view_fusion and cfg.same_view_pixel_skip else 0
        self.source_skip = nn.Sequential(
            nn.Conv2d(9 + extra, skip, 3, padding=1), nn.GELU(), nn.Conv2d(skip, skip, 3, padding=1), nn.GELU()
        )
        self.output = nn.Sequential(
            nn.Conv2d(features // 2 + skip, skip, 3, padding=1), nn.GELU(), nn.Conv2d(skip, 3, 3, padding=1)
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(
        self,
        trunk_features: list[Float[Tensor, "N T L D"]],
        group: Group,
        extra_skip: Float[Tensor, "N T 4 H W"] | None = None,
    ) -> Float[Tensor, "N T 3 H W"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


@dataclasses.dataclass
class ViewTokens:
    tokens: Float[Tensor, "Sfull D"]
    positions: Float[Tensor, "Sfull 2"]
    match_shares: Float[Tensor, "Sfull K"] | None
    token_layout: R.TokenLayout


@dataclasses.dataclass
class TrunkSequence:
    tokens: Float[Tensor, "S D"]
    positions: Float[Tensor, "S 2"]
    match_shares: Float[Tensor, "S K"] | None
    token_view: Int[Tensor, "S"]
    token_frame: Int[Tensor, "S"]
    view_frame_offsets: Int[Tensor, "Vb*T+1"]
    sample_frame_offsets: Int[Tensor, "B*T+1"]
    sample_offsets: Int[Tensor, "B+1"]
    segment_view: Int[Tensor, "Vb*T"]
    segment_frame: Int[Tensor, "Vb*T"]
    kept_rows: Int[Tensor, "Sp"]
    full_length: int
    n_views: int
    n_frames: int
    patch_rows: Int[Tensor, "Sp"] | None = None
    token_is_register: Bool[Tensor, "S"] | None = None

    def restore(self, x: Float[Tensor, "S C"]) -> Float[Tensor, "Sfull C"]:
        patches = x if self.patch_rows is None else x[self.patch_rows]
        return x.new_zeros(self.full_length, x.shape[1]).index_copy(0, self.kept_rows, patches)


def drop_unread_frames(
    view_tokens: ViewTokens, view_frame_valid: Bool[Tensor, "Vb T"], view_layout: R.ViewLayout
) -> TrunkSequence:
    layout, device = (view_tokens.token_layout, view_tokens.tokens.device)
    token_view, token_frame = (layout.token_view.to(device), layout.token_frame.to(device))
    token_is_kept = view_frame_valid[token_view, token_frame]
    kept_rows = torch.nonzero(token_is_kept).flatten()
    kept_before = F.pad(token_is_kept.long().cumsum(0), (1, 0))
    recount = lambda offsets: kept_before[offsets.to(device).long()]
    first_rows = layout.view_frame_offsets[:-1].long()
    kept_view = token_view[kept_rows]
    shares = view_tokens.match_shares
    return TrunkSequence(
        tokens=view_tokens.tokens[kept_rows],
        positions=view_tokens.positions[kept_rows],
        match_shares=None if shares is None else shares[kept_rows].to(view_tokens.tokens.dtype),
        token_view=kept_view,
        token_frame=token_frame[kept_rows],
        view_frame_offsets=recount(layout.view_frame_offsets),
        sample_frame_offsets=recount(layout.sample_frame_offsets),
        sample_offsets=recount(layout.sample_offsets),
        segment_view=layout.token_view[first_rows],
        segment_frame=layout.token_frame[first_rows],
        kept_rows=kept_rows,
        full_length=len(token_is_kept),
        n_views=view_layout.n_ids,
        n_frames=view_frame_valid.shape[1],
    )


def append_registers(trunk: TrunkSequence, registers: Float[Tensor, "Rg D"]) -> TrunkSequence:
    device, dtype = (trunk.tokens.device, trunk.tokens.dtype)
    n_registers, n_patches = (len(registers), len(trunk.tokens))
    old_offsets = trunk.view_frame_offsets.to(device).long()
    segment_length = old_offsets.diff()
    is_read = segment_length > 0
    registers_before = F.pad((is_read.long() * n_registers).cumsum(0), (1, 0))
    new_offsets = old_offsets + registers_before

    def shift(offsets: Int[Tensor, "G2+1"]) -> Int[Tensor, "G2+1"]:
        offsets = offsets.to(device).long()
        return offsets + registers_before[torch.searchsorted(old_offsets, offsets)]

    token_segment = torch.repeat_interleave(
        torch.arange(len(segment_length), device=device), segment_length, output_size=n_patches
    )
    patch_rows = torch.arange(n_patches, device=device) + registers_before[token_segment]
    read_segments = torch.nonzero(is_read).flatten()
    register_rows = (
        (new_offsets[read_segments + 1] - n_registers)[:, None] + torch.arange(n_registers, device=device)
    ).flatten()
    n_new = n_patches + len(register_rows)
    order = torch.empty(n_new, dtype=torch.long, device=device)
    order[patch_rows] = torch.arange(n_patches, device=device)
    order[register_rows] = n_patches + torch.arange(len(register_rows), device=device)
    with_registers = lambda patch_values, register_values: torch.cat([patch_values, register_values])[order]
    n_read = len(read_segments)
    register_view = trunk.segment_view.to(device)[read_segments].repeat_interleave(n_registers)
    register_frame = trunk.segment_frame.to(device)[read_segments].repeat_interleave(n_registers)
    shares = trunk.match_shares
    return dataclasses.replace(
        trunk,
        tokens=with_registers(trunk.tokens, registers.to(dtype).repeat(n_read, 1)),
        positions=with_registers(trunk.positions, trunk.positions.new_zeros(len(register_rows), 2)),
        match_shares=None
        if shares is None
        else with_registers(shares, shares.new_zeros(len(register_rows), shares.shape[1])),
        token_view=with_registers(trunk.token_view, register_view),
        token_frame=with_registers(trunk.token_frame, register_frame),
        view_frame_offsets=new_offsets,
        sample_frame_offsets=shift(trunk.sample_frame_offsets),
        sample_offsets=shift(trunk.sample_offsets),
        patch_rows=patch_rows,
        token_is_register=with_registers(
            torch.zeros(n_patches, dtype=torch.bool, device=device),
            torch.ones(len(register_rows), dtype=torch.bool, device=device),
        ),
    )


def backbone_tokens(batch: R.Batch, with_memory: bool = True) -> int:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class TrunkBase(nn.Module):
    ADDED_OPTION_PREFIXES = (
        "position_embedding.",
        "view_embedding",
        "same_view_fusion.",
        ".reference_detail_attention.ignore_key_scale",
        "generator.bind.",
        "generator.mem_",
    )

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        head_dim = cfg.dim // cfg.heads
        assert cfg.dim % cfg.heads == 0 and head_dim % 4 == 0, "dim / heads must be a multiple of 4 (2D RoPE)"
        assert cfg.patch == 16, "the DINOv3 patch and the decoder assume 16 px tokens"
        assert not cfg.match_labels or (head_dim + cfg.match_labels) % 8 == 0, (
            "head dim + match_labels must be a multiple of 8 (the flash kernel)"
        )
        assert cfg.class_embedding in (None, 0, 4, 5), f"class_embedding: 5, 4 or null, not {cfg.class_embedding}"
        assert cfg.registers >= 0
        self.backbone = Backbone(cfg.backbone, cfg.backbone_lora, checkpoint=cfg.backbone_checkpoint)
        self.rgb_encoder = RgbEncoder(cfg, self.backbone.dim)
        self.gbuffer_encoder = GBufferEncoder(cfg)
        self.reference_encoder = ReferenceEncoder(cfg)
        self.blocks = nn.ModuleList((Block(cfg) for _ in range(cfg.depth)))
        self.out_norm = nn.LayerNorm(cfg.dim)
        self.decoder = DPTDecoder(cfg)
        self.decoder_layers = cfg.decoder_layers or tuple(
            (max(0, round(cfg.depth * f) - 1) for f in (0.25, 0.5, 0.75, 1.0))
        )
        assert len(self.decoder_layers) == 4 and all((0 <= i < cfg.depth for i in self.decoder_layers)), (
            f"decoder_layers {self.decoder_layers} must be 4 block indices below depth {cfg.depth}"
        )
        self.missing_rgb = nn.Parameter(torch.zeros(cfg.dim)) if cfg.missing_rgb else None
        self.class_embedding = nn.Parameter(torch.zeros(cfg.class_embedding, cfg.dim)) if cfg.class_embedding else None
        if cfg.class_embedding:
            self.register_buffer("id_to_class", class_of_id(cfg.class_embedding), persistent=False)
        self.register_tokens = nn.Parameter(torch.zeros(cfg.registers, cfg.dim)) if cfg.registers else None
        assert cfg.position_embedding in (None, "all"), f"position_embedding: all or null, not {cfg.position_embedding}"
        assert cfg.view_embedding >= 0
        self.position_embedding = None
        if cfg.position_embedding == "all":
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        self.view_embedding = nn.Parameter(torch.zeros(cfg.view_embedding, cfg.dim)) if cfg.view_embedding else None
        self.same_view_fusion = None
        if cfg.same_view_fusion:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        self.reference_reuse: ReferenceReuse | None = None
        self.init_weights()

    def init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and (
                not name.startswith(("backbone.", "position_embedding.", "same_view_fusion."))
            ):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.zeros_(self.decoder.output[-1].weight)
        nn.init.zeros_(self.decoder.output[-1].bias)
        for module in self.modules():
            if isinstance(module, Attention) and module.match_q is not None:
                raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=0.02)
        if self.position_embedding is not None:
            self.position_embedding.init_weights(self.cfg.position_embedding_init)
        if self.view_embedding is not None:
            nn.init.normal_(self.view_embedding, std=0.02)
        if self.same_view_fusion is not None:
            self.same_view_fusion.init_weights()

    def forward(
        self,
        batch: R.Batch,
        memory: MemoryCache | None = None,
        memory_time_offset: Float[Tensor, "Vb"] | None = None,
        memory_images: dict[str, Float[Tensor, "N 3 H W"]] | None = None,
        return_memory: bool = False,
        memory_keep: Bool[Tensor, "Vb"] | None = None,
    ) -> dict:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def encode_views(
        self, views: dict[str, Group], match_table: Int[Tensor, "B 256"], view_layout: R.ViewLayout
    ) -> ViewTokens:
        cfg = self.cfg
        device = next(iter(views.values()))["src_rgb"].device
        tokens, positions, shares = ({}, {}, {})
        for key, group in views.items():
            n, t, _, height, width = group["src_rgb"].shape
            grid_height, grid_width = (height // cfg.patch, width // cfg.patch)
            tokens[key] = self.encode_source(group)
            positions[key] = self.view_positions(n, t, grid_height, grid_width, device)
            if cfg.match_labels:
                table = match_table[group["sample"]].repeat_interleave(t, 0)
                shares[key] = self.compute_match_shares(group["src_iid"].flatten(0, 1), table).view(
                    n, t, -1, cfg.match_labels
                )
        sequence, token_layout = view_layout.to_sequence(tokens)
        return ViewTokens(
            tokens=sequence,
            positions=view_layout.to_sequence(positions)[0],
            match_shares=view_layout.to_sequence(shares)[0] if shares else None,
            token_layout=token_layout,
        )

    def encode_source(self, group: Group) -> Float[Tensor, "N T L D"]:
        n, t = group["src_rgb"].shape[:2]
        rgb_tokens = self.rgb_encoder(group["src_rgb"].flatten(0, 1), self.backbone)
        if self.missing_rgb is not None:
            has_rgb = group["src_has"][:, R.CH["rgb"]].repeat_interleave(t)[:, None, None]
            rgb_tokens = torch.where(has_rgb, rgb_tokens, self.missing_rgb.to(rgb_tokens.dtype))
        tokens = rgb_tokens + self.gbuffer_encoder(group)
        if self.class_embedding is not None:
            tokens = tokens + self.class_term(group["src_iid"].flatten(0, 1)).to(tokens.dtype)
        if self.position_embedding is not None:
            height, width = group["src_rgb"].shape[-2:]
            tokens = tokens + PositionEmbedding.term(
                self.position_embedding.source, height // self.cfg.patch, width // self.cfg.patch, tokens.device
            ).to(tokens.dtype)
        return tokens.view(n, t, -1, tokens.shape[-1])

    def class_term(self, iid: Shaped[Tensor, "N H W"]) -> Float[Tensor, "N L D"]:
        shares = patch_class_shares(iid, self.id_to_class, len(self.class_embedding), self.cfg.patch)
        return shares @ self.class_embedding

    def view_positions(self, n: int, t: int, grid_height: int, grid_width: int, device) -> Float[Tensor, "N T L 2"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def match_table(self, batch: R.Batch, device) -> Int[Tensor, "B 256"]:
        ids = batch["match_ids"].to(device)[:, : self.cfg.match_labels].long()
        labels = torch.arange(ids.shape[1], device=device).expand_as(ids)
        return torch.full((len(ids), 256), -1, dtype=torch.long, device=device).scatter_(
            1, ids, torch.where(ids != R.IID_INVALID, labels, -1)
        )

    def compute_match_shares(self, iid: Shaped[Tensor, "N H W"], table: Int[Tensor, "N 256"]) -> Float[Tensor, "N L K"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    @staticmethod
    def time_features(seconds: Float[Tensor, "*b"]) -> Float[Tensor, "*b 16"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def _empty_vit(cls, name):
    import json as _json
    from transformers import DINOv3ViTConfig

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", name + ".json")
    with open(path) as f:
        cfg = _json.load(f)
    return cls(DINOv3ViTConfig(**cfg)).to(torch.float32)
