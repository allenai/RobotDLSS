from __future__ import annotations
import dataclasses
import functools
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int, Shaped
from torch import Tensor
from . import batching as R
from . import layers as M

PATCH = 16


@dataclasses.dataclass
class TrunkConfig:
    summarizer_layers: int = 4
    summarizer_registers: int = 64
    pixel_injection: bool = True
    film: bool = True
    output: str = "residual"
    backbone_train: str = "full"
    backbone_last_layers: int = 0
    camera_dropout: float = 0.3
    camera_dropout_sample: float = 0.1
    history_depth_dropout: float = 0.5
    camera_jitter: float = 0.0
    camera_jitter_shift: float = 0.75
    camera_jitter_roll_deg: float = 0.5
    camera_jitter_focal: float = 0.01
    ray_scales: int = 6
    ray_directions: int = 4
    ray_wavelength_min: float = 1.5
    ray_wavelength_max: float = 56.0
    ray_bonus_min: float = 0.5
    ray_bonus_max: float = 8.0
    ray_width_min: float = 0.5
    ray_width_max: float = 3.0
    ray_spectrum: str = "real"
    ray_offset_max: float = 0.0
    ray_evidence: str = "none"
    offset_network_range: float = 0.0
    max_history: int = 8
    flow_head: bool = False
    instance_codes: int = 0
    instance_cnn: int = 0
    instance_cnn_width: int = 32
    instance_cnn_classes: int = 5
    instance_score: float = 0.0
    ray_ignore_gate: bool = False
    ray_ignore_gate_init: float = -0.5
    ray_ignore_gate_cnn: bool = False
    ignore_gate_loss: float = 0.0
    keep_gate_loss: float = 0.0
    ignore_key_weight: bool = False
    instance_skip_gate: bool = False
    instance_skip_init: float = -6.0
    instance_decode_cls: float = 0.0
    instance_decode_aff: float = 0.0
    instance_decode_dim: int = 16
    instance_decode_patches: int = 4096
    ray_offcentre: bool = False
    ray_offcentre_depths: int = 16
    ray_offcentre_range: tuple = (0.3, 8.0)
    ray_offcentre_prior_sigma: float = 1.0
    ray_offcentre_occlusion: float = 0.03
    ray_offcentre_gamma_init: float = 0.0
    block_style: str = "gated"
    block_out_init: str = "zero"
    film_modules: bool = True
    flow_steps: int = 8
    flow_loss_weight: float = 1.0
    flow_infill_weight: float = 2.0
    flow_max_pictures: int = 48


def float32_geometry(function):

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            return function(*args, **kwargs)

    return wrapper


@dataclasses.dataclass
class PictureCameras:
    intrinsics: Float[Tensor, "P 3 3"]
    camera_to_world: Float[Tensor, "P 4 4"]
    is_valid: Bool[Tensor, "P"]
    group: Int[Tensor, "P"]

    @staticmethod
    def cat(parts: list[PictureCameras]) -> PictureCameras:
        return PictureCameras(
            *(torch.cat([getattr(p, f.name) for p in parts]) for f in dataclasses.fields(PictureCameras))
        )

    @staticmethod
    def empty(device) -> PictureCameras:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def patch_pixel_centres(rows: int, cols: int, device) -> Float[Tensor, "L 2"]:
    v, u = torch.meshgrid(
        torch.arange(rows, device=device) * PATCH + (PATCH - 1) / 2,
        torch.arange(cols, device=device) * PATCH + (PATCH - 1) / 2,
        indexing="ij",
    )
    return torch.stack([u, v], -1).reshape(-1, 2).float()


def rays_in_camera(pixel: Float[Tensor, "... 2"], intrinsics: Float[Tensor, "... 3 3"]) -> Float[Tensor, "... 3"]:
    homogeneous = torch.cat([pixel, torch.ones_like(pixel[..., :1])], -1)
    usable = torch.linalg.det(intrinsics).abs() > 1e-09
    eye = torch.eye(3, device=intrinsics.device, dtype=intrinsics.dtype)
    intrinsics = torch.where(usable[..., None, None], intrinsics, eye)
    solved = (torch.linalg.inv(intrinsics) @ homogeneous[..., None])[..., 0]
    return torch.stack([solved[..., 0], -solved[..., 1], -torch.ones_like(solved[..., 0])], -1)


def project_direction(
    direction: Float[Tensor, "... 3"], intrinsics: Float[Tensor, "... 3 3"], camera_to_world: Float[Tensor, "... 4 4"]
) -> tuple[Tensor, Tensor]:
    in_camera = (camera_to_world[..., :3, :3].transpose(-1, -2) @ direction[..., None])[..., 0]
    flipped = torch.stack([in_camera[..., 0], -in_camera[..., 1], -in_camera[..., 2]], -1)
    image = (intrinsics @ flipped[..., None])[..., 0]
    depth = image[..., 2]
    return (image[..., :2] / depth.clamp_min(1e-06)[..., None], depth > 1e-06)


def picture_positions(rows: int, cols: int, device) -> Float[Tensor, "L 2"]:
    longest = max(rows, cols)
    ys = (torch.arange(rows, device=device) + 0.5) / longest * 2 - 1
    xs = (torch.arange(cols, device=device) + 0.5) / longest * 2 - 1
    return torch.stack(torch.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)


def pixel_to_position(pixel: Float[Tensor, "... 2"], longest: Float[Tensor, "..."]) -> Float[Tensor, "... 2"]:
    return torch.stack([pixel[..., 1], pixel[..., 0]], -1).add(0.5).div(PATCH).div(longest[..., None]) * 2 - 1


@dataclasses.dataclass
class QueryRays:
    patch_coord: Float[Tensor, "Sq 2"]
    position: Float[Tensor, "Sq 2"]
    is_valid: Bool[Tensor, "Sq"]
    half_longest: Float[Tensor, "Sq"] | None = None
    waves: Float[Tensor, "Sq 2M"] | None = None
    rope: tuple | None = None
    ids: Float[Tensor, "Sq C"] | None = None
    inst: Float[Tensor, "Sq F"] | None = None
    dom_id: Int[Tensor, "Sq"] | None = None
    dom_share: Float[Tensor, "Sq"] | None = None
    slot_share: Float[Tensor, "Sq K"] | None = None

    def prepare(self, frequencies: Tensor, head_width: int, rope_base: float, dtype) -> QueryRays:
        waves = (fourier_features(self.patch_coord, frequencies) * self.is_valid[:, None]).to(dtype)
        return dataclasses.replace(
            self, waves=waves, rope=half_rope_tables(self.position, head_width, rope_base, dtype)
        )


@dataclasses.dataclass
class RayKeys:
    tokens: Float[Tensor, "Sk D"]
    layout: M.KeySegments
    row_patch_coord: Float[Tensor, "Sr 2"]
    row_position: Float[Tensor, "Sr 2"]
    row_is_valid: Bool[Tensor, "Sr"]
    key_bias: Float[Tensor, "Sk D"] | None = None
    row_waves: Float[Tensor, "Sr 2M"] | None = None
    row_rope: tuple | None = None
    row_evidence: Float[Tensor, "Sr 3"] | None = None
    row_half_longest: Float[Tensor, "Sr"] | None = None
    key_ids: Float[Tensor, "Sk C"] | None = None
    row_ids: Float[Tensor, "Sr C"] | None = None
    key_ignore: Float[Tensor, "Sk"] | None = None
    key_inst: Float[Tensor, "Sk F"] | None = None
    key_dom: Int[Tensor, "Sk"] | None = None
    key_dom_share: Float[Tensor, "Sk"] | None = None
    row_slot: Int[Tensor, "Sr"] | None = None
    mask_logit: float = 30.0
    row_epi_waves: Float[Tensor, "Sr J 2M"] | None = None
    row_epi_logit: Float[Tensor, "Sr J"] | None = None
    row_epi_any: Bool[Tensor, "Sr"] | None = None

    def prepare(self, frequencies: Tensor, head_width: int, rope_base: float, dtype) -> RayKeys:
        valid = self.row_is_valid[:, None]
        waves = (fourier_features(self.row_patch_coord, frequencies) * valid).to(dtype)
        evidence = (torch.cat([torch.ones_like(self.row_position[:, :1]), self.row_position], -1) * valid).to(dtype)
        row_ids = None
        if self.key_ids is not None:
            row_ids = torch.cat([self.key_ids.new_zeros(1, self.key_ids.shape[1]), self.key_ids])[self.layout.key_rows]
        return dataclasses.replace(
            self,
            row_waves=waves,
            row_evidence=evidence,
            row_ids=row_ids,
            row_rope=half_rope_tables(self.row_position, head_width, rope_base, dtype),
        )


def patch_dominant(iid: Tensor) -> tuple[Tensor, Tensor]:
    n, H, W = iid.shape
    h, w = (H // PATCH, W // PATCH)
    cells = (
        iid[:, : h * PATCH, : w * PATCH]
        .long()
        .view(n, h, PATCH, w, PATCH)
        .permute(0, 1, 3, 2, 4)
        .reshape(n, h * w, PATCH * PATCH)
    )
    dom = torch.mode(cells, dim=-1).values
    return (dom, (cells == dom[..., None]).float().mean(-1))


@torch.no_grad()
@float32_geometry
def map_keys_into_views(
    layout: M.KeySegments,
    segment_cameras: PictureCameras,
    segment_longest: Tensor,
    key_picture: Int[Tensor, "Sk"],
    key_pixel: Float[Tensor, "Sk 2"],
    key_cameras: PictureCameras,
    segment_of_layout: Int[Tensor, "G"],
) -> tuple[Tensor, Tensor, Tensor]:
    rows = layout.key_rows
    row_segment = segment_of_layout.repeat_interleave(layout.key_offsets.diff().long(), output_size=len(rows))
    key = rows - 1
    has_key = key >= 0
    key = key.clamp_min(0)
    if len(key_picture) == 0:
        zeros = torch.zeros(len(rows), 2, device=rows.device)
        return (zeros, zeros, torch.zeros(len(rows), dtype=torch.bool, device=rows.device))
    picture = key_picture[key]
    has_geometry = has_key & (picture >= 0)
    picture = picture.clamp_min(0)
    k_intrinsics, k_pose = (key_cameras.intrinsics[picture], key_cameras.camera_to_world[picture])
    v_intrinsics, v_pose = (segment_cameras.intrinsics[row_segment], segment_cameras.camera_to_world[row_segment])
    direction = (k_pose[:, :3, :3] @ rays_in_camera(key_pixel[key], k_intrinsics)[..., None])[..., 0]
    mapped, in_front = project_direction(direction, v_intrinsics, v_pose)
    same_centre = (k_pose[:, :3, 3] - v_pose[:, :3, 3]).norm(dim=-1) < 1e-05
    valid = (
        has_geometry
        & key_cameras.is_valid[picture]
        & segment_cameras.is_valid[row_segment]
        & (key_cameras.group[picture] == segment_cameras.group[row_segment])
        & same_centre
        & in_front
        & (mapped.abs() < 100000.0).all(-1)
    )
    mapped = torch.where(valid[:, None], mapped, 0.0)
    position = torch.where(valid[:, None], pixel_to_position(mapped, segment_longest[row_segment]), 0.0)
    return (mapped / PATCH, position, valid)


@torch.no_grad()
@float32_geometry
def offcentre_candidates(
    layout: M.KeySegments,
    segment_cameras: PictureCameras,
    key_picture: Int[Tensor, "Sk"],
    key_pixel: Float[Tensor, "Sk 2"],
    key_cameras: PictureCameras,
    segment_of_layout: Int[Tensor, "G"],
    same_centre_valid: Bool[Tensor, "Sr"],
    key_depth: Float[Tensor, "Sk"] | None,
    segment_depth: dict,
    frequencies: Float[Tensor, "M 2"],
    trunk_cfg: TrunkConfig,
    dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    rows = layout.key_rows
    J, device = (int(trunk_cfg.ray_offcentre_depths), rows.device)
    n_freq = len(frequencies)
    empty = (
        torch.zeros(len(rows), J, 2 * n_freq, device=device, dtype=dtype),
        torch.full((len(rows), J), float("-inf"), device=device),
        torch.zeros(len(rows), dtype=torch.bool, device=device),
    )
    if len(key_picture) == 0 or len(rows) == 0:
        return empty
    row_segment = segment_of_layout.repeat_interleave(layout.key_offsets.diff().long(), output_size=len(rows))
    key = rows - 1
    has_key = key >= 0
    key = key.clamp_min(0)
    picture = key_picture[key]
    has_geometry = has_key & (picture >= 0)
    picture = picture.clamp_min(0)
    k_intrinsics, k_pose = (key_cameras.intrinsics[picture], key_cameras.camera_to_world[picture])
    v_intrinsics, v_pose = (segment_cameras.intrinsics[row_segment], segment_cameras.camera_to_world[row_segment])
    other_centre = (k_pose[:, :3, 3] - v_pose[:, :3, 3]).norm(dim=-1) >= 1e-05
    on = (
        has_geometry
        & key_cameras.is_valid[picture]
        & segment_cameras.is_valid[row_segment]
        & (key_cameras.group[picture] == segment_cameras.group[row_segment])
        & other_centre
        & ~same_centre_valid
    )
    if not bool(on.any()):
        return empty
    idx = torch.nonzero(on).flatten()
    seg = row_segment[idx]
    lo_hi = segment_depth["range"][seg].float().clamp_min(0.01)
    log_lo, log_hi = (lo_hi[:, 0].log(), torch.maximum(lo_hi[:, 1], lo_hi[:, 0] * 1.01).log())
    steps = torch.linspace(0, 1, J, device=device)
    log_z = log_lo[:, None] + (log_hi - log_lo)[:, None] * steps[None]
    ray = rays_in_camera(key_pixel[key[idx]], k_intrinsics[idx])
    points = (
        k_pose[idx, None, :3, 3]
        + (k_pose[idx, None, :3, :3] @ (ray[:, None, :, None] * log_z.exp()[..., None, None]))[..., 0]
    )
    in_query = (v_pose[idx, None, :3, :3].transpose(-1, -2) @ (points - v_pose[idx, None, :3, 3])[..., None])[..., 0]
    flipped = torch.stack([in_query[..., 0], -in_query[..., 1], -in_query[..., 2]], -1)
    image = (v_intrinsics[idx, None] @ flipped[..., None])[..., 0]
    z_q = image[..., 2]
    pixel = image[..., :2] / z_q.clamp_min(1e-06)[..., None]
    grid = segment_depth["grid"][seg].float()
    H, W = (grid[:, 0:1] * PATCH, grid[:, 1:2] * PATCH)
    ok = (
        (z_q > 0.001)
        & (pixel[..., 0] >= 0)
        & (pixel[..., 0] < W)
        & (pixel[..., 1] >= 0)
        & (pixel[..., 1] < H)
        & torch.isfinite(pixel).all(-1)
    )
    patch_row = (pixel[..., 1] / PATCH).floor().clamp(0, 1000000.0).long()
    patch_col = (pixel[..., 0] / PATCH).floor().clamp(0, 1000000.0).long()
    flat = (
        patch_row.clamp(max=grid[:, 0:1].long() - 1) * grid[:, 1:2].long()
        + patch_col.clamp(max=grid[:, 1:2].long() - 1)
    ).clamp_min(0)
    table = segment_depth["patch"]
    surface = table[seg[:, None].expand_as(flat), flat.clamp(max=table.shape[1] - 1)]
    ok &= ~((surface > 0) & (surface < z_q * (1 - float(trunk_cfg.ray_offcentre_occlusion)) - 0.03))
    logit = torch.zeros_like(log_z)
    if key_depth is not None:
        d_k = key_depth[key[idx]].float()
        bin_width = ((log_hi - log_lo) / max(J - 1, 1)).clamp_min(0.001)
        prior = (
            -0.5
            * (
                (log_z - d_k.clamp_min(0.001).log()[:, None])
                / (float(trunk_cfg.ray_offcentre_prior_sigma) * bin_width[:, None])
            )
            ** 2
        )
        logit = torch.where((d_k > 0)[:, None], prior, logit)
    logit = torch.where(ok, logit, torch.full_like(logit, float("-inf")))
    waves = (
        fourier_features(torch.where(ok[..., None], pixel / PATCH, 0.0).reshape(-1, 2), frequencies).view(
            len(idx), J, -1
        )
        * ok[..., None]
    )
    out_waves, out_logit, out_any = empty
    out_waves = out_waves.index_copy(0, idx, waves.to(dtype))
    out_logit = out_logit.index_copy(0, idx, logit)
    out_any = out_any.index_copy(0, idx, ok.any(-1))
    return (out_waves, out_logit, out_any)


def offcentre_key_waves(attention: "RayReadAttention", source: Float[Tensor, "Sk D"], keys: "RayKeys") -> Tensor:
    content = attention.offcentre_from_content(source).float()
    content = torch.cat([content.new_zeros(1, content.shape[1]), content])[keys.layout.key_rows]
    logit = keys.row_epi_logit + content
    logit = torch.where(keys.row_epi_any[:, None], logit, torch.zeros_like(logit))
    weight = torch.softmax(logit, -1) * keys.row_epi_any[:, None]
    return torch.einsum("rj,rjm->rm", weight.to(keys.row_epi_waves.dtype), keys.row_epi_waves)


def ray_frequencies(trunk_cfg: TrunkConfig) -> Float[Tensor, "M 2"]:
    wavelengths = torch.logspace(
        math.log10(trunk_cfg.ray_wavelength_min), math.log10(trunk_cfg.ray_wavelength_max), trunk_cfg.ray_scales
    )
    angles = torch.arange(trunk_cfg.ray_directions) * math.pi / trunk_cfg.ray_directions
    unit = torch.stack([angles.cos(), angles.sin()], -1)
    return ((2 * math.pi / wavelengths)[:, None, None] * unit[None]).reshape(-1, 2)


def rope_half(x: Float[Tensor, "S H Dh"], rope: tuple) -> Float[Tensor, "S H Dh"]:
    cos, sin = rope
    first, second = x.chunk(2, -1)
    return x * cos[:, None] + torch.cat([-second, first], -1) * sin[:, None]


def half_rope_tables(position: Tensor, head_width: int, rope_base: float, dtype) -> tuple:
    return tuple((t.to(dtype) for t in M.rope_tables(position, head_width, rope_base)))


def fourier_features(coord: Float[Tensor, "S 2"], frequencies: Float[Tensor, "M 2"]) -> Float[Tensor, "S 2M"]:
    angle = coord.float() @ frequencies.T
    return torch.cat([angle.cos(), angle.sin()], -1)


def rotate(real: Tensor, imag: Tensor | None, cos: Tensor, sin: Tensor) -> Tensor:
    if imag is None:
        return torch.cat([real * cos, real * sin], -1)
    return torch.cat([real * cos - imag * sin, real * sin + imag * cos], -1)


class RayReadAttention(nn.Module):
    def __init__(self, width: int, heads: int, trunk_cfg: TrunkConfig, rope_base: float, qk_norm: bool = True):
        super().__init__()
        self.heads, self.head_width, self.rope_base = (heads, width // heads, rope_base)
        self.spectrum, self.max_offset, self.evidence = (
            trunk_cfg.ray_spectrum,
            trunk_cfg.ray_offset_max,
            trunk_cfg.ray_evidence,
        )
        if self.spectrum not in ("real", "complex"):
            raise ValueError(f"trunk_cfg.ray_spectrum: real or complex, not {self.spectrum!r}")
        if self.evidence not in ("none", "centroid", "spectrum"):
            raise ValueError(f"trunk_cfg.ray_evidence: none, centroid or spectrum, not {self.evidence!r}")
        n_frequencies = trunk_cfg.ray_scales * trunk_cfg.ray_directions
        evidence_width = {"none": 0, "centroid": 3, "spectrum": 2 * n_frequencies}[self.evidence] * heads
        self.to_q, self.to_kv = (nn.Linear(width, width), nn.Linear(width, 2 * width))
        self.to_out = nn.Linear(width + evidence_width, width)
        self.q_norm = nn.RMSNorm(self.head_width) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_width) if qk_norm else nn.Identity()
        self.null_key_value = nn.Parameter(torch.zeros(2, heads, self.head_width))
        frequencies = ray_frequencies(trunk_cfg)
        self.register_buffer("frequencies", frequencies, persistent=False)
        widths = torch.exp(torch.linspace(math.log(trunk_cfg.ray_width_max), math.log(trunk_cfg.ray_width_min), heads))
        spectrum = torch.exp(-0.5 * widths[:, None] ** 2 * (frequencies**2).sum(-1)[None])
        spectrum = spectrum / spectrum.sum(-1, keepdim=True)
        strength = torch.logspace(
            math.log10(trunk_cfg.ray_bonus_min), math.log10(trunk_cfg.ray_bonus_max), max(heads - 1, 1)
        )
        theta = torch.cat([torch.tensor([-20.0]), torch.log(torch.expm1(strength))])[:heads]
        if self.spectrum == "real":
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        else:
            start = F.softplus(theta)[:, None] * spectrum
            self.query_spectrum = nn.Parameter(torch.stack([start, torch.zeros_like(start)], -1))
            self.query_spectrum_from_content = nn.Linear(width, heads * n_frequencies * 2)
            key_start = torch.zeros(heads, n_frequencies, 2)
            key_start[..., 0] = 2 * math.atanh(0.5)
            self.key_spectrum = nn.Parameter(key_start)
            self.key_spectrum_from_content = nn.Linear(width, heads * n_frequencies * 2)
            self.max_bonus = 2 * trunk_cfg.ray_bonus_max
        self.ignore_gate = None
        if trunk_cfg.ray_ignore_gate:
            self.ignore_gate = nn.Parameter(torch.full((heads,), float(trunk_cfg.ray_ignore_gate_init)))
        inst_width = 8 * trunk_cfg.instance_cnn_width
        self.ignore_from_inst = nn.Linear(inst_width, heads, bias=False) if trunk_cfg.ray_ignore_gate_cnn else None
        self.ignore_key_scale = None
        if trunk_cfg.ignore_key_weight:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        self.skip_q_inst = self.skip_q_content = self.skip_k_inst = self.skip_k_content = self.skip_k_norm = None
        self.skip_q_bias = self.skip_k_bias = None
        if trunk_cfg.instance_skip_gate:
            self.skip_q_inst, self.skip_k_inst = (nn.Linear(inst_width, heads, bias=False) for _ in range(2))
            self.skip_q_content, self.skip_k_content = (nn.Linear(width, heads, bias=False) for _ in range(2))
            self.skip_k_norm = nn.LayerNorm(width)
            self.skip_q_bias = nn.Parameter(torch.full((heads,), float(trunk_cfg.instance_skip_init)))
            self.skip_k_bias = nn.Parameter(torch.full((heads,), float(trunk_cfg.instance_skip_init)))
        self.offcentre_gamma = self.offcentre_from_content = None
        if trunk_cfg.ray_offcentre:
            self.offcentre_gamma = nn.Parameter(torch.zeros(heads))
            self.offcentre_from_content = nn.Linear(width, int(trunk_cfg.ray_offcentre_depths))
            self.offcentre_gamma_init = float(getattr(trunk_cfg, "ray_offcentre_gamma_init", 0.0))
        self.gate_stats = {}
        if self.max_offset > 0:
            self.offset_from_content = nn.Linear(width, heads * 2)
        shift_range = trunk_cfg.ray_offset_max if trunk_cfg.ray_offset_max > 0 else 4.0
        self.register_buffer(
            "evidence_normalizer", torch.tensor([1 / shift_range, 1 / shift_range, 1.0]), persistent=False
        )
        self.keep_evidence, self.last_evidence, self.last_offset = (False, None, None)

    def content_linears(self) -> list[nn.Linear]:
        names = (
            ["bonus_from_content", "amplitude_from_content", "key_gate_from_content"]
            if self.spectrum == "real"
            else ["query_spectrum_from_content", "key_spectrum_from_content"]
        )
        return [getattr(self, name) for name in names + (["offset_from_content"] if self.max_offset > 0 else [])]

    def init_new(self):
        for linear in self.content_linears():
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)
        for linear in (
            self.ignore_from_inst,
            self.skip_q_inst,
            self.skip_k_inst,
            self.skip_q_content,
            self.skip_k_content,
        ):
            if linear is not None:
                nn.init.zeros_(linear.weight)
        if self.offcentre_from_content is not None:
            nn.init.zeros_(self.offcentre_from_content.weight)
            nn.init.zeros_(self.offcentre_from_content.bias)
            with torch.no_grad():
                self.offcentre_gamma.zero_()
                if self.offcentre_gamma_init != 0.0:
                    self.offcentre_gamma.fill_(self.offcentre_gamma_init)

    def query_coefficients(self, x: Float[Tensor, "Sq D"]) -> tuple[Tensor, Tensor | None]:
        n_queries, heads, n_frequencies = (len(x), self.heads, len(self.frequencies))
        if self.spectrum == "real":
            strength = F.softplus(self.bonus_theta[None] + self.bonus_from_content(x).float())
            amplitude = self.bonus_amplitude[None] + self.amplitude_from_content(x).float().view(
                n_queries, heads, n_frequencies
            )
            return (strength[..., None] * amplitude, None)
        coefficient = self.query_spectrum[None] + self.query_spectrum_from_content(x).float().view(
            n_queries, heads, n_frequencies, 2
        )
        peak = (coefficient.square().sum(-1) + 1e-12).sqrt().sum(-1)
        coefficient = coefficient * (self.max_bonus / peak).clamp(max=1.0)[..., None, None]
        return (coefficient[..., 0], coefficient[..., 1])

    def query_waves(
        self, x: Float[Tensor, "Sq D"], query: QueryRays, given_offset: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        n_frequencies = len(self.frequencies)
        if self.max_offset <= 0 and given_offset is None:
            return (query.waves[:, None, :n_frequencies], query.waves[:, None, n_frequencies:])
        offset = torch.zeros(len(x), 1, 2, device=x.device)
        if self.max_offset > 0:
            offset = self.max_offset * torch.tanh(self.offset_from_content(x).float()).view(len(x), self.heads, 2)
        if given_offset is not None:
            offset = offset + given_offset.float()
        if self.keep_evidence:
            self.last_offset = offset.detach()
        angle = (query.patch_coord[:, None].float() + offset) @ self.frequencies.T
        has_camera = query.is_valid[:, None, None]
        return (angle.cos() * has_camera, angle.sin() * has_camera)

    def ignore_logit(self, n_keys: int, ignore: Tensor | None, inst: Tensor | None, device) -> Tensor | None:
        if self.ignore_gate is None and self.ignore_from_inst is None:
            return None
        logit = torch.zeros(n_keys, self.heads, device=device)
        if self.ignore_gate is not None:
            share = ignore.float() if ignore is not None else logit.new_zeros(n_keys)
            logit = logit + share[:, None] * self.ignore_gate.float()[None]
        if self.ignore_from_inst is not None and inst is not None:
            logit = logit + self.ignore_from_inst(inst).float()
        return logit

    def key_coefficients(
        self,
        source: Float[Tensor, "Sk D"],
        layout: M.KeySegments,
        dtype,
        ignore: Float[Tensor, "Sk"] | None = None,
        inst: Float[Tensor, "Sk F"] | None = None,
        share: Float[Tensor, "Sk"] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        heads, n_frequencies = (self.heads, len(self.frequencies))
        ig = self.ignore_logit(len(source), ignore, inst, source.device)
        if ig is not None and share is not None:
            self.note_ignore_stats(ig, share)
        if self.spectrum == "real":
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        raw = self.key_spectrum.to(dtype)[None] + self.key_spectrum_from_content(source).to(dtype).view(
            len(source), heads, n_frequencies, 2
        )
        coefficient = 2 * torch.tanh(0.5 * raw)
        if ig is not None:
            coefficient = coefficient * (2 * torch.sigmoid(ig))[:, :, None, None].to(coefficient.dtype)
        coefficient = torch.cat([coefficient.new_zeros(1, heads, n_frequencies, 2), coefficient])[layout.key_rows]
        return (coefficient[..., 0], coefficient[..., 1])

    def read_centroid(self, readout: Float[Tensor, "Sq H 3"], query: QueryRays) -> Float[Tensor, "Sq H 3"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def read_spectrum(self, readout: Float[Tensor, "Sq H 2M"], query: QueryRays) -> Float[Tensor, "Sq H 2M"]:
        n_frequencies = len(self.frequencies)
        readout = readout.float()
        real, imag = (readout[..., :n_frequencies], readout[..., n_frequencies:])
        cos, sin = (query.waves[:, None, :n_frequencies].float(), query.waves[:, None, n_frequencies:].float())
        spectrum = torch.cat([real * cos + imag * sin, imag * cos - real * sin], -1)
        if self.keep_evidence:
            self.last_evidence = spectrum.detach()
        return spectrum

    @torch.no_grad()
    def note_ignore_stats(self, logit: Tensor, share: Tensor):
        factor = (2 * torch.sigmoid(logit.float())).mean(1)
        on = share >= 0.5
        for name, m in (("ignore_gate/on_ignore", on), ("ignore_gate/other", ~on)):
            total, count = self.gate_stats.get(name, (0.0, 0))
            self.gate_stats[name] = (total + factor[m].sum(), count + m.sum())

    def skip_keep(self, x: Tensor, source: Tensor, query: QueryRays, keys: RayKeys) -> tuple[Tensor, Tensor]:
        z_q = self.skip_q_content(x).float() + self.skip_q_bias.float()[None]
        if query.inst is not None:
            z_q = z_q + self.skip_q_inst(query.inst).float()
        z_k = self.skip_k_content(self.skip_k_norm(source)).float() + self.skip_k_bias.float()[None]
        if keys.key_inst is not None:
            z_k = z_k + self.skip_k_inst(keys.key_inst).float()
        kappa_q, kappa_k = (torch.sigmoid(z_q), torch.sigmoid(z_k))
        with torch.no_grad():
            for name, kappa in (("skip_gate/query", kappa_q), ("skip_gate/key", kappa_k)):
                total, count = self.gate_stats.get(name, (0.0, 0))
                self.gate_stats[name] = (total + kappa.mean(1).sum(), count + len(kappa))
        keep_k = torch.cat([kappa_k.new_zeros(1, self.heads), kappa_k])[keys.layout.key_rows]
        return (1 - kappa_q, 1 - keep_k)

    def forward(
        self,
        x: Float[Tensor, "Sq D"],
        keys: RayKeys,
        query: QueryRays,
        offset: Tensor | None = None,
        return_evidence: bool = False,
        id_strength: Float[Tensor, "H"] | None = None,
    ):
        n_queries, heads, head_width = (len(x), self.heads, self.head_width)
        layout = keys.layout
        stage = torch.profiler.record_function
        span = stage("ray/project")
        span.__enter__()
        source = keys.tokens if keys.key_bias is None else keys.tokens + keys.key_bias
        projected = self.to_kv(source)
        dtype = projected.dtype
        q = self.q_norm(self.to_q(x).view(n_queries, heads, head_width)).to(dtype)
        k, v = projected.view(len(source), 2, heads, head_width).unbind(1)
        k = self.k_norm(k).to(dtype)
        null_key, null_value = (t.to(dtype) for t in self.null_key_value)
        span.__exit__(None, None, None)
        span = stage("ray/gather")
        span.__enter__()
        k = torch.cat([null_key[None], k])[layout.key_rows]
        v = torch.cat([null_value[None], v.contiguous()])[layout.key_rows]
        span.__exit__(None, None, None)
        span = stage("ray/rope")
        span.__enter__()
        q = rope_half(q, query.rope)
        k = rope_half(k, keys.row_rope)
        span.__exit__(None, None, None)
        span = stage("ray/bonus")
        span.__enter__()
        scale = head_width ** (-0.5)
        n_frequencies = len(self.frequencies)
        q_bonus = rotate(*self.query_coefficients(x), *self.query_waves(x, query, offset)) / scale
        share = keys.key_ignore if self.ignore_from_inst is not None else None
        coefficients = self.key_coefficients(
            source, layout, dtype, keys.key_ignore if self.ignore_gate is not None else None, keys.key_inst, share
        )
        k_bonus = rotate(
            *coefficients, keys.row_waves[:, None, :n_frequencies], keys.row_waves[:, None, n_frequencies:]
        )
        if self.offcentre_gamma is not None:
            if keys.row_epi_waves is not None:
                epi = offcentre_key_waves(self, source, keys)
                extra = rotate(*coefficients, epi[:, None, :n_frequencies], epi[:, None, n_frequencies:])
                k_bonus = k_bonus + (self.offcentre_gamma.to(extra.dtype)[None, :, None] * extra).to(k_bonus.dtype)
                with torch.no_grad():
                    for name, value in (
                        ("offcentre/gamma_abs", self.offcentre_gamma.abs().mean()),
                        ("offcentre/rows_share", keys.row_epi_any.float().mean()),
                    ):
                        total, count = self.gate_stats.get(name, (0.0, 0))
                        self.gate_stats[name] = (total + value, count + 1)
            else:
                k_bonus = k_bonus + (
                    self.offcentre_gamma.sum() * 0.0 + self.offcentre_from_content.weight.sum() * 0.0
                ).to(k_bonus.dtype)
        q = torch.cat([q.to(dtype), q_bonus.to(dtype)], -1)
        k = torch.cat([k.to(dtype), k_bonus.to(dtype)], -1)
        if self.evidence == "centroid":
            spare = v.new_zeros(len(v), heads, q_bonus.shape[-1] - 3)
            v = torch.cat([v, keys.row_evidence[:, None].expand(-1, heads, -1).to(v.dtype), spare], -1)
        elif self.evidence == "spectrum":
            v = torch.cat([v, keys.row_waves[:, None].expand(-1, heads, -1).to(v.dtype)], -1)
        else:
            v = F.pad(v, (0, q_bonus.shape[-1]))
        n_bonus = q_bonus.shape[-1]
        if id_strength is not None and query.ids is not None and (keys.row_ids is not None):
            q_ids = id_strength.float()[None, :, None] * query.ids.float()[:, None, :] / scale
            k_ids = keys.row_ids[:, None, :].expand(-1, heads, -1)
            if self.skip_q_bias is not None:
                keep_q, keep_k = self.skip_keep(x, source, query, keys)
                q_ids = q_ids * keep_q[..., None]
                k_ids = k_ids.float() * keep_k[..., None]
            q = torch.cat([q, q_ids.to(dtype)], -1)
            k = torch.cat([k, k_ids.to(dtype)], -1)
            v = F.pad(v, (0, query.ids.shape[-1]))
        if self.ignore_key_scale is not None:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        if keys.row_slot is not None and query.slot_share is not None:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        span.__exit__(None, None, None)
        span = stage("ray/flash")
        span.__enter__()
        out = M.varlen_attention(
            q, k, v, layout.query_offsets, layout.key_offsets, layout.max_query_len, layout.max_key_len, scale
        )
        span.__exit__(None, None, None)
        with stage("ray/out"):
            content, evidence = (out[..., :head_width].reshape(n_queries, -1), None)
            if self.evidence == "centroid":
                evidence = self.read_centroid(out[..., head_width : head_width + 3], query)
                features = evidence * self.evidence_normalizer
            elif self.evidence == "spectrum":
                evidence = features = self.read_spectrum(out[..., head_width : head_width + n_bonus], query)
            if evidence is not None:
                content = torch.cat([content, features.reshape(n_queries, -1).to(content.dtype)], -1)
            result = self.to_out(content.to(x.dtype))
            return (result, evidence) if return_evidence else result


class OffsetNetwork(nn.Module):
    def __init__(self, width: int, heads: int, n_frequencies: int, max_offset: float, hidden: int = 256):
        super().__init__()
        self.heads, self.max_offset = (heads, max_offset)
        evidence_width = heads * 2 * n_frequencies
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width + 2 * evidence_width, hidden), nn.GELU(), nn.Linear(hidden, 2 * heads))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        x: Float[Tensor, "Sq D"],
        spectrum: Float[Tensor, "Sq H 2M"],
        query: QueryRays,
        query_segment: Int[Tensor, "Sq"],
    ) -> Float[Tensor, "Sq H 2"]:
        n_segments = int(query_segment.max()) + 1
        has_camera = query.is_valid[:, None].float()
        own = spectrum.flatten(1).float()
        total = own.new_zeros(n_segments, own.shape[1]).index_add_(0, query_segment, own * has_camera)
        count = own.new_zeros(n_segments, 1).index_add_(0, query_segment, has_camera)
        view_mean = (total / count.clamp_min(1))[query_segment]
        inputs = torch.cat([self.norm(x).float(), own, view_mean], -1)
        return self.max_offset * torch.tanh(self.mlp(inputs)).view(len(x), self.heads, 2)


@dataclasses.dataclass
class PictureGroup:
    tokens: Float[Tensor, "N L D"]
    grid: tuple
    sample: Int[Tensor, "N"]
    order: Int[Tensor, "N"]
    is_history: bool
    cameras: PictureCameras
    rgb: Float[Tensor, "N 3 H W"] | None = None
    seconds: Float[Tensor, "N"] | None = None
    seq: Int[Tensor, "N"] | None = None
    ids: Float[Tensor, "N L C"] | None = None
    ignore: Float[Tensor, "N L"] | None = None
    inst: Float[Tensor, "N L F"] | None = None
    dom: Int[Tensor, "N L"] | None = None
    dom_share: Float[Tensor, "N L"] | None = None
    depth: Float[Tensor, "N L"] | None = None


@dataclasses.dataclass
class GroupSummary:
    patches: Float[Tensor, "N L D"]
    registers: Float[Tensor, "N R D"]


def prefix_layout(token_sample: Int[Tensor, "S"], token_order: Int[Tensor, "S"]) -> M.KeySegments:
    n, device = (len(token_sample), token_sample.device)
    block_start = torch.ones(n, dtype=torch.bool, device=device)
    block_start[1:] = (token_sample[1:] != token_sample[:-1]) | (token_order[1:] != token_order[:-1])
    sample_start = torch.ones(n, dtype=torch.bool, device=device)
    sample_start[1:] = token_sample[1:] != token_sample[:-1]
    starts = torch.nonzero(block_start).flatten()
    ends = torch.cat([starts[1:], torch.tensor([n], device=device)])
    first_of_sample = torch.cummax(torch.where(sample_start, torch.arange(n, device=device), 0), 0).values
    query_offsets = torch.cat([starts, torch.tensor([n], device=device)]).int()
    key_ranges = [[(s, e)] for s, e in zip(first_of_sample[starts].tolist(), ends.tolist())]
    return M.KeySegments.of(query_offsets, key_ranges)


class JointSummarizer(nn.Module):
    def __init__(self, cfg: M.ModelConfig, trunk_cfg: TrunkConfig):
        super().__init__()
        width, heads = (cfg.dim, cfg.heads)
        self.n_registers, self.rope_base = (trunk_cfg.summarizer_registers, cfg.rope_base)
        self.register_start = nn.Parameter(torch.randn(self.n_registers, width) * 0.02)
        self.history_embedding = nn.Parameter(torch.zeros(width))
        layers = trunk_cfg.summarizer_layers
        self.picture_norms = nn.ModuleList((nn.LayerNorm(width) for _ in range(layers)))
        self.picture_attentions = nn.ModuleList((M.Attention(width, heads, cfg.qk_norm) for _ in range(layers)))
        self.joint_norms = nn.ModuleList((nn.LayerNorm(width) for _ in range(layers)))
        self.joint_attentions = nn.ModuleList(
            (M.Attention(width, heads, cfg.qk_norm, null_key=True) for _ in range(layers))
        )
        self.mlp_norms = nn.ModuleList((nn.LayerNorm(width) for _ in range(layers)))
        self.mlps = nn.ModuleList((M.Mlp(width, cfg.mlp_ratio) for _ in range(layers)))

    def forward(self, groups: list[PictureGroup]) -> list[GroupSummary]:
        device = groups[0].tokens.device
        n_registers = self.n_registers
        width = groups[0].tokens.shape[-1]
        dtype = groups[0].tokens.dtype
        sample = torch.cat([g.seq if g.seq is not None else g.sample for g in groups]).long()
        order = torch.cat([g.order for g in groups]).long()
        lengths = torch.cat(
            [torch.full((len(g.sample),), n_registers + g.grid[0] * g.grid[1], device=device) for g in groups]
        )
        running = torch.arange(len(sample), device=device)
        rank = torch.argsort(sample * 1000000 + order * 10000 + running)
        start_sorted = F.pad(lengths[rank].cumsum(0), (1, 0))
        picture_start = torch.empty_like(lengths)
        picture_start[rank] = start_sorted[:-1]
        total = int(start_sorted[-1])
        tokens = torch.zeros(total, width, device=device, dtype=dtype)
        positions = torch.zeros(total, 2, device=device)
        token_sample = torch.zeros(total, dtype=torch.long, device=device)
        token_order = torch.zeros(total, dtype=torch.long, device=device)
        register_rows, patch_rows, first = ([], [], 0)
        for group in groups:
            n, length = (len(group.sample), group.grid[0] * group.grid[1])
            starts = picture_start[first : first + n]
            reg = starts[:, None] + torch.arange(n_registers, device=device)
            pat = starts[:, None] + n_registers + torch.arange(length, device=device)
            registers = self.register_start + self.history_embedding * float(group.is_history)
            tokens = tokens.index_put((reg.flatten(),), registers.to(dtype).repeat(n, 1))
            tokens = tokens.index_put((pat.flatten(),), group.tokens.reshape(-1, width).to(dtype))
            positions[pat.flatten()] = picture_positions(*group.grid, device).repeat(n, 1)
            every = torch.cat([reg, pat], 1).flatten()
            token_sample[every] = (
                (group.seq if group.seq is not None else group.sample).long().repeat_interleave(n_registers + length)
            )
            token_order[every] = group.order.long().repeat_interleave(n_registers + length)
            (register_rows.append(reg), patch_rows.append(pat))
            first += n
        all_register_rows = torch.sort(torch.cat([r.flatten() for r in register_rows])).values
        picture_segments = M.SelfSegments.of(start_sorted.int())
        rope = M.rope_tables(positions, width // self.joint_attentions[0].heads, self.rope_base)
        every_token = prefix_layout(token_sample, token_order)
        registers_only = prefix_layout(token_sample[all_register_rows], token_order[all_register_rows])
        for layer, (picture_norm, picture_attention, joint_norm, joint_attention, mlp_norm, mlp) in enumerate(
            zip(
                self.picture_norms,
                self.picture_attentions,
                self.joint_norms,
                self.joint_attentions,
                self.mlp_norms,
                self.mlps,
            )
        ):
            tokens = tokens + picture_attention(picture_norm(tokens), picture_segments, rope=rope)
            if layer % 2 == 0:
                normed = joint_norm(tokens)
                tokens = tokens + joint_attention(normed, every_token, keys=normed)
            else:
                normed = joint_norm(tokens[all_register_rows])
                update = joint_attention(normed, registers_only, keys=normed)
                tokens = tokens.index_add(0, all_register_rows, update.to(tokens.dtype))
            tokens = tokens + mlp(mlp_norm(tokens))
        return [GroupSummary(tokens[pat], tokens[reg]) for reg, pat in zip(register_rows, patch_rows)]


@dataclasses.dataclass
class SummaryKeys:
    tokens: Float[Tensor, "Sk D"]
    layout: M.KeySegments
    key_rope: tuple
    key_bias: Float[Tensor, "Sk D"] | None = None


@dataclasses.dataclass
class V4Context:
    rope: tuple
    frame_segments: M.SelfSegments
    cross_view_segments: M.SelfSegments
    query: QueryRays
    history: SummaryKeys
    reference_summary: SummaryKeys
    reference_detail: RayKeys
    query_segment: Int[Tensor, "Sq"] | None = None
    id_strength: Float[Tensor, "depth H"] | None = None


class V4Block(nn.Module):
    SUBLAYERS = ("history", "reference_summary", "frame", "cross_view", "reference_detail", "film", "mlp")
    PLAIN_SUBLAYERS = ("reference_summary", "frame", "cross_view", "reference_detail", "mlp")

    def __init__(self, cfg: M.ModelConfig, trunk_cfg: TrunkConfig):
        super().__init__()
        width, heads = (cfg.dim, cfg.heads)
        style = getattr(trunk_cfg, "block_style", "gated")
        if style not in ("gated", "plain"):
            raise ValueError(f"trunk_cfg.block_style: gated or plain, not {style!r}")
        self.plain = style == "plain"
        if self.plain:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        self.history_attention = M.Attention(width, heads, cfg.qk_norm, null_key=True)
        self.reference_summary_attention = M.Attention(width, heads, cfg.qk_norm, null_key=True)
        self.frame_attention = M.Attention(width, heads, cfg.qk_norm)
        self.cross_view_attention = M.Attention(width, heads, cfg.qk_norm)
        self.reference_detail_attention = RayReadAttention(width, heads, trunk_cfg, cfg.rope_base, cfg.qk_norm)
        self.use_film = trunk_cfg.film
        film_modules = getattr(trunk_cfg, "film_modules", True)
        if not film_modules and trunk_cfg.film:
            raise ValueError("trunk_cfg.film_modules false builds no FiLM: set trunk_cfg.film false")
        if film_modules:
            self.film_scale_shift = nn.Linear(width, 2 * width)
            self.film_write = nn.Sequential(nn.Linear(2 * width, width // 4), nn.GELU(), nn.Linear(width // 4, 1))
        sublayers = self.SUBLAYERS if film_modules else tuple((name for name in self.SUBLAYERS if name != "film"))
        self.mlp = M.Mlp(width, cfg.mlp_ratio)
        self.norms = nn.ModuleDict({name: nn.LayerNorm(width) for name in sublayers})
        self.gates = nn.ParameterDict({name: nn.Parameter(torch.zeros(width)) for name in sublayers})

    def init_new(self):
        if self.plain:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        if hasattr(self, "film_scale_shift"):
            nn.init.zeros_(self.film_scale_shift.weight)
            nn.init.zeros_(self.film_scale_shift.bias)

    def forward_plain(self, x: Float[Tensor, "S D"], context: V4Context, offset: Tensor | None = None):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def forward(self, x: Float[Tensor, "S D"], context: V4Context, offset: Tensor | None = None):
        if self.plain:
            return self.forward_plain(x, context, offset)
        gate, norm, query = (self.gates, self.norms, context.query)
        stage = torch.profiler.record_function
        history, summary = (context.history, context.reference_summary)
        with stage("block/history"):
            x = x + gate["history"] * self.history_attention(
                norm["history"](x),
                history.layout,
                rope=context.rope,
                keys=history.tokens,
                key_rope=history.key_rope,
                key_bias=history.key_bias,
            )
        with stage("block/reference_summary"):
            x = x + gate["reference_summary"] * self.reference_summary_attention(
                norm["reference_summary"](x),
                summary.layout,
                rope=context.rope,
                keys=summary.tokens,
                key_rope=summary.key_rope,
            )
        with stage("block/frame"):
            x = x + gate["frame"] * self.frame_attention(norm["frame"](x), context.frame_segments, rope=context.rope)
        with stage("block/cross_view"):
            x = x + gate["cross_view"] * self.cross_view_attention(
                norm["cross_view"](x), context.cross_view_segments, rope=context.rope
            )
        with stage("block/reference_detail"):
            strength = None if context.id_strength is None else context.id_strength[self.index]
            read, evidence = self.reference_detail_attention(
                norm["reference_detail"](x),
                context.reference_detail,
                query,
                offset=offset,
                return_evidence=True,
                id_strength=strength,
            )
        x = x + gate["reference_detail"] * read
        if self.use_film:
            gamma, beta = self.film_scale_shift(read).chunk(2, -1)
            normed = norm["film"](x)
            write = torch.sigmoid(self.film_write(torch.cat([normed, read], -1)))
            x = x + gate["film"] * write * (gamma * normed + beta)
        return (x + gate["mlp"] * self.mlp(norm["mlp"](x)), evidence)


@dataclasses.dataclass
class HistoryPool:
    entries: list = dataclasses.field(default_factory=list)


M.TrunkBase.ADDED_OPTION_PREFIXES = tuple(M.TrunkBase.ADDED_OPTION_PREFIXES) + (
    "instance_embedding.",
    "instance_cnn.",
    "trunk.instance_cnn.",
)
if ".reference_detail_attention.offcentre_" not in M.TrunkBase.ADDED_OPTION_PREFIXES:
    M.TrunkBase.ADDED_OPTION_PREFIXES = tuple(M.TrunkBase.ADDED_OPTION_PREFIXES) + (
        ".reference_detail_attention.offcentre_",
    )
NO_CODE_IDS = tuple(range(R.IID_FIRST_OBJECT)) + (R.IID_INVALID,)
DECODE_CELLS = 4


class InstanceEmbedding(nn.Module):
    def __init__(self, size: int, dim: int):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def draw(self, n_samples: int, device, training: bool) -> None:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def codes(self, sample: Int[Tensor, "P"], iid: Int[Tensor, "P"]) -> Float[Tensor, "P D"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def term(self, iid: Shaped[Tensor, "N H W"], sample: Int[Tensor, "N"]) -> Float[Tensor, "N L D"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def spread_codes(n: int, dim: int, seed: int = 0, steps: int = 3000) -> Tensor:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


def mub_codes(dim: int, n: int = 256) -> Tensor | None:
    m = int(round(math.log2(dim))) if dim > 0 else 0
    if 2**m != dim or m % 2 or m < 4 or (n > 4 * dim):
        return None
    h = m // 2
    poly = {2: 7, 3: 11, 4: 19, 5: 37, 6: 67}[h]

    def times_alpha(v: int) -> int:
        v <<= 1
        return v ^ poly if v >> h & 1 else v

    z = torch.arange(dim)
    x, y = (z >> h, z & (1 << h) - 1)
    ay = torch.tensor([times_alpha(int(v)) for v in y])
    parity = lambda a: torch.tensor([bin(int(v)).count("1") & 1 for v in a])
    f, g = (parity(x & y), parity(x & ay))
    hadamard = (1 - 2 * parity((z[:, None] & z[None, :]).flatten()).view(dim, dim)).double() / math.sqrt(dim)
    bases = [
        torch.eye(dim, dtype=torch.float64),
        hadamard,
        (1 - 2 * f).double()[:, None] * hadamard,
        (1 - 2 * g).double()[:, None] * hadamard,
    ]
    vectors = torch.cat([b.T for b in bases], 0)
    return vectors[:n].float()


class InstanceCNN(nn.Module):
    def __init__(
        self,
        code_dim: int,
        dim: int,
        width: int = 32,
        n_classes: int = 5,
        score: float = 0.0,
        depth: int = 0,
        heads: int = 0,
        features: bool = False,
        decode_cls: float = 0.0,
        decode_aff: float = 0.0,
        decode_dim: int = 16,
        decode_patches: int = 4096,
    ):
        super().__init__()
        self.code_dim, self.n_classes = (int(code_dim), int(n_classes))
        book = mub_codes(self.code_dim)
        self.register_buffer("book", book if book is not None else spread_codes(256, self.code_dim))
        self.register_buffer("id_to_class", M.class_of_id(n_classes), persistent=False)
        no_code = torch.zeros(256, dtype=torch.bool)
        no_code[list(NO_CODE_IDS)] = True
        self.register_buffer("no_code", no_code, persistent=False)
        w = int(width)
        c_in = self.code_dim + self.n_classes
        self.net = nn.Sequential(
            nn.Conv2d(c_in, w, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(4 * w, 8 * w, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.out = nn.Conv2d(8 * w, dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.match, self.strength = (None, None)
        if score > 0:
            self.match = nn.Conv2d(8 * w, self.code_dim, 1)
            nn.init.zeros_(self.match.weight)
            nn.init.zeros_(self.match.bias)
            strength = torch.cat(
                [torch.zeros(1), torch.logspace(math.log10(0.5), math.log10(float(score)), max(int(heads) - 1, 1))]
            )[: int(heads)]
            self.strength = nn.Parameter(strength.repeat(int(depth), 1))
        self.codes = None
        self.feat_norm = nn.LayerNorm(8 * w) if features else None
        cells = DECODE_CELLS * DECODE_CELLS
        self.decode_cls_weight, self.decode_aff_weight = (float(decode_cls), float(decode_aff))
        self.decode_cls = nn.Linear(8 * w, cells * self.n_classes) if decode_cls > 0 else None
        self.decode_aff = nn.Linear(8 * w, cells * int(decode_dim)) if decode_aff > 0 else None
        self.aff_scale = nn.Parameter(torch.tensor(5.0)) if decode_aff > 0 else None
        self.aff_bias = nn.Parameter(torch.tensor(0.0)) if decode_aff > 0 else None
        self.decode_dim, self.decode_patches = (int(decode_dim), int(decode_patches))
        self.aux = {}

    def draw(self, n_samples: int, device, training: bool, present: Bool[Tensor, "B 256"] | None = None) -> None:
        self.aux = {}
        book = self.book.to(device)
        C = self.code_dim
        objects = (
            present.to(device) if present is not None else torch.zeros(n_samples, 256, dtype=torch.bool, device=device)
        ) & ~self.no_code.to(device)[None]
        if training:
            q, r = torch.linalg.qr(torch.randn(n_samples, C, C, device=device))
            q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]
            key = torch.rand(n_samples, 256, device=device) - 2.0 * objects
        else:
            q = torch.eye(C, device=device).expand(n_samples, -1, -1)
            key = torch.arange(256, device=device, dtype=torch.float32)[None] - 1000.0 * objects
        order = torch.argsort(key, dim=1)
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            turned = book.float() @ q.float()
        codes = torch.empty(n_samples, 256, C, device=device, dtype=torch.float32)
        codes.scatter_(1, order[:, :, None].expand(-1, -1, C), turned[:, :256])
        self.codes = codes * (~self.no_code.to(device))[None, :, None]

    def code_map(self, iid: Shaped[Tensor, "N H W"], sample: Int[Tensor, "N"]) -> Float[Tensor, "N C H W"]:
        ids = iid.long()
        codes = self.codes[sample.long()]
        n, h, w = ids.shape
        per_pixel = torch.gather(codes, 1, ids.view(n, -1, 1).expand(-1, -1, self.code_dim))
        classes = F.one_hot(self.id_to_class.to(ids.device)[ids], self.n_classes).to(per_pixel.dtype)
        return torch.cat([per_pixel.view(n, h, w, -1), classes], -1).permute(0, 3, 1, 2)

    def term(self, iid: Shaped[Tensor, "N H W"], sample: Int[Tensor, "N"]) -> Float[Tensor, "N L D"]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def encode(self, iid: Shaped[Tensor, "N H W"], sample: Int[Tensor, "N"], extras: bool = False) -> tuple:
        x = self.code_map(iid, sample).to(self.out.weight.dtype)
        features = self.net(x)
        term = self.out(features).flatten(2).transpose(1, 2)
        if self.training and torch.is_grad_enabled() and (self.decode_cls is not None or self.decode_aff is not None):
            self.add_decode_losses(features, iid)
        inst = None
        if extras and self.feat_norm is not None:
            inst = self.feat_norm(features.flatten(2).transpose(1, 2))
        ids = None
        if self.match is not None:
            mean_code = F.avg_pool2d(x[:, : self.code_dim].float(), PATCH)
            known = F.avg_pool2d((iid != R.IID_INVALID).float()[:, None], PATCH)
            ids = (mean_code + known * self.match(features).float()).flatten(2).transpose(1, 2)
        return (term, ids, inst) if extras else (term, ids)

    def add_decode_losses(self, features: Tensor, iid: Tensor):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class DirectDPTDecoder(M.DPTDecoder):
    def __init__(self, cfg: M.ModelConfig):
        super().__init__(cfg)
        first = self.source_skip[0]
        self.source_skip[0] = nn.Conv2d(first.in_channels + 1, first.out_channels, 3, padding=1)
        self.keep_condition, self.last_condition = (False, {})

    def forward(self, trunk_features, group, extra_skip=None):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class PixelFlowHead(nn.Module):
    def __init__(self, token_dim: int, widths: tuple = (32, 64, 128, 192, 256), time_width: int = 128):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def forward(self, x_t, t, x_bar, tokens) -> Tensor:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class Trunk(M.TrunkBase):
    BLOCK = V4Block

    def __init__(self, cfg: M.ModelConfig | None = None, trunk_cfg: TrunkConfig | None = None):
        trunk_cfg = trunk_cfg or TrunkConfig()
        cfg = cfg or M.ModelConfig()
        if trunk_cfg.backbone_train not in ("full", "lora", "last"):
            raise ValueError(f"trunk_cfg.backbone_train: full, lora or last, not {trunk_cfg.backbone_train!r}")
        cfg = dataclasses.replace(
            cfg,
            same_view_fusion=False,
            position_embedding=None,
            view_embedding=0,
            view_embedding_refs=False,
            memory_pool=1,
            rope_rescale=1.0,
            ref_layers=0,
            match_labels=0,
            backbone_lora=cfg.backbone_lora if trunk_cfg.backbone_train == "lora" else 0,
        )
        super().__init__(cfg)
        self.trunk_cfg = trunk_cfg
        self.blocks = nn.ModuleList((self.BLOCK(cfg, trunk_cfg) for _ in range(cfg.depth)))
        for index, block in enumerate(self.blocks):
            block.index = index
        if trunk_cfg.offset_network_range > 0 and trunk_cfg.ray_evidence != "spectrum":
            raise ValueError("trunk_cfg.offset_network_range needs trunk_cfg.ray_evidence = spectrum")
        self.offset_networks = nn.ModuleList(
            (
                OffsetNetwork(
                    cfg.dim, cfg.heads, trunk_cfg.ray_scales * trunk_cfg.ray_directions, trunk_cfg.offset_network_range
                )
                for _ in range(cfg.depth - 1 if trunk_cfg.offset_network_range > 0 else 0)
            )
        )
        self.summarizer = JointSummarizer(cfg, trunk_cfg)
        self.pixel_injection = nn.Linear(3 * PATCH * PATCH, cfg.dim) if trunk_cfg.pixel_injection else None
        self.history_time = nn.Linear(16, cfg.dim)
        if trunk_cfg.output == "direct":
            self.decoder = DirectDPTDecoder(cfg)
        else:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        self.set_backbone_training()
        self.init_trunk_weights()
        self.output_refiner = None
        if trunk_cfg.flow_head and trunk_cfg.output != "direct":
            raise ValueError("trunk_cfg.flow_head needs trunk_cfg.output = direct")
        self.flow_head = PixelFlowHead(cfg.dim) if trunk_cfg.flow_head else None
        if trunk_cfg.instance_cnn and trunk_cfg.instance_codes:
            raise ValueError("trunk_cfg.instance_cnn replaces trunk_cfg.instance_codes: set instance_codes 0")
        self.instance_embedding = (
            InstanceEmbedding(trunk_cfg.instance_codes, cfg.dim) if trunk_cfg.instance_codes else None
        )
        if trunk_cfg.instance_score and (not trunk_cfg.instance_cnn):
            raise ValueError(
                "trunk_cfg.instance_score needs trunk_cfg.instance_cnn (the id features come from the instance CNN)"
            )
        if (
            trunk_cfg.ray_ignore_gate_cnn
            or trunk_cfg.instance_skip_gate
            or trunk_cfg.instance_decode_cls
            or trunk_cfg.instance_decode_aff
        ) and (not trunk_cfg.instance_cnn):
            raise ValueError(
                "trunk_cfg.ray_ignore_gate_cnn / instance_skip_gate / instance_decode_* need trunk_cfg.instance_cnn"
            )
        if trunk_cfg.instance_skip_gate and (not trunk_cfg.instance_score):
            raise ValueError(
                "trunk_cfg.instance_skip_gate acts on the instance score: it needs trunk_cfg.instance_score"
            )
        self.instance_cnn = (
            InstanceCNN(
                trunk_cfg.instance_cnn,
                cfg.dim,
                trunk_cfg.instance_cnn_width,
                n_classes=trunk_cfg.instance_cnn_classes,
                score=trunk_cfg.instance_score,
                depth=cfg.depth,
                heads=cfg.heads,
                features=trunk_cfg.ray_ignore_gate_cnn or trunk_cfg.instance_skip_gate,
                decode_cls=trunk_cfg.instance_decode_cls,
                decode_aff=trunk_cfg.instance_decode_aff,
                decode_dim=trunk_cfg.instance_decode_dim,
                decode_patches=trunk_cfg.instance_decode_patches,
            )
            if trunk_cfg.instance_cnn
            else None
        )

    def set_backbone_training(self):
        vit, trunk_cfg = (self.backbone.vit, self.trunk_cfg)
        if vit is None or trunk_cfg.backbone_train == "lora":
            return
        vit.requires_grad_(trunk_cfg.backbone_train == "full")
        vit.embeddings.mask_token.requires_grad_(False)
        if trunk_cfg.backbone_train == "last":
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        self.backbone.needs_grad = True

    def init_trunk_weights(self):
        new_parts = [self.blocks, self.summarizer, self.history_time] + (
            [self.pixel_injection] if self.pixel_injection else []
        )
        for part in new_parts:
            for module in part.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, (RayReadAttention, V4Block)):
                module.init_new()
        if self.pixel_injection is not None:
            nn.init.zeros_(self.pixel_injection.weight)
            nn.init.zeros_(self.pixel_injection.bias)
        nn.init.zeros_(self.decoder.output[-1].weight)
        nn.init.zeros_(self.decoder.output[-1].bias)

    def view_positions(self, n: int, t: int, grid_height: int, grid_width: int, device) -> Float[Tensor, "N T L 2"]:
        return picture_positions(grid_height, grid_width, device)[None, None].expand(n, t, -1, -1)

    def present_ids(self, batch: R.Batch, device) -> Bool[Tensor, "B 256"]:
        n = len(batch["meta"])
        count = torch.zeros(n, 256, device=device)
        for group in batch["views"].values():
            ids = group["src_iid"].to(device).long().flatten(1)
            hit = torch.zeros(len(ids), 256, device=device).scatter_(1, ids, 1.0)
            count.index_add_(0, group["sample"].to(device).long(), hit)
        if batch.get("refs"):
            ref_layout = R.ViewLayout.of(batch, "refs")
            for key, group in batch["refs"].items():
                ids = group["iid_map"].to(device).long().flatten(1)
                hit = torch.zeros(len(ids), 256, device=device).scatter_(1, ids, 1.0)
                sample = ref_layout.sample.to(device)[ref_layout.view_ids[key].to(device)].long()
                count.index_add_(0, sample, hit)
        return count > 0

    def draw_sample_drop(self, n_samples: int, device):
        self._sample_drop = (
            torch.rand(n_samples, device=device) < self.trunk_cfg.camera_dropout_sample
            if self.training
            else torch.zeros(n_samples, dtype=torch.bool, device=device)
        )

    def camera_drop(self, sample: Int[Tensor, "n"]) -> Bool[Tensor, "n"]:
        if not self.training:
            return torch.zeros(len(sample), dtype=torch.bool, device=sample.device)
        return (torch.rand(len(sample), device=sample.device) < self.trunk_cfg.camera_dropout) | self._sample_drop[
            sample
        ]

    def camera_jitter(
        self, intrinsics: Float[Tensor, "n 3 3"], pose: Float[Tensor, "n 4 4"], valid: Bool[Tensor, "n"]
    ) -> tuple[Tensor, Tensor]:
        trunk_cfg = self.trunk_cfg
        forced = getattr(self, "forced_camera_shift", None)
        if len(pose) == 0 or (forced is None and (not self.training or trunk_cfg.camera_jitter <= 0)):
            return (intrinsics, pose)
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def view_cameras(self, batch: R.Batch, view_layout: R.ViewLayout, device) -> dict:
        views = batch["views"]
        first = next(iter(views.values()))
        sample = view_layout.sample.to(device)
        valid = view_layout.gather(views, "camera_valid").to(device).bool()
        group = (
            view_layout.gather(views, "camera_group").to(device).long()
            if "camera_group" in first
            else torch.zeros_like(valid, dtype=torch.long)
        )
        pseudo = (
            view_layout.gather(views, "camera_pseudo").to(device).bool()
            if "camera_pseudo" in first
            else torch.zeros_like(valid)
        )
        longest = torch.zeros(view_layout.n_ids, device=device)
        for key, g in views.items():
            longest[view_layout.view_ids[key].to(device)] = max(g["src_rgb"].shape[-2:]) / PATCH
        out = dict(
            intrinsics=view_layout.gather(views, "cam_K").to(device).float(),
            pose=view_layout.gather(views, "cam_c2w").to(device).float(),
            valid=valid & ~self.camera_drop(sample),
            group=group,
            pseudo=pseudo,
            sample=sample,
            longest=longest,
        )
        if self.trunk_cfg.ray_offcentre:
            out["offcentre_depth"] = self.view_depth_tables(views, view_layout, device)
        return out

    @torch.no_grad()
    def view_depth_tables(self, views: dict, view_layout: R.ViewLayout, device) -> dict:
        first = next(iter(views.values()))
        T = first["src_rgb"].shape[1]
        n = view_layout.n_ids
        L = max((g["src_rgb"].shape[-2] // PATCH * (g["src_rgb"].shape[-1] // PATCH) for g in views.values()))
        patch = torch.zeros(n, T, L, device=device)
        lo, hi = (float(x) for x in self.trunk_cfg.ray_offcentre_range)
        span = torch.tensor([lo, hi], device=device).repeat(n, T, 1)
        grid = torch.ones(n, 2, dtype=torch.long, device=device)
        for key, g in views.items():
            ids = view_layout.view_ids[key].to(device)
            depth = g["src_depth"][:, :, 0].to(device).float()
            ok = g["src_depth_valid"][:, :, 0].to(device).bool() & (depth > 0)
            N, Tg, H, W = depth.shape
            h, w = (H // PATCH, W // PATCH)
            filled = torch.where(ok, depth, torch.zeros_like(depth))[:, :, : h * PATCH, : w * PATCH]
            pooled = F.max_pool2d(filled.flatten(0, 1)[:, None], PATCH).view(N, Tg, h * w)
            patch[ids, :Tg, : h * w] = pooled
            sub = torch.where(ok, depth, torch.full_like(depth, float("nan")))[:, :, ::4, ::4].flatten(2)
            q = torch.nanquantile(sub.flatten(0, 1), torch.tensor([0.02, 0.98], device=device), dim=-1).T.view(N, Tg, 2)
            known = torch.isfinite(q).all(-1) & (q[..., 1] > q[..., 0])
            span[ids, :Tg] = torch.where(known[..., None], q, span[ids, :Tg])
            grid[ids] = torch.tensor([h, w], device=device)
        return dict(patch=patch, range=span, grid=grid)

    @staticmethod
    def with_plucker_flags(group: dict, keep: Bool[Tensor, "N"]) -> dict:
        has = group["src_has"].clone()
        has[:, R.CH["plucker"]] &= keep.to(has.device)
        return {**group, "src_has": has}

    @float32_geometry
    def plucker_maps(
        self, intrinsics: Float[Tensor, "N 3 3"], pose: Float[Tensor, "N 4 4"], height: int, width: int
    ) -> Float[Tensor, "N 6 H W"]:
        v, u = torch.meshgrid(
            torch.arange(height, device=pose.device).float(),
            torch.arange(width, device=pose.device).float(),
            indexing="ij",
        )
        pixel = torch.stack([u, v], -1).reshape(1, -1, 2)
        direction = rays_in_camera(pixel, intrinsics[:, None])
        direction = direction / direction.norm(dim=-1, keepdim=True)
        direction = (pose[:, None, :3, :3] @ direction[..., None])[..., 0]
        moment = torch.cross(pose[:, None, :3, 3].expand_as(direction), direction, dim=-1)
        return torch.cat([direction, moment], -1).transpose(1, 2).reshape(len(pose), 6, height, width)

    def query_rays(
        self, batch: R.Batch, view_layout: R.ViewLayout, trunk: M.TrunkSequence, cameras: dict, device
    ) -> QueryRays:
        pixels = {}
        for key, group in batch["views"].items():
            n, t, _, height, width = group["src_rgb"].shape
            pixels[key] = patch_pixel_centres(height // PATCH, width // PATCH, device)[None, None].expand(n, t, -1, -1)
        full_pixel = view_layout.to_sequence(pixels)[0]
        kept = full_pixel[trunk.kept_rows]
        if trunk.patch_rows is None:
            pixel, is_patch = (kept, torch.ones(len(kept), dtype=torch.bool, device=device))
        else:
            pixel = torch.zeros(len(trunk.tokens), 2, device=device).index_copy(0, trunk.patch_rows, kept)
            is_patch = ~trunk.token_is_register
        return QueryRays(
            pixel / PATCH,
            trunk.positions.float(),
            is_patch & cameras["valid"][trunk.token_view],
            half_longest=cameras["longest"][trunk.token_view].float() / 2,
        )

    def reference_groups(self, batch: R.Batch, device) -> list[PictureGroup]:
        refs = batch["refs"]
        if not refs:
            return []
        ref_layout = R.ViewLayout.of(batch, "refs")
        groups = []
        for key, group in refs.items():
            ids = ref_layout.view_ids[key].to(device)
            n, _, height, width = group["rgb"].shape
            sample = ref_layout.sample.to(device)[ids]
            if "cam_K" in group:
                intrinsics, pose = (group["cam_K"].to(device).float(), group["cam_c2w"].to(device).float())
                valid = group["camera_valid"].to(device).bool() & ~self.camera_drop(sample)
                camera_group = group["camera_group"].to(device).long()
                intrinsics, pose = self.camera_jitter(intrinsics, pose, valid)
            else:
                raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
            pseudo = camera_group >= 1
            encoded = self.rgb_encoder(group["rgb"], self.backbone)
            if self.class_embedding is not None:
                encoded = encoded + self.class_term(group["iid_map"]).to(encoded.dtype)
            if self.instance_embedding is not None and self.instance_embedding.order is not None:
                encoded = encoded + self.instance_embedding.term(group["iid_map"].to(device), sample).to(encoded.dtype)
            ref_ids = ref_inst = None
            if self.instance_cnn is not None and self.instance_cnn.codes is not None:
                term, ref_ids, ref_inst = self.instance_cnn.encode(group["iid_map"].to(device), sample, extras=True)
                encoded = encoded + term.to(encoded.dtype)
            ref_dom = ref_dom_share = None
            if self.trunk_cfg.keep_gate_loss > 0:
                ref_dom, ref_dom_share = patch_dominant(group["iid_map"].to(device))
            ref_ignore = None
            if self.trunk_cfg.ray_ignore_gate or self.trunk_cfg.ray_ignore_gate_cnn:
                ref_ignore = F.avg_pool2d(
                    (group["iid_map"].to(device) == R.IID_IGNORE).float()[:, None], PATCH
                ).flatten(1)
            encoded = self.reference_encoder(encoded, group["kind"], None)
            rays = self.gbuffer_encoder.encoders["plucker"](self.plucker_maps(intrinsics, pose, height, width))
            missing = self.gbuffer_encoder.missing["plucker"].to(encoded.dtype)
            encoded = encoded + torch.where((valid & ~pseudo)[:, None, None], rays.to(encoded.dtype), missing)
            ref_depth = None
            if self.trunk_cfg.ray_offcentre:
                ref_depth = (
                    group["depth_patch"].to(device).float().flatten(1)
                    if "depth_patch" in group
                    else torch.zeros(n, height // PATCH * (width // PATCH), device=device)
                )
            groups.append(
                PictureGroup(
                    encoded,
                    (height // PATCH, width // PATCH),
                    sample,
                    torch.zeros(n, dtype=torch.long, device=device),
                    False,
                    PictureCameras(intrinsics, pose, valid, camera_group),
                    rgb=group["rgb"],
                    ids=ref_ids,
                    ignore=ref_ignore,
                    inst=ref_inst,
                    dom=ref_dom,
                    dom_share=ref_dom_share,
                    depth=ref_depth,
                )
            )
        return groups

    def history_groups(
        self,
        batch: R.Batch,
        view_layout: R.ViewLayout,
        view_frame_valid: Bool[Tensor, "Vb T"],
        cameras: dict,
        pool: HistoryPool | None,
        memory_time_offset,
        memory_images: dict | None,
        memory_keep: Bool[Tensor, "Vb"] | None,
        device,
    ) -> tuple[list[PictureGroup], list]:
        if pool is not None:
            offset = (
                memory_time_offset if memory_time_offset is not None else torch.zeros(view_layout.n_ids, device=device)
            )
            entries = [dataclasses.replace(e, seconds=e.seconds + float(offset[e.view])) for e in pool.entries]
            return (self.groups_of_entries(entries, device), entries)
        if view_frame_valid.shape[1] != 2:
            return ([], [])
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    @staticmethod
    def groups_of_entries(entries: list, device) -> list[PictureGroup]:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def trunk_context(
        self,
        trunk: M.TrunkSequence,
        view_layout: R.ViewLayout,
        cameras: dict,
        query: QueryRays,
        reference_groups: list,
        history_groups: list,
        summaries: list,
        streaming: bool,
        device,
    ) -> V4Context:
        width = trunk.tokens.shape[1]
        dtype = trunk.tokens.dtype
        segment_view = trunk.segment_view.to(device).long()
        segment_frame = trunk.segment_frame.to(device).long()
        segment_cameras = PictureCameras(
            cameras["intrinsics"][segment_view, segment_frame],
            cameras["pose"][segment_view, segment_frame],
            cameras["valid"][segment_view],
            cameras["group"][segment_view],
        )
        segment_sample = cameras["sample"][segment_view]
        segment_longest = cameras["longest"][segment_view]
        segment_of_layout = torch.nonzero(trunk.view_frame_offsets.to(device).diff() > 0).flatten()

        def ray_keys(parts: list, key_cameras: PictureCameras, reads: Tensor) -> RayKeys:
            id_dim = (
                self.instance_cnn.code_dim
                if self.instance_cnn is not None and self.instance_cnn.match is not None
                else None
            )
            key_ids = None
            gate_on = bool(self.trunk_cfg.ray_ignore_gate or self.trunk_cfg.ray_ignore_gate_cnn)
            key_ignore = torch.zeros(0, device=device) if gate_on else None
            inst_dim = (
                None
                if self.instance_cnn is None or self.instance_cnn.feat_norm is None
                else self.instance_cnn.feat_norm.normalized_shape[0]
            )
            key_inst = torch.zeros(0, inst_dim, device=device) if inst_dim else None
            dom_on = self.trunk_cfg.keep_gate_loss > 0
            key_dom = torch.zeros(0, dtype=torch.long, device=device) if dom_on else None
            key_dom_share = torch.zeros(0, device=device) if dom_on else None
            if parts:
                tokens = torch.cat([p[0].to(dtype) for p in parts])
                sample, picture, pixel = (torch.cat([p[i] for p in parts]) for i in (1, 2, 3))
                bias = torch.cat([p[4].to(dtype) for p in parts]) if parts[0][4] is not None else None
                if id_dim is not None:
                    key_ids = torch.cat(
                        [
                            p[5].float()
                            if len(p) > 5 and p[5] is not None
                            else torch.zeros(len(p[0]), id_dim, device=device)
                            for p in parts
                        ]
                    )
                if gate_on:
                    key_ignore = torch.cat(
                        [
                            p[6].float() if len(p) > 6 and p[6] is not None else torch.zeros(len(p[0]), device=device)
                            for p in parts
                        ]
                    )
                if inst_dim:
                    key_inst = torch.cat(
                        [
                            p[7].float()
                            if len(p) > 7 and p[7] is not None
                            else torch.zeros(len(p[0]), inst_dim, device=device)
                            for p in parts
                        ]
                    )
                if dom_on:
                    key_dom = torch.cat(
                        [
                            p[8].long()
                            if len(p) > 8 and p[8] is not None
                            else torch.full((len(p[0]),), -1, dtype=torch.long, device=device)
                            for p in parts
                        ]
                    )
                    key_dom_share = torch.cat(
                        [
                            p[9].float() if len(p) > 9 and p[9] is not None else torch.zeros(len(p[0]), device=device)
                            for p in parts
                        ]
                    )
            else:
                raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
            order = torch.argsort(sample, stable=True)
            tokens, sample, picture, pixel = (tokens[order], sample[order], picture[order], pixel[order])
            bias = bias[order] if bias is not None else None
            key_ids = key_ids[order] if key_ids is not None else None
            key_ignore = key_ignore[order] if key_ignore is not None else None
            key_inst = key_inst[order] if key_inst is not None else None
            key_dom = key_dom[order] if key_dom is not None else None
            key_dom_share = key_dom_share[order] if key_dom_share is not None else None
            n_samples = int(cameras["sample"].max()) + 1
            offsets = F.pad(torch.bincount(sample, minlength=n_samples).cumsum(0), (1, 0)).tolist()
            ranges = [
                [(offsets[b], offsets[b + 1])] if ok and offsets[b + 1] > offsets[b] else []
                for b, ok in zip(segment_sample.tolist(), reads.tolist())
            ]
            layout = M.KeySegments.of(trunk.view_frame_offsets.to(device), ranges)
            coord, position, valid = map_keys_into_views(
                layout, segment_cameras, segment_longest, picture, pixel, key_cameras, segment_of_layout
            )
            epi = {}
            if self.trunk_cfg.ray_offcentre and "offcentre_depth" in cameras:
                key_depth = None
                if parts and any((len(p) > 10 and p[10] is not None for p in parts)):
                    key_depth = torch.cat(
                        [
                            p[10].float()
                            if len(p) > 10 and p[10] is not None
                            else torch.zeros(len(p[0]), device=device)
                            for p in parts
                        ]
                    )[order]
                tables = cameras["offcentre_depth"]
                seg_depth = dict(
                    patch=tables["patch"][segment_view, segment_frame],
                    range=tables["range"][segment_view, segment_frame],
                    grid=tables["grid"][segment_view],
                )
                kernel = next(
                    (torch.get_autocast_dtype(d) for d in ("cuda", "cpu") if torch.is_autocast_enabled(d)), dtype
                )
                waves, logit, anyc = offcentre_candidates(
                    layout,
                    segment_cameras,
                    picture,
                    pixel,
                    key_cameras,
                    segment_of_layout,
                    valid,
                    key_depth,
                    seg_depth,
                    self.blocks[0].reference_detail_attention.frequencies,
                    self.trunk_cfg,
                    kernel,
                )
                epi = dict(row_epi_waves=waves, row_epi_logit=logit, row_epi_any=anyc)
            return RayKeys(
                tokens,
                layout,
                coord,
                position,
                valid,
                bias,
                key_ids=key_ids,
                key_ignore=key_ignore,
                key_inst=key_inst,
                key_dom=key_dom,
                key_dom_share=key_dom_share,
                **epi,
            )

        detail, reference_registers, history_registers, history_bias, reference_cameras = ([], [], [], [], [])
        n_reference = 0
        for group, summary in zip(reference_groups + history_groups, summaries):
            n, length = (len(group.sample), group.grid[0] * group.grid[1])
            n_registers = summary.registers.shape[1]
            registers = (summary.registers.flatten(0, 1), group.sample.repeat_interleave(n_registers))
            if group.is_history:
                history_registers.append(registers)
                history_bias.append(
                    self.history_time(self.time_features(group.seconds.float())).repeat_interleave(n_registers, 0)
                )
                continue
            reference_registers.append(registers)
            patches = summary.patches
            if self.pixel_injection is not None and group.rgb is not None:
                raw = F.unfold(group.rgb.float() * 2 - 1, PATCH, stride=PATCH).transpose(1, 2)
                patches = patches + self.pixel_injection(raw.to(patches.dtype))
            picture = n_reference + torch.arange(n, device=device)
            detail.append(
                (
                    patches.flatten(0, 1),
                    group.sample.repeat_interleave(length),
                    picture.repeat_interleave(length),
                    patch_pixel_centres(*group.grid, device).repeat(n, 1),
                    None,
                    None if group.ids is None else group.ids.flatten(0, 1),
                    None if group.ignore is None else group.ignore.flatten(0, 1),
                    None if group.inst is None else group.inst.flatten(0, 1),
                    None if group.dom is None else group.dom.flatten(0, 1),
                    None if group.dom_share is None else group.dom_share.flatten(0, 1),
                    None if group.depth is None else group.depth.flatten(0, 1),
                )
            )
            reference_cameras.append(group.cameras)
            n_reference += n
        reference_cameras = PictureCameras.cat(reference_cameras) if reference_cameras else PictureCameras.empty(device)
        n_samples = int(cameras["sample"].max()) + 1
        n_frames = trunk.n_frames

        def register_keys(
            parts: list, query_offsets: Tensor, segment_sample: list, segment_reads: list, bias: list | None = None
        ) -> SummaryKeys:
            tokens = torch.cat([p[0].to(dtype) for p in parts]) if parts else trunk.tokens.new_zeros(0, width)
            sample = torch.cat([p[1] for p in parts]) if parts else torch.zeros(0, dtype=torch.long, device=device)
            order = torch.argsort(sample, stable=True)
            key_bias = torch.cat(bias).to(dtype)[order] if bias else None
            offsets = F.pad(torch.bincount(sample, minlength=n_samples).cumsum(0), (1, 0)).tolist()
            ranges = [
                [(offsets[b], offsets[b + 1])] if ok and offsets[b + 1] > offsets[b] else []
                for b, ok in zip(segment_sample, segment_reads)
            ]
            layout = M.KeySegments.of(query_offsets.to(device), ranges)
            key_rope = M.rope_tables(
                torch.zeros(len(tokens), 2, device=device), width // self.cfg.heads, self.cfg.rope_base
            )
            return SummaryKeys(tokens[order], layout, key_rope, key_bias)

        reference_summary = register_keys(
            reference_registers, trunk.sample_offsets, list(range(n_samples)), [True] * n_samples
        )
        frame_sample = [b for b in range(n_samples) for _ in range(n_frames)]
        frame_reads = [streaming or t >= 1 for _ in range(n_samples) for t in range(n_frames)]
        history = register_keys(history_registers, trunk.sample_frame_offsets, frame_sample, frame_reads, history_bias)
        every = torch.ones_like(segment_frame, dtype=torch.bool)
        frequencies, head_width = (self.blocks[0].reference_detail_attention.frequencies, width // self.cfg.heads)
        kernel_dtype = next(
            (torch.get_autocast_dtype(d) for d in ("cuda", "cpu") if torch.is_autocast_enabled(d)), dtype
        )
        return V4Context(
            rope=M.rope_tables(trunk.positions, head_width, self.cfg.rope_base),
            frame_segments=M.SelfSegments.of(trunk.view_frame_offsets),
            cross_view_segments=M.SelfSegments.of(trunk.sample_frame_offsets),
            query=query.prepare(frequencies, head_width, self.cfg.rope_base, kernel_dtype),
            history=history,
            reference_summary=reference_summary,
            reference_detail=ray_keys(detail, reference_cameras, every).prepare(
                frequencies, head_width, self.cfg.rope_base, kernel_dtype
            ),
            query_segment=torch.repeat_interleave(
                torch.arange(len(trunk.view_frame_offsets) - 1, device=device),
                trunk.view_frame_offsets.to(device).diff().long(),
                output_size=len(trunk.tokens),
            ),
            id_strength=None if self.instance_cnn is None else self.instance_cnn.strength,
        )

    def forward(
        self,
        batch: R.Batch,
        memory: HistoryPool | None = None,
        memory_time_offset: Float[Tensor, "Vb"] | None = None,
        memory_images: dict[str, Float[Tensor, "N 3 H W"]] | None = None,
        return_memory: bool = False,
        memory_keep: Bool[Tensor, "Vb"] | None = None,
    ) -> dict:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def run_trunk(
        self,
        batch: R.Batch,
        memory: HistoryPool | None = None,
        memory_time_offset: Float[Tensor, "Vb"] | None = None,
        memory_images: dict[str, Float[Tensor, "N 3 H W"]] | None = None,
        memory_keep: Bool[Tensor, "Vb"] | None = None,
    ) -> dict:
        cfg = self.cfg
        views = batch["views"]
        device = batch["sample_view_offsets"].device
        self.backbone.checkpoint = cfg.backbone_checkpoint or 0 < cfg.backbone_checkpoint_tokens < M.backbone_tokens(
            batch, with_memory=memory is None
        )
        view_layout = R.ViewLayout.of(batch)
        view_frame_valid = view_layout.gather(views, "frame_valid").to(device)
        self.draw_sample_drop(len(batch["meta"]), device)
        stage = torch.profiler.record_function
        with stage("trunk_cfg/encode_views"):
            cameras = self.view_cameras(batch, view_layout, device)
            with_rays = cameras["valid"] & ~cameras["pseudo"]
            encoded_views = {
                key: self.with_plucker_flags(group, with_rays[view_layout.view_ids[key].to(device)])
                for key, group in views.items()
            }
            view_tokens = self.encode_views(encoded_views, self.match_table(batch, device), view_layout)
            if self.instance_embedding is not None:
                raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
            view_ids = view_inst = view_dom = None
            if self.instance_cnn is not None:
                self.instance_cnn.draw(len(batch["meta"]), device, self.training, self.present_ids(batch, device))
                terms, id_terms, inst_terms, dom_terms = ({}, {}, {}, {})
                for key, group in views.items():
                    n, t = group["src_rgb"].shape[:2]
                    sample = group["sample"].to(device).long().repeat_interleave(t)
                    term, ids, inst = self.instance_cnn.encode(
                        group["src_iid"].flatten(0, 1).to(device), sample, extras=True
                    )
                    terms[key] = term.view(n, t, -1, view_tokens.tokens.shape[-1])
                    if ids is not None:
                        id_terms[key] = ids.view(n, t, -1, ids.shape[-1])
                    if inst is not None:
                        inst_terms[key] = inst.view(n, t, -1, inst.shape[-1])
                    if self.trunk_cfg.keep_gate_loss > 0:
                        dom, dom_share = patch_dominant(group["src_iid"].flatten(0, 1).to(device))
                        dom_terms[key] = torch.stack([dom.float(), dom_share], -1).view(n, t, -1, 2)
                view_tokens = dataclasses.replace(
                    view_tokens,
                    tokens=view_tokens.tokens + view_layout.to_sequence(terms)[0].to(view_tokens.tokens.dtype),
                )
                if id_terms:
                    view_ids = view_layout.to_sequence(id_terms)[0]
                if inst_terms:
                    view_inst = view_layout.to_sequence(inst_terms)[0]
                if dom_terms:
                    view_dom = view_layout.to_sequence(dom_terms)[0]
            trunk = M.drop_unread_frames(view_tokens, view_frame_valid, view_layout)
            if self.register_tokens is not None:
                trunk = M.append_registers(trunk, self.register_tokens)
            query = self.query_rays(batch, view_layout, trunk, cameras, device)
            if view_ids is not None:
                kept = view_ids[trunk.kept_rows.to(device)]
                if trunk.patch_rows is not None:
                    kept = kept.new_zeros(len(trunk.tokens), kept.shape[1]).index_copy(
                        0, trunk.patch_rows.to(device), kept
                    )
                query = dataclasses.replace(query, ids=kept)
            if view_inst is not None:
                kept = view_inst[trunk.kept_rows.to(device)]
                if trunk.patch_rows is not None:
                    kept = kept.new_zeros(len(trunk.tokens), kept.shape[1]).index_copy(
                        0, trunk.patch_rows.to(device), kept
                    )
                query = dataclasses.replace(query, inst=kept)
            if view_dom is not None:
                kept = view_dom[trunk.kept_rows.to(device)]
                if trunk.patch_rows is not None:
                    kept = torch.cat(
                        [
                            torch.full((len(trunk.tokens), 1), -1.0, device=device),
                            torch.zeros(len(trunk.tokens), 1, device=device),
                        ],
                        1,
                    ).index_copy(0, trunk.patch_rows.to(device), kept)
                query = dataclasses.replace(query, dom_id=kept[:, 0].round().long(), dom_share=kept[:, 1])
        with stage("trunk_cfg/encode_pictures"):
            reference_groups = self.reference_groups(batch, device)
            history_groups, history_entries = self.history_groups(
                batch,
                view_layout,
                view_frame_valid,
                cameras,
                memory,
                memory_time_offset,
                memory_images,
                memory_keep,
                device,
            )
        groups = reference_groups + history_groups
        with stage("trunk_cfg/summarizer"):
            summaries = self.summarizer(groups) if groups else []
        with stage("trunk_cfg/context"):
            context = self.trunk_context(
                trunk,
                view_layout,
                cameras,
                query,
                reference_groups,
                history_groups,
                summaries,
                memory is not None,
                device,
            )
            self.last_reference_keys = context.reference_detail
            self.last_reference_query = context.query
        tokens, decoder_inputs = (trunk.tokens, {})
        offset = None
        for index, block in enumerate(self.blocks):
            if cfg.grad_checkpoint and self.training and torch.is_grad_enabled():
                tokens, evidence = torch.utils.checkpoint.checkpoint(
                    block, tokens, context, offset, use_reentrant=False
                )
            else:
                tokens, evidence = block(tokens, context, offset)
            if index < len(self.offset_networks):
                offset = self.offset_networks[index](tokens, evidence, context.query, context.query_segment)
            if index in self.decoder_layers:
                decoder_inputs[index] = trunk.restore(self.out_norm(tokens))
        per_layer = [
            view_layout.from_sequence(decoder_inputs[index], view_tokens.token_layout) for index in self.decoder_layers
        ]
        return dict(
            layout=view_layout,
            frame_valid=view_frame_valid,
            cameras=cameras,
            per_layer=per_layer,
            history_entries=history_entries,
        )
