"""The trunk of a distilled model for ONE camera, one frame at a time, as a host-synchronization-free function of the
frame's GPU tensors.

The trunk (trunk.Trunk.run_trunk) recomputes, every call, things that are constant while one camera streams a clip --
the token layouts, the references' encoding and summaries, the key segments -- and has a few host synchronizations on
the per-frame path (the offset network's segment count, the off-centre candidates' ``nonzero``, a ``nanquantile``).
``StaticTrunk`` splits it:

  reset (once per clip): the instance codes (references + frame 0 ids, fixed for the clip), the references' groups and
      summaries, the sequence / query layout of the view, every constant of the reference keys
  frame (graph-safe): the frame's encoding (DINOv3 + G-buffer + class term), the instance CNN, the registers, the
      per-frame part of the key mapping (the view camera; the off-centre candidates as a dense masked computation),
      the blocks with their offset networks, out_norm -> features (1, L, D)

Every function that does not depend on the frame is called once in ``reset`` (the same code, so the constants are the
same); the per-frame math is the same, minus the synchronizations."""
from __future__ import annotations

import dataclasses
import types

import torch
import torch.nn.functional as F

from .. import batching as R
from .. import layers as M
from .. import trunk as V4

PATCH = V4.PATCH


class NullStats(dict):
    """gate_stats stand-in: the training statistics are not kept (no tensors created outside the graph's pool)."""

    def __setitem__(self, key, value):
        pass

    def get(self, key, default=None):
        return default


def quiet_stats(trunk) -> None:
    for b in trunk.blocks:
        rda = b.reference_detail_attention
        rda.gate_stats = NullStats()
        rda.note_ignore_stats = lambda logit, share: None


def depth_range_q(depth: torch.Tensor, ok: torch.Tensor, qs=(0.02, 0.98)) -> tuple:
    """torch.nanquantile(where(ok, depth, nan)[::4, ::4], qs) (linear interpolation) without a host sync: (N, 2) values
    and (N,) whether the frame had any valid sample.  depth / ok (N, H, W)."""
    sub = depth[:, ::4, ::4].flatten(1).float()
    okf = ok[:, ::4, ::4].flatten(1)
    big = torch.finfo(torch.float32).max
    srt = torch.sort(torch.where(okf, sub, torch.full_like(sub, big)), dim=1).values
    n = okf.sum(1)                                                               # (N,)
    out = []
    for q in qs:
        pos = q * (n - 1).clamp_min(0).float()
        lo = pos.floor().long()
        hi = pos.ceil().long()
        a = srt.gather(1, lo[:, None])[:, 0]
        b = srt.gather(1, hi[:, None])[:, 0]
        out.append(a + (b - a) * (pos - lo.float()))                           # torch.lerp as quantile's "linear"
    return torch.stack(out, -1), n > 0


def view_depth_tables(depth, depth_ok, default: torch.Tensor, grid: torch.Tensor) -> dict:
    """Trunk.view_depth_tables for ONE view-frame (Vb = T = 1), host-sync free: depth / depth_ok (1, 1, 1, H, W);
    ``default`` (1, 1, 2) the configured range (trunk_cfg.ray_offcentre_range), ``grid`` (1, 2) long (rows, cols) -- constants
    made outside the graph (a torch.tensor(list, device=cuda) inside a capture is a host copy)."""
    d = depth[:, :, 0].float()                                                   # (1, 1, H, W)
    ok = depth_ok[:, :, 0].bool() & (d > 0)
    N, Tg, H, W = d.shape
    h, w = H // PATCH, W // PATCH
    filled = torch.where(ok, d, torch.zeros_like(d))[:, :, :h * PATCH, :w * PATCH]
    patch = F.max_pool2d(filled.flatten(0, 1)[:, None], PATCH).view(N, Tg, h * w)
    q, any_ok = depth_range_q(d.flatten(0, 1), ok.flatten(0, 1))
    q = q.view(N, Tg, 2)
    known = any_ok.view(N, Tg) & torch.isfinite(q).all(-1) & (q[..., 1] > q[..., 0])
    span = torch.where(known[..., None], q, default.expand(N, Tg, 2))
    return dict(patch=patch, range=span, grid=grid)


@torch.no_grad()
@V4.float32_geometry
def offcentre_dense(layout, segment_cameras, key_picture, key_pixel, key_cameras, segment_of_layout, same_centre_valid,
                    key_depth, segment_depth, frequencies, tcfg, dtype, row_segment, key_ray=None):
    """trunk.offcentre_candidates computed on EVERY gathered row and masked (no ``nonzero`` / ``any``): the rows
    that are not "on" get exactly the original's empty values (waves 0, logit -inf, any False).  ``key_ray`` (rows, 3):
    rays_in_camera of every row's key (constant per clip; its K^-1 is a host-checked inverse, so made in reset)."""
    rows = layout.key_rows
    J, device = int(tcfg.ray_offcentre_depths), rows.device
    n_freq = len(frequencies)
    key = rows - 1
    has_key = key >= 0
    key = key.clamp_min(0)
    picture = key_picture[key]
    has_geometry = has_key & (picture >= 0)
    picture = picture.clamp_min(0)
    k_intrinsics, k_pose = key_cameras.intrinsics[picture], key_cameras.camera_to_world[picture]
    v_intrinsics, v_pose = segment_cameras.intrinsics[row_segment], segment_cameras.camera_to_world[row_segment]
    other_centre = (k_pose[:, :3, 3] - v_pose[:, :3, 3]).norm(dim=-1) >= 1e-5
    on = (has_geometry & key_cameras.is_valid[picture] & segment_cameras.is_valid[row_segment]
          & (key_cameras.group[picture] == segment_cameras.group[row_segment]) & other_centre & ~same_centre_valid)
    seg = row_segment
    lo_hi = segment_depth["range"][seg].float().clamp_min(1e-2)
    log_lo, log_hi = lo_hi[:, 0].log(), torch.maximum(lo_hi[:, 1], lo_hi[:, 0] * 1.01).log()
    steps = torch.linspace(0, 1, J, device=device)
    log_z = log_lo[:, None] + (log_hi - log_lo)[:, None] * steps[None]
    ray = key_ray if key_ray is not None else V4.rays_in_camera(key_pixel[key], k_intrinsics)
    points = k_pose[:, None, :3, 3] + (k_pose[:, None, :3, :3] @ (ray[:, None, :, None] * log_z.exp()[..., None, None]))[..., 0]
    in_query = (v_pose[:, None, :3, :3].transpose(-1, -2) @ (points - v_pose[:, None, :3, 3])[..., None])[..., 0]
    flipped = torch.stack([in_query[..., 0], -in_query[..., 1], -in_query[..., 2]], -1)
    image = (v_intrinsics[:, None] @ flipped[..., None])[..., 0]
    z_q = image[..., 2]
    pixel = image[..., :2] / z_q.clamp_min(1e-6)[..., None]
    grid = segment_depth["grid"][seg].float()
    H, W = grid[:, 0:1] * PATCH, grid[:, 1:2] * PATCH
    ok = (z_q > 1e-3) & (pixel[..., 0] >= 0) & (pixel[..., 0] < W) & (pixel[..., 1] >= 0) & (pixel[..., 1] < H) \
        & torch.isfinite(pixel).all(-1)
    pixel = torch.where(torch.isfinite(pixel), pixel, torch.zeros_like(pixel))          # (rows never used: no inf -> long)
    patch_row = (pixel[..., 1] / PATCH).floor().clamp(0, 1e6).long()
    patch_col = (pixel[..., 0] / PATCH).floor().clamp(0, 1e6).long()
    flat = (patch_row.clamp(max=grid[:, 0:1].long() - 1) * grid[:, 1:2].long()
            + patch_col.clamp(max=grid[:, 1:2].long() - 1)).clamp_min(0)
    table = segment_depth["patch"]
    surface = table[seg[:, None].expand_as(flat), flat.clamp(max=table.shape[1] - 1)]
    ok &= ~((surface > 0) & (surface < z_q * (1 - float(tcfg.ray_offcentre_occlusion)) - 0.03))
    logit = torch.zeros_like(log_z)
    if key_depth is not None:
        d_k = key_depth[key].float()
        bin_width = ((log_hi - log_lo) / max(J - 1, 1)).clamp_min(1e-3)
        prior = -0.5 * ((log_z - d_k.clamp_min(1e-3).log()[:, None]) / (float(tcfg.ray_offcentre_prior_sigma)
                                                                          * bin_width[:, None])) ** 2
        logit = torch.where((d_k > 0)[:, None], prior, logit)
    ok = ok & on[:, None]
    logit = torch.where(ok, logit, torch.full_like(logit, float("-inf")))
    waves = V4.fourier_features(torch.where(ok[..., None], pixel / PATCH, 0.0).reshape(-1, 2), frequencies).view(
        len(rows), J, -1) * ok[..., None]
    return waves.to(dtype), logit, ok.any(-1)


def offset_forward(net, x, spectrum, query, query_segment, n_segments: int):
    """OffsetNetwork.forward with the segment count given (no int(query_segment.max()))."""
    has_camera = query.is_valid[:, None].float()
    own = spectrum.flatten(1).float()
    total = own.new_zeros(n_segments, own.shape[1]).index_add_(0, query_segment, own * has_camera)
    count = own.new_zeros(n_segments, 1).index_add_(0, query_segment, has_camera)
    view_mean = (total / count.clamp_min(1))[query_segment]
    inputs = torch.cat([net.norm(x).float(), own, view_mean], -1)
    return net.max_offset * torch.tanh(net.mlp(inputs)).view(len(x), net.heads, 2)


class StaticTrunk:
    """One view group with ONE view row and T = 1 (one streaming camera).  ``reset(batch, present)`` with the clip's
    one-frame batch at the internal size (float pictures, on the device) and the clip's present ids (1, 256);
    then ``frame(g)`` with a view group dict of that bucket (gpu_inputs.FramePrep's output) -> features (1, L, D)."""

    def __init__(self, model):
        self.model = model
        self.tr = model.trunk
        quiet_stats(self.tr)

    # ------------------------------------------------------------------------------------------------ reset
    @torch.no_grad()
    def reset(self, batch: dict, present: torch.Tensor) -> None:
        tr = self.tr
        views = batch["views"]
        if len(views) != 1:
            raise ValueError("StaticTrunk: one view group")
        key, g = next(iter(views.items()))
        n, t = g["src_rgb"].shape[:2]
        if n != 1 or t != 1:
            raise ValueError(f"StaticTrunk: one view row, one frame (got {n} x {t})")
        dev = g["src_rgb"].device
        self.key, self.device = key, dev
        self.hw = tuple(g["src_rgb"].shape[-2:])
        self.grid = (self.hw[0] // PATCH, self.hw[1] // PATCH)
        self.L = self.grid[0] * self.grid[1]
        # 1. the clip's instance codes (eval: present ids in id order first), fixed for the clip
        tr.draw_sample_drop(len(batch["meta"]), dev)
        cnn = tr.instance_cnn
        if cnn is not None:
            cnn.draw(len(batch["meta"]), dev, False, present.to(dev))
        if tr.instance_embedding is not None:
            raise NotImplementedError("StaticTrunk: the instance embedding (this trunk uses the instance CNN)")
        self.sample = g["sample"].to(dev).long()
        # 2. the references (encoded once, with these codes) and the view layout's constants
        view_layout = R.ViewLayout.of(batch)
        frame_valid = view_layout.gather(views, "frame_valid").to(dev)
        cameras = tr.view_cameras(batch, view_layout, dev)
        with_rays = cameras["valid"] & ~cameras["pseudo"]
        enc_group = tr.with_plucker_flags(g, with_rays[view_layout.view_ids[key].to(dev)])
        self.src_has = enc_group["src_has"].clone()
        self.cam_const = {k: v for k, v in cameras.items() if k not in ("intrinsics", "pose", "offcentre_depth")}
        self.longest = cameras["longest"]
        view_tokens = tr.encode_views({key: enc_group}, tr.match_table(batch, dev), view_layout)
        if view_tokens.match_shares is not None:
            raise NotImplementedError("StaticTrunk: match labels (cfg.match_labels > 0)")
        trunk = M.drop_unread_frames(view_tokens, frame_valid, view_layout)
        if len(trunk.kept_rows) != self.L or not torch.equal(trunk.kept_rows.cpu(), torch.arange(self.L)):
            raise RuntimeError("StaticTrunk: the frame must be read whole")
        self.n_reg = 0
        if tr.register_tokens is not None:
            trunk = M.append_registers(trunk, tr.register_tokens)
            self.n_reg = len(tr.register_tokens)
            if not torch.equal(trunk.patch_rows.cpu(), torch.arange(self.L)):
                raise RuntimeError("StaticTrunk: registers expected after the patch tokens")
        self.trunk_seq = trunk
        self.query0 = tr.query_rays(batch, view_layout, trunk, cameras, dev)
        self.patch_rows = trunk.patch_rows if trunk.patch_rows is not None else torch.arange(self.L, device=dev)
        groups = tr.reference_groups(batch, dev)
        summaries = tr.summarizer(groups) if groups else []
        self.groups, self.summaries = groups, summaries
        self._context_constants(trunk, cameras, groups, summaries, dev)
        self.n_segments = int(self.query_segment.max()) + 1
        lo, hi = (float(x) for x in tr.trunk_cfg.ray_offcentre_range)
        self.depth_default = torch.tensor([lo, hi], device=dev).view(1, 1, 2)
        self.depth_grid = torch.tensor([list(self.grid)], dtype=torch.long, device=dev)
        self.frequencies = tr.blocks[0].reference_detail_attention.frequencies
        self.head_width = trunk.tokens.shape[1] // tr.cfg.heads

    def _context_constants(self, trunk, cameras, reference_groups, summaries, device) -> None:
        """Trunk.trunk_context's constant parts (no history; the same code order)."""
        tr = self.tr
        width = trunk.tokens.shape[1]
        dtype = trunk.tokens.dtype
        self.segment_view = trunk.segment_view.to(device).long()
        self.segment_frame = trunk.segment_frame.to(device).long()
        segment_sample = cameras["sample"][self.segment_view]
        self.segment_longest = cameras["longest"][self.segment_view]
        self.segment_of_layout = torch.nonzero(trunk.view_frame_offsets.to(device).diff() > 0).flatten()
        detail, reference_registers, reference_cameras = [], [], []
        n_reference = 0
        for group, summary in zip(reference_groups, summaries):
            n, length = len(group.sample), group.grid[0] * group.grid[1]
            n_registers = summary.registers.shape[1]
            reference_registers.append((summary.registers.flatten(0, 1), group.sample.repeat_interleave(n_registers)))
            patches = summary.patches
            if tr.pixel_injection is not None and group.rgb is not None:
                raw = F.unfold(group.rgb.float() * 2 - 1, PATCH, stride=PATCH).transpose(1, 2)
                patches = patches + tr.pixel_injection(raw.to(patches.dtype))
            picture = n_reference + torch.arange(n, device=device)
            detail.append((patches.flatten(0, 1), group.sample.repeat_interleave(length), picture.repeat_interleave(length),
                           V4.patch_pixel_centres(*group.grid, device).repeat(n, 1), None,
                           None if group.ids is None else group.ids.flatten(0, 1),
                           None if group.ignore is None else group.ignore.flatten(0, 1),
                           None if group.inst is None else group.inst.flatten(0, 1),
                           None if group.dom is None else group.dom.flatten(0, 1),
                           None if group.dom_share is None else group.dom_share.flatten(0, 1),
                           None if group.depth is None else group.depth.flatten(0, 1)))
            reference_cameras.append(group.cameras)
            n_reference += n
        self.key_cameras = V4.PictureCameras.cat(reference_cameras) if reference_cameras else V4.PictureCameras.empty(device)
        n_samples = int(cameras["sample"].max()) + 1
        # -- the reference detail keys (ray_keys' constant half)
        id_dim = tr.instance_cnn.code_dim if tr.instance_cnn is not None and tr.instance_cnn.match is not None else None
        gate_on = bool(tr.trunk_cfg.ray_ignore_gate or tr.trunk_cfg.ray_ignore_gate_cnn)
        inst_dim = None if tr.instance_cnn is None or tr.instance_cnn.feat_norm is None \
            else tr.instance_cnn.feat_norm.normalized_shape[0]
        parts = detail
        if parts:
            tokens = torch.cat([p[0].to(dtype) for p in parts])
            sample, picture, pixel = (torch.cat([p[i] for p in parts]) for i in (1, 2, 3))
            key_ids = torch.cat([p[5].float() if p[5] is not None else torch.zeros(len(p[0]), id_dim, device=device)
                                 for p in parts]) if id_dim is not None else None
            key_ignore = torch.cat([p[6].float() if p[6] is not None else torch.zeros(len(p[0]), device=device)
                                    for p in parts]) if gate_on else None
            key_inst = torch.cat([p[7].float() if p[7] is not None else torch.zeros(len(p[0]), inst_dim, device=device)
                                  for p in parts]) if inst_dim else None
            key_depth = torch.cat([p[10].float() if p[10] is not None else torch.zeros(len(p[0]), device=device)
                                   for p in parts]) if any(p[10] is not None for p in parts) else None
        else:
            tokens = trunk.tokens.new_zeros(0, width)
            sample = picture = torch.zeros(0, dtype=torch.long, device=device)
            pixel = torch.zeros(0, 2, device=device)
            key_ids = torch.zeros(0, id_dim, device=device) if id_dim is not None else None
            key_ignore = torch.zeros(0, device=device) if gate_on else None
            key_inst = torch.zeros(0, inst_dim, device=device) if inst_dim else None
            key_depth = None
        order = torch.argsort(sample, stable=True)
        tokens, sample, picture, pixel = tokens[order], sample[order], picture[order], pixel[order]
        key_ids = key_ids[order] if key_ids is not None else None
        key_ignore = key_ignore[order] if key_ignore is not None else None
        key_inst = key_inst[order] if key_inst is not None else None
        key_depth = key_depth[order] if key_depth is not None else None
        every = torch.ones_like(self.segment_frame, dtype=torch.bool)
        offsets = F.pad(torch.bincount(sample, minlength=n_samples).cumsum(0), (1, 0)).tolist()
        ranges = [[(offsets[b], offsets[b + 1])] if (ok and offsets[b + 1] > offsets[b]) else []
                  for b, ok in zip(segment_sample.tolist(), every.tolist())]
        layout = M.KeySegments.of(trunk.view_frame_offsets.to(device), ranges)
        self.detail = dict(tokens=tokens, layout=layout, picture=picture, pixel=pixel, key_ids=key_ids,
                           key_ignore=key_ignore, key_inst=key_inst, key_depth=key_depth)
        self.row_segment = self.segment_of_layout.repeat_interleave(layout.key_offsets.diff().long(),
                                                                    output_size=len(layout.key_rows))
        # map_keys_into_views' / offcentre_candidates' key side (constant; K^-1 is a host-checked inverse)
        rows = layout.key_rows
        key = (rows - 1).clamp_min(0)
        has_key = rows - 1 >= 0
        if len(picture):
            pic = picture[key]
            has_geometry = has_key & (pic >= 0)
            pic = pic.clamp_min(0)
            kc = self.key_cameras
            k_intr, k_pose = kc.intrinsics[pic], kc.camera_to_world[pic]
            ray = V4.rays_in_camera(pixel[key], k_intr)                       # (under the caller's autocast, as there)
            self.key_dir = (k_pose[:, :3, :3] @ ray[..., None])[..., 0]
            with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
                self.key_ray32 = V4.rays_in_camera(pixel[key].float(), k_intr.float())   # (offcentre: float32_geometry)
            self.key_static = dict(has_geometry=has_geometry, k_pose=k_pose, k_valid=kc.is_valid[pic], k_group=kc.group[pic])
        else:
            self.key_dir = self.key_ray32 = self.key_static = None

        # -- the register reads (constant)
        def register_keys(parts, query_offsets, seg_sample, seg_reads, bias=None):
            tokens_ = torch.cat([p[0].to(dtype) for p in parts]) if parts else trunk.tokens.new_zeros(0, width)
            sample_ = torch.cat([p[1] for p in parts]) if parts else torch.zeros(0, dtype=torch.long, device=device)
            order_ = torch.argsort(sample_, stable=True)
            key_bias = torch.cat(bias).to(dtype)[order_] if bias else None
            offs = F.pad(torch.bincount(sample_, minlength=n_samples).cumsum(0), (1, 0)).tolist()
            rng = [[(offs[b], offs[b + 1])] if (ok and offs[b + 1] > offs[b]) else []
                   for b, ok in zip(seg_sample, seg_reads)]
            lay = M.KeySegments.of(query_offsets.to(device), rng)
            key_rope = M.rope_tables(torch.zeros(len(tokens_), 2, device=device), width // tr.cfg.heads, tr.cfg.rope_base)
            return V4.SummaryKeys(tokens_[order_], lay, key_rope, key_bias)

        self.reference_summary = register_keys(reference_registers, trunk.sample_offsets, list(range(n_samples)),
                                               [True] * n_samples)
        n_frames = trunk.n_frames
        frame_sample = [b for b in range(n_samples) for _ in range(n_frames)]
        frame_reads = [True for _ in range(n_samples) for _ in range(n_frames)]      # (streaming: every frame reads)
        self.history = register_keys([], trunk.sample_frame_offsets, frame_sample, frame_reads, [])
        head_width = width // tr.cfg.heads
        self.rope = M.rope_tables(trunk.positions, head_width, tr.cfg.rope_base)
        self.frame_segments = M.SelfSegments.of(trunk.view_frame_offsets)
        self.cross_view_segments = M.SelfSegments.of(trunk.sample_frame_offsets)
        self.query_segment = torch.repeat_interleave(torch.arange(len(trunk.view_frame_offsets) - 1, device=device),
                                                     trunk.view_frame_offsets.to(device).diff().long(),
                                                     output_size=len(trunk.tokens))

    # ------------------------------------------------------------------------------------------------ per frame
    def _context(self, cameras, query, kernel_dtype):
        tr = self.tr
        d = self.detail
        sv, sf = self.segment_view, self.segment_frame
        segment_cameras = V4.PictureCameras(cameras["intrinsics"][sv, sf], cameras["pose"][sv, sf],
                                            cameras["valid"][sv], cameras["group"][sv])
        coord, position, valid = self._map_keys(segment_cameras)
        epi = {}
        if tr.trunk_cfg.ray_offcentre and "offcentre_depth" in cameras:
            tables = cameras["offcentre_depth"]
            seg_depth = dict(patch=tables["patch"][sv, sf], range=tables["range"][sv, sf], grid=tables["grid"][sv])
            if len(d["picture"]) == 0 or len(d["layout"].key_rows) == 0:
                waves, logit, anyc = V4.offcentre_candidates(d["layout"], segment_cameras, d["picture"], d["pixel"],
                                                             self.key_cameras, self.segment_of_layout, valid, d["key_depth"],
                                                             seg_depth, self.frequencies, tr.trunk_cfg, kernel_dtype)
            else:
                waves, logit, anyc = offcentre_dense(d["layout"], segment_cameras, d["picture"], d["pixel"], self.key_cameras,
                                                     self.segment_of_layout, valid, d["key_depth"], seg_depth,
                                                     self.frequencies, tr.trunk_cfg, kernel_dtype, self.row_segment,
                                                     key_ray=self.key_ray32)
            epi = dict(row_epi_waves=waves, row_epi_logit=logit, row_epi_any=anyc)
        keys = V4.RayKeys(d["tokens"], d["layout"], coord, position, valid, None, key_ids=d["key_ids"],
                          key_ignore=d["key_ignore"], key_inst=d["key_inst"], key_dom=None, key_dom_share=None, **epi)
        return V4.V4Context(rope=self.rope, frame_segments=self.frame_segments,
                            cross_view_segments=self.cross_view_segments,
                            query=query.prepare(self.frequencies, self.head_width, tr.cfg.rope_base, kernel_dtype),
                            history=self.history, reference_summary=self.reference_summary,
                            reference_detail=keys.prepare(self.frequencies, self.head_width, tr.cfg.rope_base, kernel_dtype),
                            query_segment=self.query_segment,
                            id_strength=None if tr.instance_cnn is None else tr.instance_cnn.strength)

    def _map_keys(self, segment_cameras):
        """trunk.map_keys_into_views with the key side precomputed (reset): only the view camera's projection."""
        d = self.detail
        layout = d["layout"]
        rows = layout.key_rows
        if self.key_dir is None:
            return V4.map_keys_into_views(layout, segment_cameras, self.segment_longest, d["picture"], d["pixel"],
                                          self.key_cameras, self.segment_of_layout)
        seg = self.row_segment
        ks = self.key_static
        v_intrinsics, v_pose = segment_cameras.intrinsics[seg], segment_cameras.camera_to_world[seg]
        mapped, in_front = V4.project_direction(self.key_dir, v_intrinsics, v_pose)
        same_centre = (ks["k_pose"][:, :3, 3] - v_pose[:, :3, 3]).norm(dim=-1) < 1e-5
        valid = (ks["has_geometry"] & ks["k_valid"] & segment_cameras.is_valid[seg]
                 & (ks["k_group"] == segment_cameras.group[seg]) & same_centre & in_front & (mapped.abs() < 1e5).all(-1))
        mapped = torch.where(valid[:, None], mapped, 0.0)
        position = torch.where(valid[:, None], V4.pixel_to_position(mapped, self.segment_longest[seg]), 0.0)
        return mapped / PATCH, position, valid

    def frame(self, g: dict) -> torch.Tensor:
        """One frame (a view group dict at the bucket: src_rgb (1, 1, 3, h, w) float ...) -> features (1, L, D) as
        the trunk's last layer gives them.  No host sync; run under the caller's autocast."""
        x, context = self.frame_context(*self.frame_encode(g), g)
        offset = None
        for index in range(len(self.tr.blocks)):
            x, offset = self.frame_block(index, x, context, offset)
        return self.frame_out(x)

    # the pieces (profile_stages times them one by one)
    def frame_encode(self, g: dict):
        """DINOv3 + G-buffer + class term (encode_source), the instance CNN -> (patch tokens (L, D), ids, inst)."""
        tr = self.tr
        group = dict(g)
        group["src_has"] = self.src_has
        tokens = tr.encode_source(group)                                    # (1, 1, L, D)
        seq = tokens.reshape(-1, tokens.shape[-1])
        q_ids = q_inst = None
        cnn = tr.instance_cnn
        if cnn is not None:
            term, ids, inst = cnn.encode(g["src_iid"].flatten(0, 1).to(self.device), self.sample, extras=True)
            seq = seq + term.reshape(-1, term.shape[-1]).to(seq.dtype)
            q_ids, q_inst = ids, inst
        return seq, q_ids, q_inst

    def frame_context(self, seq, q_ids, q_inst, g: dict):
        """Registers, the query rays' per-frame ids, the reference keys seen from this frame's camera -> (x, context)."""
        tr = self.tr
        cameras = dict(self.cam_const, intrinsics=g["cam_K"].reshape(1, 1, 3, 3).float(),
                       pose=g["cam_c2w"].reshape(1, 1, 4, 4).float())
        if tr.trunk_cfg.ray_offcentre:
            cameras["offcentre_depth"] = view_depth_tables(g["src_depth"], g["src_depth_valid"], self.depth_default,
                                                           self.depth_grid)
        tokens = seq
        if self.n_reg:
            tokens = torch.cat([seq, tr.register_tokens.to(seq.dtype)])
        query = self.query0
        S = len(tokens)
        if q_ids is not None:
            kept = q_ids.reshape(-1, q_ids.shape[-1])
            query = dataclasses.replace(query, ids=kept.new_zeros(S, kept.shape[1]).index_copy(0, self.patch_rows, kept))
        if q_inst is not None:
            kept = q_inst.reshape(-1, q_inst.shape[-1])
            query = dataclasses.replace(query, inst=kept.new_zeros(S, kept.shape[1]).index_copy(0, self.patch_rows, kept))
        kernel_dtype = next((torch.get_autocast_dtype(d) for d in ("cuda", "cpu") if torch.is_autocast_enabled(d)),
                            tokens.dtype)
        return tokens, self._context(cameras, query, kernel_dtype)

    def frame_block(self, index: int, x, context, offset):
        tr = self.tr
        x, evidence = tr.blocks[index](x, context, offset)
        if index < len(tr.offset_networks):
            offset = offset_forward(tr.offset_networks[index], x, evidence, context.query, context.query_segment,
                                    self.n_segments)
        return x, offset

    def frame_out(self, x):
        return self.tr.out_norm(x)[:self.L][None]


# ================================================================================================ the cached key side
def _rda_cache(rda, d: dict, dtype) -> dict:
    """RayReadAttention.forward's key side for the clip's reference keys (constant per clip; the forward's own code, run
    once in reset under the same autocast): K / V rows after k_norm and the null key, the bonus coefficients (with the
    ignore gate), the off-centre content logits, the instance score's key channels times the skip gate."""
    layout = d["layout"]
    rows = layout.key_rows
    source = d["tokens"]
    heads, hw = rda.heads, rda.head_width
    projected = rda.to_kv(source)
    kd = projected.dtype
    k, v = projected.view(len(source), 2, heads, hw).unbind(1)
    k = rda.k_norm(k).to(kd)
    null_key, null_value = (t.to(kd) for t in rda.null_key_value)
    kc = dict(dtype=kd)
    kc["k"] = torch.cat([null_key[None], k])[rows].contiguous()
    kc["v"] = torch.cat([null_value[None], v.contiguous()])[rows].contiguous()
    kc["coef"] = rda.key_coefficients(source, layout, kd, d["key_ignore"] if rda.ignore_gate is not None else None,
                                      d["key_inst"], None)
    kc["epi_content"] = None
    if rda.offcentre_gamma is not None:
        content = rda.offcentre_from_content(source).float()
        kc["epi_content"] = torch.cat([content.new_zeros(1, content.shape[1]), content])[rows]
    kc["k_ids"] = None
    if d["key_ids"] is not None:
        row_ids = torch.cat([d["key_ids"].new_zeros(1, d["key_ids"].shape[1]), d["key_ids"]])[rows]
        k_ids = row_ids[:, None, :].expand(-1, heads, -1)
        if rda.skip_q_bias is not None:
            z_k = rda.skip_k_content(rda.skip_k_norm(source)).float() + rda.skip_k_bias.float()[None]
            if d["key_inst"] is not None:
                z_k = z_k + rda.skip_k_inst(d["key_inst"]).float()
            keep_k = 1 - torch.cat([z_k.new_zeros(1, heads), torch.sigmoid(z_k)])[rows]
            k_ids = k_ids.float() * keep_k[..., None]
        kc["k_ids"] = k_ids.to(kd).contiguous()
    return kc


def cached_ray_read(self, x, keys, query, offset=None, return_evidence: bool = False, id_strength=None):
    """RayReadAttention.forward (the released configuration: spectrum evidence, off-centre bonus, instance score with the
    skip gate, no ignore key scale, no route-B mask) with the key side from ``self._kc`` -- the same arithmetic, the
    per-frame part only: q, the RoPE of q and of the mapped key rows, the bonus channels, the attention, the readout."""
    kc = self._kc
    n_queries, heads, head_width = len(x), self.heads, self.head_width
    layout = keys.layout
    dtype = kc["dtype"]
    q = self.q_norm(self.to_q(x).view(n_queries, heads, head_width)).to(dtype)
    q = V4.rope_half(q, query.rope)
    k = V4.rope_half(kc["k"], keys.row_rope)
    scale = head_width ** -0.5
    n_frequencies = len(self.frequencies)
    q_bonus = V4.rotate(*self.query_coefficients(x), *self.query_waves(x, query, offset)) / scale
    coefficients = kc["coef"]
    k_bonus = V4.rotate(*coefficients, keys.row_waves[:, None, :n_frequencies], keys.row_waves[:, None, n_frequencies:])
    if self.offcentre_gamma is not None and keys.row_epi_waves is not None:
        logit = keys.row_epi_logit + kc["epi_content"]
        logit = torch.where(keys.row_epi_any[:, None], logit, torch.zeros_like(logit))
        weight = torch.softmax(logit, -1) * keys.row_epi_any[:, None]
        epi = torch.einsum("rj,rjm->rm", weight.to(keys.row_epi_waves.dtype), keys.row_epi_waves)
        extra = V4.rotate(*coefficients, epi[:, None, :n_frequencies], epi[:, None, n_frequencies:])
        k_bonus = k_bonus + (self.offcentre_gamma.to(extra.dtype)[None, :, None] * extra).to(k_bonus.dtype)
    q = torch.cat([q.to(dtype), q_bonus.to(dtype)], -1)
    k = torch.cat([k.to(dtype), k_bonus.to(dtype)], -1)
    v = kc["v"]
    if self.evidence == "centroid":
        spare = v.new_zeros(len(v), heads, q_bonus.shape[-1] - 3)
        v = torch.cat([v, keys.row_evidence[:, None].expand(-1, heads, -1).to(v.dtype), spare], -1)
    elif self.evidence == "spectrum":
        v = torch.cat([v, keys.row_waves[:, None].expand(-1, heads, -1).to(v.dtype)], -1)
    else:
        v = F.pad(v, (0, q_bonus.shape[-1]))
    if id_strength is not None and query.ids is not None and kc["k_ids"] is not None:
        q_ids = id_strength.float()[None, :, None] * query.ids.float()[:, None, :] / scale
        if self.skip_q_bias is not None:
            z_q = self.skip_q_content(x).float() + self.skip_q_bias.float()[None]
            if query.inst is not None:
                z_q = z_q + self.skip_q_inst(query.inst).float()
            q_ids = q_ids * (1 - torch.sigmoid(z_q))[..., None]
        q = torch.cat([q, q_ids.to(dtype)], -1)
        k = torch.cat([k, kc["k_ids"]], -1)
        v = F.pad(v, (0, query.ids.shape[-1]))
    out = M.varlen_attention(q, k, v, layout.query_offsets, layout.key_offsets, layout.max_query_len,
                             layout.max_key_len, scale)
    content, evidence = out[..., :head_width].reshape(n_queries, -1), None
    n_bonus = q_bonus.shape[-1]
    if self.evidence == "centroid":
        evidence = self.read_centroid(out[..., head_width:head_width + 3], query)
        features = evidence * self.evidence_normalizer
    elif self.evidence == "spectrum":
        evidence = features = self.read_spectrum(out[..., head_width:head_width + n_bonus], query)
    if evidence is not None:
        content = torch.cat([content, features.reshape(n_queries, -1).to(content.dtype)], -1)
    result = self.to_out(content.to(x.dtype))
    return (result, evidence) if return_evidence else result


def install_cached_keys(st: "StaticTrunk") -> int:
    """Every block's ray read reads the clip's cached key side (call after StaticTrunk.reset, under its autocast)."""
    n = 0
    for blk in st.tr.blocks:
        rda = blk.reference_detail_attention
        if getattr(rda, "ignore_key_scale", None) is not None or len(st.detail["tokens"]) == 0:
            continue                                     # (not this configuration: the original forward stays)
        rda._kc = _rda_cache(rda, st.detail, None)
        rda.forward = types.MethodType(cached_ray_read, rda)
        n += 1
    return n


def uninstall_cached_keys(st: "StaticTrunk") -> None:
    for blk in st.tr.blocks:
        rda = blk.reference_detail_attention
        rda.__dict__.pop("forward", None)
        rda.__dict__.pop("_kc", None)
