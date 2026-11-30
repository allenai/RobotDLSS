from __future__ import annotations
import torch
import torch.nn.functional as F


class ContextCache:
    def __init__(self, trunk):
        self.trunk = trunk
        self.orig = trunk.trunk_context
        trunk.trunk_context = self
        self.reset()
        self.hits = self.misses = 0

    def reset(self):
        self.const = None
        self.key = None

    def uninstall(self):
        self.trunk.trunk_context = self.orig

    def __call__(
        self, trunk, view_layout, cameras, query, reference_groups, history_groups, summaries, streaming, device
    ):
        from . import trunk as TRUNK
        from . import layers as M

        self_ = self.trunk
        if history_groups:
            return self.orig(
                trunk, view_layout, cameras, query, reference_groups, history_groups, summaries, streaming, device
            )
        key = (
            tuple((id(g) for g in reference_groups)),
            tuple((id(s) for s in summaries)),
            bool(streaming),
            tuple(trunk.tokens.shape),
            trunk.tokens.dtype,
            int(trunk.n_frames),
        )
        if self.const is None or key != self.key:
            self.misses += 1
            self.const = self._constants(trunk, cameras, reference_groups, summaries, streaming, device)
            self.key = key
        else:
            self.hits += 1
        c = self.const
        width, dtype = (c["width"], c["dtype"])
        segment_view, segment_frame = (c["segment_view"], c["segment_frame"])
        segment_cameras = TRUNK.PictureCameras(
            cameras["intrinsics"][segment_view, segment_frame],
            cameras["pose"][segment_view, segment_frame],
            cameras["valid"][segment_view],
            cameras["group"][segment_view],
        )
        d = c["detail"]
        coord, position, valid = TRUNK.map_keys_into_views(
            d["layout"],
            segment_cameras,
            c["segment_longest"],
            d["picture"],
            d["pixel"],
            c["reference_cameras"],
            c["segment_of_layout"],
        )
        epi = {}
        if self_.trunk_cfg.ray_offcentre and "offcentre_depth" in cameras:
            tables = cameras["offcentre_depth"]
            seg_depth = dict(
                patch=tables["patch"][segment_view, segment_frame],
                range=tables["range"][segment_view, segment_frame],
                grid=tables["grid"][segment_view],
            )
            kernel = next(
                (torch.get_autocast_dtype(dd) for dd in ("cuda", "cpu") if torch.is_autocast_enabled(dd)), dtype
            )
            waves, logit, anyc = TRUNK.offcentre_candidates(
                d["layout"],
                segment_cameras,
                d["picture"],
                d["pixel"],
                c["reference_cameras"],
                c["segment_of_layout"],
                valid,
                d["key_depth"],
                seg_depth,
                self_.blocks[0].reference_detail_attention.frequencies,
                self_.trunk_cfg,
                kernel,
            )
            epi = dict(row_epi_waves=waves, row_epi_logit=logit, row_epi_any=anyc)
        keys = TRUNK.RayKeys(
            d["tokens"],
            d["layout"],
            coord,
            position,
            valid,
            d["bias"],
            key_ids=d["key_ids"],
            key_ignore=d["key_ignore"],
            key_inst=d["key_inst"],
            key_dom=d["key_dom"],
            key_dom_share=d["key_dom_share"],
            **epi,
        )
        frequencies, head_width = (self_.blocks[0].reference_detail_attention.frequencies, width // self_.cfg.heads)
        kernel_dtype = next(
            (torch.get_autocast_dtype(dd) for dd in ("cuda", "cpu") if torch.is_autocast_enabled(dd)), dtype
        )
        return TRUNK.V4Context(
            rope=c["rope"],
            frame_segments=c["frame_segments"],
            cross_view_segments=c["cross_view_segments"],
            query=query.prepare(frequencies, head_width, self_.cfg.rope_base, kernel_dtype),
            history=c["history"],
            reference_summary=c["reference_summary"],
            reference_detail=keys.prepare(frequencies, head_width, self_.cfg.rope_base, kernel_dtype),
            query_segment=c["query_segment"],
            id_strength=None if self_.instance_cnn is None else self_.instance_cnn.strength,
        )

    def _constants(self, trunk, cameras, reference_groups, summaries, streaming, device) -> dict:
        from . import trunk as TRUNK
        from . import layers as M

        self_ = self.trunk
        PATCH = TRUNK.PATCH
        width = trunk.tokens.shape[1]
        dtype = trunk.tokens.dtype
        segment_view = trunk.segment_view.to(device).long()
        segment_frame = trunk.segment_frame.to(device).long()
        segment_sample = cameras["sample"][segment_view]
        segment_longest = cameras["longest"][segment_view]
        segment_of_layout = torch.nonzero(trunk.view_frame_offsets.to(device).diff() > 0).flatten()
        detail, reference_registers, reference_cameras = ([], [], [])
        n_reference = 0
        for group, summary in zip(reference_groups, summaries):
            n, length = (len(group.sample), group.grid[0] * group.grid[1])
            n_registers = summary.registers.shape[1]
            reference_registers.append((summary.registers.flatten(0, 1), group.sample.repeat_interleave(n_registers)))
            patches = summary.patches
            if self_.pixel_injection is not None and group.rgb is not None:
                raw = F.unfold(group.rgb.float() * 2 - 1, PATCH, stride=PATCH).transpose(1, 2)
                patches = patches + self_.pixel_injection(raw.to(patches.dtype))
            picture = n_reference + torch.arange(n, device=device)
            detail.append(
                (
                    patches.flatten(0, 1),
                    group.sample.repeat_interleave(length),
                    picture.repeat_interleave(length),
                    TRUNK.patch_pixel_centres(*group.grid, device).repeat(n, 1),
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
        reference_cameras = (
            TRUNK.PictureCameras.cat(reference_cameras) if reference_cameras else TRUNK.PictureCameras.empty(device)
        )
        every = torch.ones_like(segment_frame, dtype=torch.bool)
        d = self._detail_keys(trunk, detail, cameras, segment_sample, every, device, width, dtype)
        n_samples = int(cameras["sample"].max()) + 1
        n_frames = trunk.n_frames

        def register_keys(parts, query_offsets, seg_sample, seg_reads, bias=None):
            tokens = torch.cat([p[0].to(dtype) for p in parts]) if parts else trunk.tokens.new_zeros(0, width)
            sample = torch.cat([p[1] for p in parts]) if parts else torch.zeros(0, dtype=torch.long, device=device)
            order = torch.argsort(sample, stable=True)
            key_bias = torch.cat(bias).to(dtype)[order] if bias else None
            offsets = F.pad(torch.bincount(sample, minlength=n_samples).cumsum(0), (1, 0)).tolist()
            ranges = [
                [(offsets[b], offsets[b + 1])] if ok and offsets[b + 1] > offsets[b] else []
                for b, ok in zip(seg_sample, seg_reads)
            ]
            layout = M.KeySegments.of(query_offsets.to(device), ranges)
            key_rope = M.rope_tables(
                torch.zeros(len(tokens), 2, device=device), width // self_.cfg.heads, self_.cfg.rope_base
            )
            return TRUNK.SummaryKeys(tokens[order], layout, key_rope, key_bias)

        reference_summary = register_keys(
            reference_registers, trunk.sample_offsets, list(range(n_samples)), [True] * n_samples
        )
        frame_sample = [b for b in range(n_samples) for _ in range(n_frames)]
        frame_reads = [streaming or t >= 1 for _ in range(n_samples) for t in range(n_frames)]
        history = register_keys([], trunk.sample_frame_offsets, frame_sample, frame_reads, [])
        head_width = width // self_.cfg.heads
        return dict(
            width=width,
            dtype=dtype,
            segment_view=segment_view,
            segment_frame=segment_frame,
            segment_longest=segment_longest,
            segment_of_layout=segment_of_layout,
            detail=d,
            reference_cameras=reference_cameras,
            reference_summary=reference_summary,
            history=history,
            rope=M.rope_tables(trunk.positions, head_width, self_.cfg.rope_base),
            frame_segments=M.SelfSegments.of(trunk.view_frame_offsets),
            cross_view_segments=M.SelfSegments.of(trunk.sample_frame_offsets),
            query_segment=torch.repeat_interleave(
                torch.arange(len(trunk.view_frame_offsets) - 1, device=device),
                trunk.view_frame_offsets.to(device).diff().long(),
                output_size=len(trunk.tokens),
            ),
        )

    def _detail_keys(self, trunk, parts, cameras, segment_sample, reads, device, width, dtype) -> dict:
        from . import layers as M

        self_ = self.trunk
        id_dim = (
            self_.instance_cnn.code_dim
            if self_.instance_cnn is not None and self_.instance_cnn.match is not None
            else None
        )
        key_ids = None
        gate_on = bool(self_.trunk_cfg.ray_ignore_gate or self_.trunk_cfg.ray_ignore_gate_cnn)
        key_ignore = torch.zeros(0, device=device) if gate_on else None
        inst_dim = (
            None
            if self_.instance_cnn is None or self_.instance_cnn.feat_norm is None
            else self_.instance_cnn.feat_norm.normalized_shape[0]
        )
        key_inst = torch.zeros(0, inst_dim, device=device) if inst_dim else None
        dom_on = self_.trunk_cfg.keep_gate_loss > 0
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
        key_depth = None
        if self_.trunk_cfg.ray_offcentre and parts and any((len(p) > 10 and p[10] is not None for p in parts)):
            key_depth = torch.cat(
                [
                    p[10].float() if len(p) > 10 and p[10] is not None else torch.zeros(len(p[0]), device=device)
                    for p in parts
                ]
            )[order]
        return dict(
            tokens=tokens,
            layout=layout,
            picture=picture,
            pixel=pixel,
            bias=bias,
            key_ids=key_ids,
            key_ignore=key_ignore,
            key_inst=key_inst,
            key_dom=key_dom,
            key_dom_share=key_dom_share,
            key_depth=key_depth,
        )
