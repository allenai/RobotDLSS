from __future__ import annotations
import torch
import torch.nn.functional as F
from . import memory as FMEM

RAW = 19


class FastBanks:
    def __init__(self, reader, g: dict, device):
        self.reader, self.cfg, self.device = (reader, reader.cfg, device)
        self.n = int(g["src_rgb"].shape[0])
        self.grid = FMEM.grid_of(*g["src_rgb"].shape[-2:])
        self.poses = None
        if "cam_c2w" in g:
            c2w = g["cam_c2w"].detach().float().cpu()
            valid = (
                g["camera_valid"].detach().cpu().bool() if "camera_valid" in g else torch.ones(self.n, dtype=torch.bool)
            )
            self.poses = [c2w[j] if bool(valid[j]) else None for j in range(self.n)]
        h, w = self.grid
        probe = FMEM.make_entry(torch.zeros(h * w, 1, device=device), self.grid, 0.0, None, 1.0, self.cfg.pool)
        self.cell_pos = probe["cell_pos"]
        self.np = int(self.cell_pos.shape[0])
        self.entries = [[] for _ in range(self.n)]
        self.counts = dict(offered=0, stored=0, evicted=0, time=0, move=0, first=0)
        self._pos_rep = {}

    def pose(self, j: int, t_idx: int):
        if self.poses is None or self.poses[j] is None:
            return None
        return self.poses[j][t_idx]

    def due(self, j: int, t: float, pose):
        ent = self.entries[j]
        if not ent:
            return "first"
        last = ent[-1]
        gap = float(t) - last["t"]
        if gap < self.cfg.min_gap_s:
            return None
        if gap >= self.cfg.store_every_s:
            return "time"
        if pose is not None and last["pose"] is not None:
            deg, dist = FMEM.camera_move(last["pose"], pose)
            if deg >= self.cfg.move_deg or dist >= self.cfg.move_m:
                return "move"
        return None

    def offer(self, t_idx: int, t: float, tok) -> list:
        reasons = []
        h, w = self.grid
        for j in range(self.n):
            self.counts["offered"] += 1
            pose = self.pose(j, t_idx)
            reason = self.due(j, t, pose)
            reasons.append(reason)
            if reason is None:
                continue
            z = tok[j].detach().float()
            zz = z.t().reshape(1, z.shape[1], h, w)
            if self.cfg.pool > 1:
                zz = F.avg_pool2d(zz, self.cfg.pool, self.cfg.pool, ceil_mode=True)
            self._push(
                j,
                dict(
                    z=zz[0].flatten(1).t().contiguous(),
                    t=float(t),
                    level=1.0,
                    pose=None if pose is None else pose.reshape(4, 4),
                ),
            )
            self.counts[reason] += 1
        return reasons

    def _push(self, j: int, entry: dict) -> None:
        ent = self.entries[j]
        if ent and entry["t"] < ent[-1]["t"]:
            raise ValueError(f"memory bank: time went back ({entry['t']} after {ent[-1]['t']})")
        ent.append(entry)
        self.counts["stored"] += 1
        while len(ent) > self.cfg.capacity:
            ent.pop(self._victim(ent))
            self.counts["evicted"] += 1

    def _victim(self, ent: list) -> int:
        n = len(ent)
        if self.cfg.evict == "fifo" or n <= 2:
            return 0
        ts = [e["t"] for e in ent]
        now = ts[-1]
        score = [(ts[i + 1] - ts[i - 1]) / max(now - ts[i], 1e-06) for i in range(1, n - 1)]
        return 1 + min(range(len(score)), key=score.__getitem__)

    def times(self, j: int) -> list:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def reference_reads(self, t_idx: int, t_now: float) -> list:
        out = []
        for j, ent in enumerate(self.entries):
            if not ent:
                out.append(None)
                continue
            entries = [
                dict(z=e["z"], cell_pos=self.cell_pos, t=e["t"], level=e["level"], grid=self.grid, pose=e["pose"])
                for e in ent
            ]
            out.append(dict(entries=entries, t=float(t_now), pose=self.pose(j, t_idx)))
        return out

    def read(self, t_idx: int, t_now: float):
        if not any(self.entries):
            return None
        dev, npt = (self.device, self.np)
        kmax = max((len(e) for e in self.entries))
        nb = kmax * npt
        raw = torch.zeros(self.n, kmax, RAW)
        kept = torch.zeros(self.n, kmax, dtype=torch.bool)
        row = torch.zeros(self.n)
        posed = []
        for j, ent in enumerate(self.entries):
            if not ent:
                kept[j] = True
                continue
            row[j] = 1.0
            pose = self.pose(j, t_idx)
            inv = torch.linalg.inv(pose.double()) if pose is not None else None
            k = len(ent)
            raw[j, :k, 0] = torch.tensor([max(float(t_now) - e["t"], 0.0) for e in ent])
            raw[j, :k, 1] = torch.tensor([1.0 - float(e["level"]) for e in ent])
            for i, e in enumerate(ent):
                if inv is not None and e["pose"] is not None:
                    raw[j, i, 2:18] = (inv @ e["pose"].double()).float().flatten()
                    raw[j, i, 18] = 1.0
                    posed.append((j, i))
            kept[j, :k] = True
        cuda = dev.type == "cuda"
        host = torch.cat([raw.flatten(1), kept.float(), row[:, None]], 1)
        if cuda:
            host = host.pin_memory()
        packed = host.to(dev, non_blocking=cuda)
        r_dev = packed[:, : kmax * RAW].reshape(self.n, kmax, RAW)
        k_dev = packed[:, kmax * RAW : kmax * RAW + kmax] > 0.5
        row_dev = packed[:, -1].contiguous()
        d = r_dev[..., 0].contiguous()
        from . import head_context as FC

        four = FC.fourier(d.reshape(-1), 8, 0.1, 300.0).view(self.n, kmax, 16)
        rel = r_dev[..., 2:18].reshape(self.n, kmax, 4, 4)
        if posed:
            norm = torch.stack([rel[j, k, :3, 3].norm() for j in range(self.n) for k in range(kmax)]).view(self.n, kmax)
        else:
            norm = torch.zeros(self.n, kmax, device=dev)
        flag = r_dev[..., 18:19]
        relf = torch.cat(
            [(rel[..., :3, :3] - torch.eye(3, device=dev)).flatten(-2), rel[..., :3, 3], norm[..., None], flag], -1
        )
        relf = torch.where(flag > 0.5, relf, torch.zeros_like(relf))
        feat_e = torch.cat([four, torch.log1p(d)[..., None], r_dev[..., 1:2], relf], -1)
        feat_e = torch.where(k_dev[..., None] & (row_dev[:, None, None] > 0.5), feat_e, torch.zeros_like(feat_e))
        f_dev = feat_e[:, :, None]
        feat = f_dev.expand(self.n, kmax, npt, FMEM.ENTRY_FEATURES).reshape(self.n, nb, FMEM.ENTRY_FEATURES)
        mask = k_dev[:, :, None].expand(self.n, kmax, npt).reshape(self.n, nb)
        z = torch.zeros(
            self.n, nb, self.entries[next((j for j, e in enumerate(self.entries) if e))][0]["z"].shape[1], device=dev
        )
        pos = torch.zeros(self.n, nb, 2, device=dev)
        rep = self._pos_rep.get(kmax)
        if rep is None:
            rep = self.cell_pos.repeat(kmax, 1)
            self._pos_rep[kmax] = rep
        for j, ent in enumerate(self.entries):
            if ent:
                k = len(ent) * npt
                z[j, :k] = torch.cat([e["z"] for e in ent])
                pos[j, :k] = rep[:k]
        return dict(z=z, pos=pos, feat=feat.contiguous(), mask=mask.contiguous(), row=row_dev)
