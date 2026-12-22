"""The long-term memory bank of ONE camera on the GPU: fixed capacity, no host synchronization.

memory.MemoryBank keeps a Python list of entries and decides on the host when to store and which entry to evict.  The
same rules run here as tensor operations on fixed buffers, so that reading and storing sit inside the per-frame CUDA
graph:

    bank = GpuBank(reader_cfg, grid=(h, w), latent=128, device)
    mem = bank.read(t_now, pose_now)      # the reader's inputs for one camera, padded to the capacity
    bank.offer(tokens, t_now, pose_now)   # stores the frame when due (first frame / every store_every_s / camera
                                          # moved), thinning out old entries when full

Entries stay sorted by time.  Times are float64 scalars on the device, poses float32 camera-to-world (4, 4).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .. import memory as FM


class GpuBank:
    def __init__(self, cfg, grid: tuple, latent: int, device):
        self.cfg = cfg
        self.grid = (int(grid[0]), int(grid[1]))
        self.device = device
        C = int(cfg.capacity)
        probe = FM.make_entry(torch.zeros(self.grid[0] * self.grid[1], latent), self.grid, 0.0, None, 1.0, cfg.pool)
        self.P = int(probe["z"].shape[0])
        self.C, self.D = C, int(latent)
        self.cell_pos = probe["cell_pos"].to(device)
        self.pos_all = self.cell_pos.repeat(C, 1)[None].contiguous()
        self.z = torch.zeros(C, self.P, latent, device=device)
        self.t = torch.zeros(C, device=device, dtype=torch.float64)
        self.level = torch.ones(C, device=device)
        self.pose = torch.eye(4, device=device).repeat(C, 1, 1)
        self.has_pose = torch.zeros(C, dtype=torch.bool, device=device)
        self.n = torch.zeros((), dtype=torch.long, device=device)
        self.arange = torch.arange(C, device=device)
        self.periods = torch.logspace(math.log10(0.1), math.log10(300.0), 8, device=device)
        self.eye3 = torch.eye(3, device=device)
        self.stored = torch.zeros((), dtype=torch.long, device=device)

    def state(self) -> list:
        return [self.z, self.t, self.level, self.pose, self.has_pose, self.n, self.stored]

    # ------------------------------------------------------------------------------------------------ read
    def read(self, t_now: torch.Tensor, pose_now: torch.Tensor | None) -> dict:
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            return self._read(t_now, pose_now)

    def _read(self, t_now, pose_now) -> dict:
        C, P = self.C, self.P
        valid = self.arange < self.n
        d = (t_now.double() - self.t).clamp_min(0.0).float()
        a = 2 * math.pi * d[:, None] / self.periods[None]
        parts = [torch.cat([a.sin(), a.cos()], -1), torch.log1p(d)[:, None], (1.0 - self.level)[:, None]]
        if pose_now is not None:
            pn = pose_now.double().reshape(4, 4)              # rigid inverse (no LAPACK call inside the graph)
            rt_ = pn[:3, :3].transpose(0, 1)
            inv = torch.cat([torch.cat([rt_, -(rt_ @ pn[:3, 3:4])], 1), pn[3:4]], 0)
            rel = (inv[None] @ self.pose.double()).float()
            r, tt = rel[:, :3, :3] - self.eye3, rel[:, :3, 3]
            pose_f = torch.cat([r.flatten(1), tt, tt.norm(dim=-1, keepdim=True), torch.ones_like(tt[:, :1])], -1)
            pose_f = torch.where(self.has_pose[:, None], pose_f, torch.zeros_like(pose_f))
        else:
            pose_f = torch.zeros(C, 14, device=self.device)
        feat = torch.cat(parts + [pose_f], -1)
        feat = torch.where(valid[:, None], feat, torch.zeros_like(feat))
        any_e = self.n > 0
        mask = valid[:, None].expand(C, P).reshape(1, C * P)
        mask = torch.where(any_e, mask, torch.ones_like(mask))          # an empty bank attends to its padding
        z = torch.where(valid[:, None, None], self.z, torch.zeros_like(self.z)).reshape(1, C * P, self.D)
        pos = torch.where(valid[:, None].expand(C, P).reshape(1, C * P, 1), self.pos_all, torch.zeros_like(self.pos_all))
        return dict(z=z, pos=pos, feat=feat[:, None].expand(C, P, feat.shape[-1]).reshape(1, C * P, -1),
                    mask=mask, row=any_e.float().reshape(1))

    # ------------------------------------------------------------------------------------------------ store
    def _due(self, t_now, pose_now) -> torch.Tensor:
        cfg = self.cfg
        empty = self.n == 0
        last = (self.n - 1).clamp_min(0).view(1)
        gap = t_now.double() - self.t.index_select(0, last)[0]
        due = empty | ((gap >= cfg.min_gap_s) & (gap >= cfg.store_every_s))
        if pose_now is not None:
            a = self.pose.index_select(0, last)[0].double()
            b = pose_now.double().reshape(4, 4)
            r = a[:3, :3].transpose(0, 1) @ b[:3, :3]
            cos = ((torch.diagonal(r).sum() - 1) / 2).clamp(-1, 1)
            deg = torch.rad2deg(torch.arccos(cos))
            dist = (a[:3, 3] - b[:3, 3]).norm()
            move = self.has_pose.index_select(0, last)[0] & ((deg >= cfg.move_deg) | (dist >= cfg.move_m))
            due = due | ((gap >= cfg.min_gap_s) & move)
        return due

    def offer(self, tokens: torch.Tensor, t_now: torch.Tensor, pose_now: torch.Tensor | None) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            return self._offer(tokens, t_now, pose_now)

    def _offer(self, tokens, t_now, pose_now) -> torch.Tensor:
        cfg = self.cfg
        C = self.C
        h, w = self.grid
        due = self._due(t_now, pose_now)
        z = tokens[0].detach().float()
        zz = z.t().reshape(1, z.shape[1], h, w)
        if cfg.pool > 1:
            zz = F.avg_pool2d(zz, cfg.pool, cfg.pool, ceil_mode=True)
        z_new = zz[0].flatten(1).t()
        t_new = t_now.double().reshape(())
        p_new = pose_now.float().reshape(4, 4) if pose_now is not None else torch.eye(4, device=self.device)
        hp_new = torch.full((), pose_now is not None, dtype=torch.bool, device=self.device)
        full = self.n >= C
        at = (self.arange == self.n.clamp(max=C - 1)) & due & ~full
        ext_t = torch.cat([self.t, t_new[None]])
        if cfg.evict == "fifo" or C + 1 <= 2:
            victim = torch.zeros((), dtype=torch.long, device=self.device)
        else:
            now = ext_t[-1]
            i = torch.arange(1, C, device=self.device)
            score = (ext_t[i + 1] - ext_t[i - 1]) / torch.clamp(now - ext_t[i], min=1e-6)
            victim = 1 + torch.argmin(score)
        src = self.arange + (self.arange >= victim).long()
        evict = due & full

        def merged(buf, new):
            ext = torch.cat([buf, new[None].to(buf.dtype)])
            shifted = ext[src]
            sel_a = at.view(-1, *([1] * (buf.dim() - 1)))
            out = torch.where(sel_a, new[None].to(buf.dtype).expand_as(buf), buf)
            return torch.where(evict, shifted, out)

        z_m, t_m, p_m = merged(self.z, z_new), merged(self.t, t_new), merged(self.pose, p_new)
        hp_m, lv_m = merged(self.has_pose, hp_new), merged(self.level, torch.ones((), device=self.device))
        self.z.copy_(z_m)
        self.t.copy_(t_m)
        self.pose.copy_(p_m)
        self.has_pose.copy_(hp_m)
        self.level.copy_(lv_m)
        self.n.copy_(torch.where(due & ~full, self.n + 1, self.n))
        self.stored.add_(due.long())
        return due

    def times(self) -> list:
        """(host; synchronizes) the times of the stored entries, in seconds."""
        n = int(self.n)
        return [round(float(x), 3) for x in self.t[:n].tolist()]
