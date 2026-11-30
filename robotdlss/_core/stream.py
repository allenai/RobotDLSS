from __future__ import annotations
import torch


class RefCache:
    def __init__(self, trunk):
        self.trunk = trunk
        self._groups_fn = trunk.reference_groups
        self._summ_fn = trunk.summarizer.forward
        self.enabled = True
        self.reset()
        trunk.reference_groups = self._groups
        trunk.summarizer.forward = self._summarize

    def reset(self) -> None:
        self.groups = self.codes = self.summaries = self.refs_key_seen = None
        self.hits = self.misses = 0

    @staticmethod
    def refs_key(batch):
        return tuple(
            (
                (k, f, v.data_ptr(), tuple(v.shape))
                for k, g in sorted((batch.get("refs") or {}).items())
                for f, v in sorted(g.items())
                if hasattr(v, "data_ptr") and f != "view_map"
            )
        )

    def _codes(self):
        cnn = getattr(self.trunk, "instance_cnn", None)
        return None if cnn is None or cnn.codes is None else cnn.codes

    def _groups(self, batch, device):
        codes = self._codes()
        key = self.refs_key(batch)
        if (
            self.enabled
            and self.groups is not None
            and (key == self.refs_key_seen)
            and (
                codes is None
                and self.codes is None
                or (
                    codes is not None
                    and self.codes is not None
                    and (codes.shape == self.codes.shape)
                    and torch.equal(codes, self.codes)
                )
            )
        ):
            self.hits += 1
            return self.groups
        self.misses += 1
        self.groups = self._groups_fn(batch, device)
        self.refs_key_seen = key
        self.codes = None if codes is None else codes.clone()
        self.summaries = None
        return self.groups

    def _summarize(self, groups):
        same = (
            self.enabled
            and self.groups is not None
            and (len(groups) == len(self.groups))
            and all((a is b for a, b in zip(groups, self.groups)))
        )
        if same and self.summaries is not None:
            return self.summaries
        out = self._summ_fn(groups)
        if same:
            self.summaries = out
        return out


@torch.no_grad()
def stream(
    model,
    batch: dict,
    times: list,
    device,
    context: bool = True,
    anchor_every_s: float | None = None,
    on_frame=None,
    cache: RefCache | None = None,
    autocast: bool = True,
    keep_on_gpu: bool = False,
) -> dict:
    raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
