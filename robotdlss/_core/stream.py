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
    from . import batching as R

    if cache is not None:
        cache.reset()
    layout = R.ViewLayout.of(batch)
    T = next(iter(batch["views"].values()))["src_rgb"].shape[1]
    ac = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and autocast
        else torch.autocast("cpu", enabled=False)
    )
    tt = lambda i: times[i] if times[i] is not None else float(i)
    batch, plan = model.text_plan(batch)
    model._text["plan"] = plan
    outs = {key: [[] for _ in range(g["src_rgb"].shape[0])] for key, g in batch["views"].items()}
    state = {key: dict(prev=None, store=None, t_anchor=None) for key in batch["views"]}
    try:
        for t in range(T):
            frame = R.to_float(R.select_frame(batch, t), device)
            t_now = tt(t)
            with ac:
                enc = model.encode(frame)
                for key, feat, grid in zip(enc["keys"], enc["src_features"], enc["shapes"]):
                    rows = list(range(frame["views"][key]["src_rgb"].shape[0]))
                    st = state[key]
                    prev = lambda j: (
                        [dict(z=st["prev"][1][j], role="prev", dt=t_now - st["prev"][0])] if st["prev"] else []
                    )
                    if not context:
                        img, _, tok = model._call_generator(
                            frame, enc, key, feat, grid, rows, [[] for _ in rows], eval_noise_rows=True
                        )
                    elif st["store"] is None or (anchor_every_s and t_now - st["t_anchor"] >= anchor_every_s):
                        _, _, a_tok = model._call_generator(
                            frame, enc, key, feat, grid, rows, [[] for _ in rows], eval_noise_rows=True
                        )
                        store = []
                        ctx = [[dict(z=a_tok[j], role="anchor", dt=0.0)] + prev(j) for j in rows]
                        img, _, tok = model._call_generator(
                            frame, enc, key, feat, grid, rows, ctx, eval_noise_rows=True, store=store
                        )
                        st["store"], st["t_anchor"] = (store[:1], t_now)
                    else:
                        img, _, tok = model._call_generator(
                            frame,
                            enc,
                            key,
                            feat,
                            grid,
                            rows,
                            [prev(j) for j in rows],
                            eval_noise_rows=True,
                            cached=st["store"],
                        )
                    for j in rows:
                        x = img[j].float().clamp(0, 1)
                        outs[key][j].append(x if keep_on_gpu else x.cpu())
                    st["prev"] = (t_now, tok)
            if on_frame is not None:
                on_frame(t)
    finally:
        model._text["plan"] = None
    result = {}
    for key, rs in outs.items():
        for j, vid in enumerate(layout.view_ids[key].tolist()):
            result[int(vid)] = torch.stack(rs[j])
    return result
