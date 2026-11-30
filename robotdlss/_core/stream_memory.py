from __future__ import annotations
import torch


@torch.no_grad()
def stream(
    model,
    batch: dict,
    times: list,
    device,
    context: bool = True,
    anchor_every_s: float | None = None,
    on_frame=None,
    cache=None,
    autocast: bool = True,
    keep_on_gpu: bool = False,
    flux_memory: bool = True,
    banks: str = "reference",
    banks_out: dict | None = None,
    host_uint8: bool = False,
    frame_at=None,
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
    reader = getattr(model.generator, "mem_reader", None) if context and flux_memory else None
    fast_banks = None
    if reader is not None:
        if banks == "fast":
            from . import fast_banks as FM_

            fast_banks = {key: FM_.FastBanks(reader, g, device) for key, g in batch["views"].items()}
            if banks_out is not None:
                banks_out.update(fast_banks)
        else:
            for key, g in batch["views"].items():
                state[key]["banks"] = [reader.new_bank() for _ in range(g["src_rgb"].shape[0])]
            if banks_out is not None:
                banks_out.update({key: st["banks"] for key, st in state.items()})
    try:
        for t in range(T):
            frame = frame_at(t) if frame_at is not None else R.to_float(R.select_frame(batch, t), device)
            t_now = tt(t)
            with ac:
                enc = model.encode(frame)
                for key, feat, grid in zip(enc["keys"], enc["src_features"], enc["shapes"]):
                    rows = list(range(frame["views"][key]["src_rgb"].shape[0]))
                    st = state[key]
                    prev = lambda j: (
                        [dict(z=st["prev"][1][j], role="prev", dt=t_now - st["prev"][0])] if st["prev"] else []
                    )
                    mk, poses = ({}, None)
                    if fast_banks is not None:
                        coll = fast_banks[key].read(t, t_now)
                        if coll is not None:
                            mk = {
                                "memory": [dict(_fast=coll, _banks=fast_banks[key], _t=(t, t_now))]
                                + [dict(_row=j) for j in rows[1:]]
                            }
                    elif reader is not None:
                        poses = [reader.camera_of(frame["views"][key], j) for j in rows]
                        reads = [st["banks"][j].read(t_now, poses[j]) for j in rows]
                        mk = {"memory": reads} if any((r is not None for r in reads)) else {}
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
                            frame, enc, key, feat, grid, rows, ctx, eval_noise_rows=True, store=store, **mk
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
                            **mk,
                        )
                    for j in rows:
                        x = img[j].float().clamp(0, 1)
                        if host_uint8:
                            q = x.mul(255).add(0.5).floor().to(torch.uint8)
                            hq = torch.empty(q.shape, dtype=torch.uint8, pin_memory=q.is_cuda)
                            outs[key][j].append(hq.copy_(q, non_blocking=True))
                            continue
                        outs[key][j].append(x if keep_on_gpu else x.cpu())
                    st["prev"] = (t_now, tok)
                    if fast_banks is not None:
                        fast_banks[key].offer(t, t_now, tok)
                    elif reader is not None:
                        vgrid = reader.grid_of_view(frame["views"][key])
                        for j in rows:
                            st["banks"][j].offer(tok[j], vgrid, t_now, poses[j])
            if on_frame is not None:
                on_frame(t)
    finally:
        model._text["plan"] = None
    if host_uint8 and device.type == "cuda":
        torch.cuda.synchronize(device)
    result = {}
    for key, rs in outs.items():
        for j, vid in enumerate(layout.view_ids[key].tolist()):
            result[int(vid)] = torch.stack(rs[j])
    return result
