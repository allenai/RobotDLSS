from __future__ import annotations
import dataclasses
import torch
from . import fast as FA
from . import fast_head as FGEN
from . import fast_head_memory as FHM
from . import stream_memory as SM

FastOptions = FA.FastOptions


class FastRenderer(FA.FastPath):
    def __init__(self, model, opts: FastOptions | None = None, log=print, banks: str = "fast"):
        o = opts or FastOptions()
        if o.flux_backend != "torch":
            raise NotImplementedError("long-term fast path: FLUX through torch")
        super().__init__(model, dataclasses.replace(o, flux=False), log=log)
        self.opts, self.banks = (o, banks)
        if o.flux:
            self.fgen = FHM.install(
                model,
                FGEN.FastConfig(
                    graphs=o.graphs,
                    merge_lora=o.merge_lora,
                    cast_bf16=o.cast_bf16 and torch.cuda.is_available(),
                    compile=o.compile_flux,
                    fp8=o.fp8,
                ),
            )
        mem = getattr(model.generator, "mem_reader", None) is not None
        log(
            f"[fast] generator {(type(self.fgen).__name__ if self.fgen is not None else 'reference')}, FLUX memory {('on' if mem else 'off')}, banks {banks}"
        )

    def uninstall(self):
        fgen, self.fgen = (self.fgen, None)
        super().uninstall()
        if fgen is not None:
            FHM.uninstall(self.model, fgen)

    @torch.no_grad()
    def render(
        self,
        batch,
        times,
        mode: str = "R+A",
        device=None,
        on_frame=None,
        anchor_every_s=None,
        keep_on_gpu: bool = False,
        flux_memory: bool = True,
        banks: str | None = None,
        banks_out: dict | None = None,
        host_uint8: bool = False,
        chunk: int = 64,
    ) -> dict:
        device = device or torch.device("cuda")
        self.reset()
        T = next(iter(batch["views"].values()))["src_rgb"].shape[1]
        frame_at = None
        if self.opts.gpu_clip and chunk and (T > chunk):
            b, frame_at = (batch, ChunkedFrames(batch, device, int(chunk)))
        else:
            b = self.prepare(batch, device)
        try:
            return SM.stream(
                self.model,
                b,
                times,
                device,
                context=mode == "R+A",
                anchor_every_s=anchor_every_s,
                on_frame=on_frame,
                keep_on_gpu=keep_on_gpu,
                flux_memory=flux_memory,
                banks=banks or self.banks,
                banks_out=banks_out,
                host_uint8=host_uint8,
                frame_at=frame_at,
            )
        finally:
            del b, frame_at
            self.release()

    def release(self) -> None:
        for g in (getattr(self.fused, "graph", None), self.enc_graph):
            for entry in g.graphs.values() if g is not None else ():
                entry[3][:] = [None] * len(entry[3])
        f = self.fgen
        for name in ("run_current", "run_group", "run_decode", "run_encode", "run_current_mem", "run_mem_group"):
            g = getattr(f, name, None) if f is not None else None
            if isinstance(g, FGEN.Graphed):
                for entry in g.graphs.values():
                    entry[3][:] = [None] * len(entry[3])
        self.reset()

    def stats(self) -> dict:
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")


class ChunkedFrames:
    def __init__(self, batch: dict, device, chunk: int):
        from . import batching as R

        self.R, self.batch, self.device, self.chunk = (R, batch, device, chunk)
        self.base = R.to_float({k: v for k, v in batch.items() if k != "views"}, device)
        self.c0, self.sub = (None, None)

    def __call__(self, t: int) -> dict:
        R = self.R
        c0 = t // self.chunk * self.chunk
        if c0 != self.c0:
            c1 = c0 + self.chunk
            views = {
                k: {n: x[:, c0:c1] if n in R.PER_FRAME else x for n, x in g.items()}
                for k, g in self.batch["views"].items()
            }
            refs = {
                k: {n: x[:, c0:c1] if n == "view_map" else x for n, x in g.items()}
                for k, g in self.base.get("refs", {}).items()
            }
            self.sub = {**self.base, "refs": refs, "views": R.to_float({"views": views}, self.device)["views"]}
            self.c0 = c0
        return R.select_frame(self.sub, t - c0)
