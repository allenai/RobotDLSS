"""Optional accelerations of a distilled model: FP8 linear layers and TensorRT engines for the convolutional parts.

FP8 (Ada / Hopper / Blackwell, compute capability 8.9 and newer): the rendering head's block linears run as e4m3 GEMMs
through ``torch._scaled_mm``.  Weights are stored in float8 with one scale per tensor; activations are scaled per
tensor on the fly (dynamic, no calibration, no host synchronization, so the layer can sit inside the CUDA graph).
AdaLN heads, embedders and the memory reader stay in bf16.

TensorRT (optional dependency ``tensorrt``): the encoder, the decoder and the upsampler are exported to ONNX and built
as FP16 engines with their normalization layers kept in FP32.  An engine is built once per GPU model, TensorRT
version, input shape and weights, and cached on disk (``ROBOTDLSS_CACHE``, default ``~/.cache/robotdlss``).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time

import torch
import torch.nn as nn

E4M3_MAX = 448.0


# ================================================================================================ FP8
def fp8_supported(device) -> bool:
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 9) and hasattr(torch, "_scaled_mm")


class FP8Linear(nn.Module):
    def __init__(self, lin: nn.Linear, fast_accum: bool = True):
        super().__init__()
        w = lin.weight.detach().float()
        scale = w.abs().amax().clamp_min(1e-12) / E4M3_MAX
        self.register_buffer("sw", scale.reshape(()).contiguous())
        self.register_buffer("wq", (w / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).contiguous())
        self.fast_accum = bool(fast_accum)
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().to(torch.bfloat16), requires_grad=False)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    @property
    def weight(self):                      # (dtype queries only: callers cast their input to weight.dtype)
        return self.bias if self.bias is not None else torch.empty(0, dtype=torch.bfloat16, device=self.wq.device)

    def forward(self, x):
        shp = x.shape
        xf = x.reshape(-1, shp[-1]).float()
        sa = (xf.abs().amax().clamp_min(1e-12) / E4M3_MAX).reshape(())
        xq = (xf / sa).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(xq, self.wq.t(), scale_a=sa, scale_b=self.sw, out_dtype=torch.bfloat16,
                             use_fast_accum=self.fast_accum)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shp[:-1], self.out_features)


def _swap(parent: nn.Module, min_dim: int, fast: bool, skip=()) -> int:
    n = 0
    for name, child in list(parent.named_children()):
        if name in skip:
            continue
        if isinstance(child, nn.Linear):
            if child.in_features % 16 == 0 and child.out_features % 16 == 0 and min(child.in_features,
                                                                                    child.out_features) >= min_dim:
                setattr(parent, name, FP8Linear(child, fast).to(child.weight.device))
                n += 1
        else:
            n += _swap(child, min_dim, fast)
    return n


def install_fp8(gen, min_dim: int = 512, fast_accum: bool = True) -> int:
    """Every eligible linear of the rendering head's blocks -> FP8Linear (in place).  Returns the number swapped."""
    dev = next(gen.parameters()).device
    if not fp8_supported(dev):
        raise RuntimeError("FP8 needs an NVIDIA GPU of compute capability 8.9 or newer (Ada, Hopper, Blackwell)")
    return sum(_swap(blk, min_dim, fast_accum, skip=("head",)) for blk in list(gen.dbl) + list(gen.sgl))


# ================================================================================================ TensorRT
def tensorrt_available() -> bool:
    """TensorRT 10 (the tested 10.13 line; TensorRT 11 dropped the FP16 builder flag this build uses) and a GPU."""
    try:
        import tensorrt as trt
    except Exception:  # noqa: BLE001
        return False
    return torch.cuda.is_available() and hasattr(trt.BuilderFlag, "FP16") and trt.__version__.split(".")[0] == "10"


def cache_dir() -> str:
    return os.environ.get("ROBOTDLSS_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "robotdlss"))


_LOGGER = None


def _trt():
    import tensorrt as trt

    global _LOGGER
    if _LOGGER is None:
        _LOGGER = trt.Logger(trt.Logger.WARNING)
    return trt


def _export_onnx(module: nn.Module, shapes: list, path: str) -> None:
    m = module.float().eval()
    dev = next(m.parameters()).device
    args = tuple(torch.randn(*s, device=dev) for s in shapes)
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(m, args, buf, dynamo=False, opset_version=17, input_names=[f"in{i}" for i in range(len(shapes))],
                          output_names=["out"], do_constant_folding=True)
    with open(path + ".tmp", "wb") as fh:
        fh.write(buf.getvalue())
    os.replace(path + ".tmp", path)


_NORM_HINTS = ("norm", "Norm", "Reduce", "InstanceNormalization", "Sqrt", "Pow", "Div")


def _build_engine(onnx_path: str, engine_path: str, workspace_gib: float = 4.0) -> dict:
    trt = _trt()
    builder = trt.Builder(_LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, _LOGGER)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError(f"TensorRT ONNX parse failed: {[str(parser.get_error(i)) for i in range(parser.num_errors)][:4]}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * 2**30))
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    floating = (trt.float32, trt.float16)
    skip = {trt.LayerType.SHAPE, trt.LayerType.CONSTANT, trt.LayerType.GATHER, trt.LayerType.SHUFFLE,
            trt.LayerType.SLICE, trt.LayerType.CONCATENATION, trt.LayerType.IDENTITY}
    kept32 = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.type in skip:
            continue
        if not (layer.type in (trt.LayerType.NORMALIZATION, trt.LayerType.REDUCE)
                or any(h in layer.name for h in _NORM_HINTS)):
            continue
        outs = [layer.get_output(j) for j in range(layer.num_outputs)]
        if not outs or any(o.dtype not in floating for o in outs):
            continue
        layer.precision = trt.float32
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.float32)
        kept32 += 1
    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")
    with open(engine_path + ".tmp", "wb") as fh:
        fh.write(bytes(plan))
    os.replace(engine_path + ".tmp", engine_path)
    return dict(build_s=round(time.time() - t0, 1), layers=network.num_layers, kept_fp32=kept32, trt=trt.__version__)


class TRTPart(nn.Module):
    """A TensorRT engine with static input / output buffers bound once.  ``forward`` copies the inputs in and
    enqueues on the current stream (capturable in a CUDA graph after the first call); the output buffer is reused."""

    def __init__(self, engine_path: str, device="cuda", info: dict | None = None):
        super().__init__()
        trt = _trt()
        with open(engine_path, "rb") as fh:
            self.engine = trt.Runtime(_LOGGER).deserialize_cuda_engine(fh.read())
        self.ctx = self.engine.create_execution_context()
        self.info = dict(info or {}, engine=engine_path)
        dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.bfloat16: torch.bfloat16}
        self.inputs, self.out = [], None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            t = torch.empty(tuple(self.engine.get_tensor_shape(name)), dtype=dt[self.engine.get_tensor_dtype(name)],
                            device=device)
            self.ctx.set_tensor_address(name, t.data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(t)
            else:
                self.out = t

    def forward(self, *xs):
        for buf, x in zip(self.inputs, xs):
            buf.copy_(x)
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT enqueue failed")
        return self.out


def trt_part(module: nn.Module, name: str, shapes: list, device="cuda", log=print) -> TRTPart:
    """The FP16 engine of ``module`` at these input shapes on this GPU (built once, then loaded from the cache)."""
    trt = _trt()
    gpu = torch.cuda.get_device_name(torch.device(device)).replace(" ", "_")
    sd = module.state_dict()
    h = hashlib.sha1()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().float().cpu().numpy().tobytes())
    key = f"{name}_{'x'.join('-'.join(map(str, s)) for s in shapes)}_fp16_{h.hexdigest()[:12]}"
    d = os.path.join(cache_dir(), "tensorrt", gpu, f"trt{trt.__version__}")
    os.makedirs(d, exist_ok=True)
    eng, meta = os.path.join(d, key + ".plan"), os.path.join(d, key + ".json")
    info = {}
    if not os.path.exists(eng):
        import copy

        onnx_path = os.path.join(d, key + ".onnx")
        t0 = time.time()
        _export_onnx(copy.deepcopy(module), shapes, onnx_path)
        info = dict(export_s=round(time.time() - t0, 1), **_build_engine(onnx_path, eng))
        with open(meta, "w") as fh:
            json.dump(info, fh, indent=1)
        os.remove(onnx_path)
        log(f"[robotdlss] built a TensorRT engine for the {name} ({shapes[0][-2]} x {shapes[0][-1]}) in "
            f"{info['export_s'] + info['build_s']:.0f} s; cached in {d}")
    elif os.path.exists(meta):
        with open(meta) as fh:
            info = json.load(fh)
    return TRTPart(eng, device, info)
