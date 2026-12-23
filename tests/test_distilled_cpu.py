"""CPU checks of the distilled models (no weights needed: a tiny random model):  pytest tests/test_distilled_cpu.py"""
import json

import numpy as np
import pytest
import torch

from robotdlss import RobotDLSS, View, load_clip, render_size
from robotdlss import hub
from robotdlss._core import batching as R
from robotdlss._core import inputs as RI
from robotdlss._core import memory as FM
from robotdlss._core.distilled import DistilledConfig, DistilledNet, load
from robotdlss._core.distilled import bank as GB
from robotdlss._core.distilled import frame as FP

from test_cpu import _clip


def _config(variant="distilled-100", source="channels", refiner=True, memory=True) -> dict:
    model = dict(dim=64, depth=2, heads=4, mlp_ratio=4.0, qk_norm=True, registers=2, backbone="conv", backbone_lora=0,
                 patch=16, sidecar_channels=4, gbuffer_stem=4, class_embedding=5, missing_rgb=True, match_labels=16,
                 rope_base=100.0, decoder_layers={"__tuple__": []}, skip_channels=8, decoder_features=32)
    trunk = dict(summarizer_layers=1, summarizer_registers=4, pixel_injection=True, film=True, output="direct",
                 backbone_train="full", ray_scales=2, ray_directions=2, ray_spectrum="complex", ray_evidence="spectrum",
                 offset_network_range=4.0, instance_cnn=64, instance_cnn_width=8, instance_cnn_classes=6,
                 instance_score=8.0, ray_ignore_gate_cnn=True, instance_skip_gate=True, instance_decode_cls=0.1,
                 instance_decode_aff=0.1, ray_offcentre=True, ray_offcentre_depths=4, ray_offcentre_range=[0.3, 8.0],
                 block_style="gated", film_modules=True)
    nl = 2
    flux = dict(dim=64, heads=2, head_dim=16, double=1, single=1, mlp=32, text="const", n_text=4, source=source,
                source_scale=0.0, o_bias=[True] * nl, ff_bias=[True], cond_dim=8, feat_dim=64, latent=128,
                rope_theta=2000, rope_axes=[4, 4, 4, 4], context_freqs=8)
    mem = dict(enabled=True, pool=2, capacity=4, store_every_s=0.2, move_deg=10.0, move_m=0.25, min_gap_s=0.05,
               evict="thin", queries=[2, 3], width=16, heads=2, layers=1, mlp_ratio=2.0, self_attn=True, role_t=50,
               beta_init=0.0, recurrent=False)
    parts = dict(encoder=dict(widths=[8, 8, 16, 16], depths=[1, 1, 1, 1], attn_heads=2, skip_ch=8),
                 decoder=dict(block_out_channels=[8, 8, 16, 16], layers_per_block=1, norm_num_groups=4),
                 refiner=dict(widths=[4, 8, 8], blocks=1) if refiner else None)
    return {"format": "robotdlss-distilled-v1", "variant": variant, "inner_scale": 0.5, "prev_every": 2,
            "memory": memory, "model": model, "trunk": trunk,
            "trunk_keep": dict(backbone_layers=0, blocks=2, block_mlp=48, group_refs=True), "flux": flux,
            "memory_reader": mem, "parts": parts, "info": {"training_steps": 0, "note": "random test model"}}


def _model_dir(tmp_path, **kw):
    """A random distilled model written as a Hub-style repository: <root>/<variant>/config.json + model.safetensors."""
    from safetensors.torch import save_file

    doc = _config(**kw)
    torch.manual_seed(0)
    net = DistilledNet(DistilledConfig.from_doc(doc))
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        for name in ("mod_img1", "mod_single1", "mod_img0", "mod_single0", "out_scale1", "out_shift1"):
            getattr(net.generator, name).normal_(0, 0.05)
        net.generator.ctx_alpha.fill_(0.5)
        net.generator.mem_beta.fill_(0.5)
    root = tmp_path / "repo"
    d = root / doc["variant"]
    d.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps(doc))
    return root, d


def _posed_clip(tmp_path, T=5):
    """test_cpu's clip with a moving camera pose per frame and per-frame depth variation."""
    from robotdlss import save_clip

    d = _clip(tmp_path)
    c = load_clip(str(d))
    v = c.views[0]
    c2w = np.repeat(np.eye(4)[None], T, 0)
    c2w[:, 0, 3] = np.linspace(0, 0.3, T)
    rng = np.random.RandomState(1)
    rgb = np.concatenate([v.rgb, rng.randint(0, 255, (T - len(v.rgb),) + v.rgb.shape[1:], np.uint8)])
    depth = np.concatenate([v.depth] * 3)[:T] * np.linspace(1.0, 1.2, T)[:, None, None]
    ids = np.concatenate([v.ids] * 3)[:T]
    view = View(rgb=rgb, depth=depth.astype(np.float32), ids=ids, focal=140.0, cam_to_world=c2w, static=False,
                name="front")
    d2 = tmp_path / "posed"
    save_clip(str(d2), [view], fps=10, convention="opencv", refs_from=str(d / "refs"))
    return d2


def test_config_roundtrip(tmp_path):
    root, d = _model_dir(tmp_path)
    net = load(str(d), device="cpu")
    assert DistilledConfig.from_doc(net.config.to_doc()) == net.config
    with pytest.raises(ValueError):
        DistilledConfig.from_doc(dict(_config(), format="robotdlss-model-v2"))


def test_resolve_local_layouts(tmp_path):
    root, d = _model_dir(tmp_path)
    assert hub.resolve_distilled(str(root), "distilled-100") == str(d)       # repository copy with subfolders
    assert hub.resolve_distilled(str(d), "distilled-100") == str(d)          # the variant folder itself
    with pytest.raises(FileNotFoundError):
        hub.resolve_distilled(str(root), "distilled-30")
    with pytest.raises(ValueError):
        hub.resolve_distilled(str(root), "distilled-7")


def test_render_size():
    assert render_size(512, 896, 256) == (256, 448)
    assert render_size(896, 512, 256) == (448, 256)
    assert render_size(480, 640, 256) == (256, 336)


@pytest.mark.parametrize("source", ["channels", "tokens", "tokens+channels"])
def test_render_shapes_and_determinism(tmp_path, source):
    root, _ = _model_dir(tmp_path, source=source)
    clip = _posed_clip(tmp_path)
    model = RobotDLSS.from_pretrained(str(root), device="cpu", speed="reference", variant="distilled-100", log=lambda *a: None)
    res, info = model.render_clip(str(clip), short_side=64)
    out = res["front"]
    assert out.shape == (5, 64, 112, 3) and out.dtype == np.uint8 and 0 < out.std()
    assert info["variant"] == "distilled-100" and info["buckets"] == [[64, 112]] and info["frames"] == 5
    assert info["memory"]["used"] and info["memory"]["cameras"]["front"]["entries"] >= 1
    res2, _ = model.render_clip(str(clip), short_side=64)
    assert np.array_equal(out, res2["front"])                                # a new clip resets every state


def test_stream_equals_render(tmp_path):
    root, _ = _model_dir(tmp_path)
    clip = _posed_clip(tmp_path)
    model = RobotDLSS.from_pretrained(str(root), device="cpu", speed="reference", variant="distilled-100", log=lambda *a: None)
    c = load_clip(str(clip))
    res = model.render(c.views, c.references, times=c.times, convention=c.convention, short_side=64)
    v = c.views[0]
    s = model.open_stream(c.references, focal=v.focal, static=v.static, name="front", convention=c.convention,
                          short_side=64)
    frames = [s.step(v.rgb[t], v.depth[t], v.ids[t], v.cam_to_world[t], time=float(c.times[t])) for t in range(len(v.rgb))]
    assert s.size == (64, 112) and len(s.memory_times()) >= 1
    assert np.array_equal(np.stack(frames), res["front"])
    s2 = model.open_stream(c.references, focal=v.focal, name="front", convention=c.convention, short_side=64)
    with pytest.raises(RuntimeError):
        s.step(v.rgb[0], v.depth[0], v.ids[0], v.cam_to_world[0])         # one stream per model at a time
    with pytest.raises(ValueError):
        s2.step(v.rgb[0], None, v.ids[0], v.cam_to_world[0])              # depth is required


def test_no_memory_no_context_differ(tmp_path):
    root, _ = _model_dir(tmp_path)
    clip = _posed_clip(tmp_path)
    model = RobotDLSS.from_pretrained(str(root), device="cpu", speed="reference", variant="distilled-100", log=lambda *a: None)
    a = model.render_clip(str(clip), short_side=64)[0]["front"]
    b, info = model.render_clip(str(clip), short_side=64, memory=False)
    c = model.render_clip(str(clip), short_side=64, temporal=False)[0]["front"]
    assert not info["memory"]["used"]
    assert np.array_equal(a[0], b["front"][0])                               # frame 0 never reads the memory
    assert not np.array_equal(a, b["front"]) and not np.array_equal(a, c)
    with pytest.raises(ValueError):
        model.render_clip(str(clip), short_side=64, reanchor_every_s=1.0)


def test_frame_prep_matches_build_batch(tmp_path):
    clip = _posed_clip(tmp_path)
    c = load_clip(str(clip))
    v = c.views[0]
    from robotdlss.api import _fit, _to_opengl

    rgb, depth, ids, focal = _fit(v.rgb, v.depth, v.ids, v.focal, (64, 112))
    c2w = _to_opengl(v.cam_to_world, len(v.rgb), c.convention)
    v0 = RI.view(rgb[:1], depth=depth[:1], normal=None, iid=ids[:1], focal=focal, c2w=c2w[:1], times=c.times[:1],
                 static=False, camera=True)
    v0["name"] = "front"
    batch, _, _ = RI.build_batch([v0], c.references, short_side=64, convention=c.convention)
    tmpl = next(iter(FP.batch_at(R.to_float(batch), 0.5)["views"].values()))
    prep = FP.FramePrep((64, 112), FP.inner_hw(64, 112, 0.5), focal, c2w[0], torch.device("cpu"))
    g = prep(torch.from_numpy(rgb[0]).permute(2, 0, 1), torch.from_numpy(depth[0]), torch.from_numpy(ids[0]),
             torch.from_numpy(c2w[0]).float())
    tol = dict(src_rgb=1e-5, src_depth=1e-6, src_normal=1e-3, src_plucker=1e-4, cam_K=1e-4, cam_c2w=1e-5)
    for k in ("src_rgb", "src_depth", "src_depth_valid", "src_normal", "src_normal_valid", "src_iid", "src_plucker",
              "cam_K", "cam_c2w"):
        err = float((g[k].float() - tmpl[k].float()).abs().max())
        assert err <= tol.get(k, 0.0), (k, err)


def test_gpu_bank_matches_memory_bank():
    cfg = FM.FluxMemoryConfig(enabled=True, pool=2, capacity=4, store_every_s=0.3, min_gap_s=0.1, move_deg=10.0,
                              move_m=0.25, queries=(2, 3), width=16, heads=2, layers=1)
    grid = (5, 6)
    g = torch.Generator().manual_seed(0)
    ref, gb = FM.MemoryBank(cfg), GB.GpuBank(cfg, grid, 8, torch.device("cpu"))
    reader = FM.MemoryReader(cfg, 32, 1.0, 8)
    t = 0.0
    for i in range(40):
        t += float(torch.rand(1, generator=g)) * 0.15 + 0.02
        ang = 0.05 * i
        pose = torch.tensor([[np.cos(ang), 0, np.sin(ang), 0.02 * i], [0, 1, 0, 0], [-np.sin(ang), 0, np.cos(ang), 0],
                             [0, 0, 0, 1]], dtype=torch.float32)
        p = pose if i % 7 else None
        tok = torch.randn(1, grid[0] * grid[1], 8, generator=g)
        tn = torch.tensor(t, dtype=torch.float64)
        m_ref, m_gpu = ref.read(t, p), gb.read(tn, p)
        if m_ref is not None:
            col = reader.collate([m_ref], torch.device("cpu"), grid)
            k = int(col["mask"].sum())
            assert int(m_gpu["mask"].sum()) == k
            for a, b in ((col["z"], m_gpu["z"]), (col["pos"], m_gpu["pos"]), (col["feat"], m_gpu["feat"])):
                assert float((a[0, :k] - b[0, :k]).abs().max()) < 1e-4
        assert (ref.offer(tok[0], grid, t, p) is not None) == bool(gb.offer(tok, tn, p))
        assert [round(e["t"], 9) for e in ref.entries] == [round(x, 9) for x in gb.t[:int(gb.n)].tolist()]
    assert ref.counts["evicted"] > 0


def test_aligned_photo_with_cropped_input(tmp_path):
    """A camera_of photo has the camera's own aspect; the output bucket has another one (the input is centre-cropped):
    the references are still prepared from the uncropped first frame, as the full model does."""
    import cv2
    from robotdlss import save_clip

    root, _ = _model_dir(tmp_path)
    rng = np.random.RandomState(2)
    T, H, W = 4, 96, 150
    ids = np.zeros((T, H, W), np.uint8)
    ids[:, 30:60, 40:80] = 10
    view = View(rgb=rng.randint(0, 255, (T, H, W, 3), np.uint8), depth=np.full((T, H, W), 1.5, np.float32), ids=ids,
                focal=140.0, cam_to_world=np.eye(4), static=True, name="front")
    refs = tmp_path / "refs"
    refs.mkdir()
    cv2.imwrite(str(refs / "front.png"), rng.randint(0, 255, (H, W, 3), np.uint8))
    (refs / "refs.json").write_text(json.dumps({"refs": [dict(file="front.png", kind="frame", camera_of="front")]}))
    d = tmp_path / "clip_crop"
    save_clip(str(d), [view], fps=10, convention="opencv", refs_from=str(refs))
    model = RobotDLSS.from_pretrained(str(root), device="cpu", speed="reference", variant="distilled-100", log=lambda *a: None)
    res, info = model.render_clip(str(d), short_side=64)
    assert render_size(H, W, 64) == (64, 96) and res["front"].shape == (T, 64, 96, 3)
    assert info["aligned"] == ["front.png"]
    c = load_clip(str(d))
    s = model.open_stream(c.references, focal=140.0, static=True, name="front", short_side=64)
    frames = [s.step(c.views[0].rgb[t], c.views[0].depth[t], c.views[0].ids[t], np.eye(4), time=float(c.times[t]))
              for t in range(T)]
    assert s.info["aligned"] == ["front.png"] and np.array_equal(np.stack(frames), res["front"])
