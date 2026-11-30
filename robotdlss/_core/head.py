from __future__ import annotations
import dataclasses
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PRETRAINED = ""


@dataclasses.dataclass
class FluxConfig:
    kind: str = "flux2_klein"
    path: str | None = f"{PRETRAINED}/flux2_klein_4b"
    empty_prompt: str | None = f"{PRETRAINED}/flux2_klein_4b/empty_prompt.pt"
    train: str = "lora"
    lora_rank: int = 64
    feat_dim: int = 2048
    feat_to: str = "both"
    source_tokens: bool = True
    x_in: str = "noise"
    steps: int = 1
    text_tokens: int = 512
    frozen_dtype: str = "bf16"
    checkpointing: bool | str = True
    checkpoint_above_views: int = 14
    checkpoint_above_tokens: int | None = None
    checkpoint_mem_gib: float | None = None
    flux_gib_per_token: float = 0.00277
    multiple: int = 16
    infill_inputs: bool = True
    feat_init_rel: float = 0.0
    block_adaln: bool = False
    adaln_rank: int = 256
    inst_dim: int = 0
    inst_to: str = "source"
    bind_dim: int = 0


def lora_targets(transformer: nn.Module) -> list:
    names = []
    for name, module in transformer.named_modules():
        if isinstance(module, nn.Linear) and "transformer_blocks." in name:
            names.append(name)
    return names


def tiny_transformer():
    from diffusers import Flux2Transformer2DModel

    return Flux2Transformer2DModel(
        patch_size=1,
        in_channels=128,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=24,
        timestep_guidance_channels=32,
        mlp_ratio=2.0,
        axes_dims_rope=(4, 4, 4, 4),
        guidance_embeds=False,
    )


def tiny_vae():
    from diffusers import AutoencoderKLFlux2

    return AutoencoderKLFlux2(
        block_out_channels=(8, 8, 16, 16), layers_per_block=1, latent_channels=32, norm_num_groups=4
    )


COND_KEY = "_robotdlss_cond"
COND2_KEY = "_robotdlss_cond_src"


def _add_offsets(mod: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    mod = mod if mod.ndim == 3 else mod[:, None]
    lead = mod.shape[1] if mod.shape[1] > 1 else 0
    if lead and lead != offsets.shape[1]:
        raise ValueError(f"per-token modulation of {lead} tokens, offsets of {offsets.shape[1]}")
    return mod + offsets.to(mod.dtype)


class CondDoubleBlock(nn.Module):
    def __init__(self, block: nn.Module, head: nn.Linear, head2: nn.Linear | None = None):
        super().__init__()
        self.block, self.head = (block, head)
        if head2 is not None:
            self.head2 = head2

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb_mod_img,
        temb_mod_txt,
        image_rotary_emb=None,
        joint_attention_kwargs=None,
    ):
        kwargs = dict(joint_attention_kwargs or {})
        cond = kwargs.pop(COND_KEY, None)
        cond2 = kwargs.pop(COND2_KEY, None)
        if cond is not None:
            temb_mod_img = _add_offsets(temb_mod_img, self.head(cond))
        if cond2 is not None and hasattr(self, "head2"):
            temb_mod_img = _add_offsets(temb_mod_img, self.head2(cond2))
        return self.block(
            hidden_states, encoder_hidden_states, temb_mod_img, temb_mod_txt, image_rotary_emb, kwargs or None
        )


class CondSingleBlock(nn.Module):
    def __init__(self, block: nn.Module, head: nn.Linear, head2: nn.Linear | None = None):
        super().__init__()
        self.block, self.head = (block, head)
        if head2 is not None:
            self.head2 = head2

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb_mod,
        image_rotary_emb=None,
        joint_attention_kwargs=None,
        split_hidden_states=False,
        text_seq_len=None,
    ):
        kwargs = dict(joint_attention_kwargs or {})
        cond = kwargs.pop(COND_KEY, None)
        cond2 = kwargs.pop(COND2_KEY, None)
        if not hasattr(self, "head2"):
            cond2 = None
        if cond is not None or cond2 is not None:
            offsets = 0.0
            if cond is not None:
                offsets = self.head(cond)
            if cond2 is not None:
                offsets = offsets + self.head2(cond2)
            total = hidden_states.shape[1] + (
                encoder_hidden_states.shape[1] if encoder_hidden_states is not None else 0
            )
            offsets = F.pad(offsets, (0, 0, total - offsets.shape[1], 0))
            temb_mod = _add_offsets(temb_mod, offsets)
        return self.block(
            hidden_states,
            encoder_hidden_states,
            temb_mod,
            image_rotary_emb,
            kwargs or None,
            split_hidden_states,
            text_seq_len,
        )


class InjectEmbedder(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.extra = None

    def forward(self, x):
        y = self.base(x)
        return y if self.extra is None else y + self.extra.to(y.dtype)


class FluxGenerator(nn.Module):
    def __init__(self, cfg: FluxConfig):
        super().__init__()
        from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel

        self.cfg = cfg
        if cfg.path:
            transformer = Flux2Transformer2DModel.from_pretrained(
                cfg.path, subfolder="transformer", torch_dtype=torch.float32
            )
            vae = AutoencoderKLFlux2.from_pretrained(cfg.path, subfolder="vae", torch_dtype=torch.float32)
        else:
            transformer, vae = (tiny_transformer(), tiny_vae())
            with torch.no_grad():
                vae.bn.running_mean.uniform_(-0.5, 0.5)
                vae.bn.running_var.uniform_(0.5, 2.0)
        inner = transformer.inner_dim
        transformer.requires_grad_(False)
        if cfg.train == "lora":
            from peft import LoraConfig, inject_adapter_in_model

            config = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_rank,
                init_lora_weights="gaussian",
                target_modules=lora_targets(transformer),
            )
            transformer = inject_adapter_in_model(config, transformer)
        else:
            raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
        transformer.x_embedder = InjectEmbedder(transformer.x_embedder)
        self.block_cond = None
        if cfg.block_adaln:
            self.block_cond = nn.ModuleDict(
                dict(
                    norm=nn.LayerNorm(cfg.feat_dim),
                    feat=nn.Linear(cfg.feat_dim, cfg.adaln_rank),
                    mask=nn.Linear(2, cfg.adaln_rank),
                )
            )
            heads = []
            if cfg.inst_dim > 0:
                self.src_cond = nn.ModuleDict(
                    dict(
                        inst_norm=nn.LayerNorm(cfg.inst_dim),
                        inst=nn.Linear(cfg.inst_dim, cfg.adaln_rank),
                        tok_norm=nn.LayerNorm(128),
                        tok=nn.Linear(128, cfg.adaln_rank),
                        mask=nn.Linear(2, cfg.adaln_rank),
                    )
                )
            for blocks, sets, kind in (
                (transformer.transformer_blocks, 6, CondDoubleBlock),
                (transformer.single_transformer_blocks, 3, CondSingleBlock),
            ):
                wrapped = []
                for block in blocks:
                    head = nn.Linear(cfg.adaln_rank, sets * inner)
                    nn.init.zeros_(head.weight)
                    nn.init.zeros_(head.bias)
                    heads.append(head)
                    head2 = None
                    if cfg.inst_dim > 0:
                        head2 = nn.Linear(cfg.adaln_rank, sets * inner)
                        nn.init.zeros_(head2.weight)
                        nn.init.zeros_(head2.bias)
                    wrapped.append(kind(block, head, head2))
                if blocks is transformer.transformer_blocks:
                    transformer.transformer_blocks = nn.ModuleList(wrapped)
                else:
                    transformer.single_transformer_blocks = nn.ModuleList(wrapped)
        vae.requires_grad_(False)
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[cfg.frozen_dtype]
        for module in (transformer, vae):
            for p in module.parameters():
                if not p.requires_grad:
                    p.data = p.data.to(dtype)
        if cfg.checkpointing:
            transformer.enable_gradient_checkpointing()
            vae.enable_gradient_checkpointing()
        self.transformer, self.vae = (transformer, vae)
        self.vae.eval()
        self.feat_target = self._zero_linear(cfg.feat_dim, inner) if cfg.feat_to in ("target", "both") else None
        self.feat_source = (
            self._zero_linear(cfg.feat_dim, inner) if cfg.feat_to in ("source", "both") and cfg.source_tokens else None
        )
        if cfg.inst_to not in ("source", "both", "none"):
            raise ValueError(f"generator.inst_to: source | both | none, not {cfg.inst_to!r}")
        if cfg.inst_dim > 0 and (not cfg.block_adaln):
            raise ValueError("generator.inst_dim needs block_adaln (the source branch is a second per-block AdaLN)")
        self.inst_target = nn.Linear(cfg.inst_dim, inner) if cfg.inst_dim > 0 and cfg.inst_to == "both" else None
        self.inst_source = (
            nn.Linear(cfg.inst_dim, inner)
            if cfg.inst_dim > 0 and cfg.inst_to in ("source", "both") and cfg.source_tokens
            else None
        )
        self.bind = None
        self._bind_extra = None
        if cfg.bind_dim > 0:
            self.bind = nn.Linear(cfg.bind_dim, inner, bias=False)
            nn.init.zeros_(self.bind.weight)
            transformer.context_embedder.register_forward_hook(self._add_bind)
        for layer in (self.inst_target, self.inst_source):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.mask_embed = self.aligned_embed = None
        if cfg.infill_inputs:
            self.mask_embed = nn.Conv2d(2, inner, 16, 16)
            self.aligned_embed = nn.Linear(128, inner)
            for layer in (self.mask_embed, self.aligned_embed):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        if self.feat_target is None and self.feat_source is None:
            raise ValueError("generator.feat_to: the features must reach some tokens")
        if cfg.feat_init_rel > 0:
            w = transformer.x_embedder.base.weight.detach().float()
            token_rms = float(w.pow(2).sum(1).mean().sqrt())
            std = cfg.feat_init_rel * token_rms / math.sqrt(cfg.feat_dim)
            for layer in (self.feat_target, self.feat_source):
                if layer is not None:
                    nn.init.normal_(layer[1].weight, std=std)
        if cfg.x_in not in ("noise", "source"):
            raise ValueError(f"generator.x_in: noise | source, not {cfg.x_in!r}")
        if cfg.empty_prompt:
            embeds = torch.load(cfg.empty_prompt, map_location="cpu")["prompt_embeds"].float()
        else:
            embeds = torch.zeros(1, cfg.text_tokens, transformer.config.joint_attention_dim)
        embeds = embeds[:, : cfg.text_tokens]
        self.register_buffer("prompt_embeds", embeds, persistent=False)
        self.latent_channels = vae.config.latent_channels
        from diffusers import FlowMatchEulerDiscreteScheduler

        self.scheduler = (
            FlowMatchEulerDiscreteScheduler.from_pretrained(cfg.path, subfolder="scheduler")
            if cfg.path
            else FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type="exponential")
        )

    def sigmas(self, steps: int, n_tokens: int) -> list:
        import numpy as np
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

        self.scheduler.set_timesteps(
            sigmas=np.linspace(1.0, 1.0 / steps, steps), mu=compute_empirical_mu(n_tokens, steps), device="cpu"
        )
        return [float(x) for x in self.scheduler.sigmas]

    @staticmethod
    def _zero_linear(d_in, d_out):
        layer = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_out))
        nn.init.zeros_(layer[1].weight)
        nn.init.zeros_(layer[1].bias)
        return layer

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        return self

    def _bn(self, like):
        bn = self.vae.bn
        mean = bn.running_mean.view(1, -1, 1, 1).to(like.device, torch.float32)
        std = torch.sqrt(bn.running_var.view(1, -1, 1, 1).float() + self.vae.config.batch_norm_eps).to(like.device)
        return (mean, std)

    def encode(self, pixels):
        with torch.no_grad():
            z = self.vae.encode(pixels.to(self.vae.dtype)).latent_dist.mode().float()
            n, c, h, w = z.shape
            z = z.view(n, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(n, c * 4, h // 2, w // 2)
            mean, std = self._bn(z)
            return (z - mean) / std

    def decode(self, z):
        mean, std = self._bn(z)
        z = z * std + mean
        n, c, h, w = z.shape
        z = z.reshape(n, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(n, c // 4, h * 2, w * 2)
        return self.vae.decode(z.to(self.vae.dtype), return_dict=False)[0].float()

    @staticmethod
    def ids(t: int, h: int, w: int, device):
        y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        return torch.stack([torch.full_like(y, t), y, x, torch.zeros_like(y)], -1).reshape(h * w, 4)

    def _add_bind(self, module, inputs, output):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")

    def forward(
        self,
        src_rgb,
        feat,
        grid,
        steps: int | None = None,
        noise=None,
        infill=None,
        aligned=None,
        aligned_valid=None,
        inst=None,
        prompt=None,
        bind=None,
    ):
        raise NotImplementedError("this code path is not part of the RobotDLSS inference release")
