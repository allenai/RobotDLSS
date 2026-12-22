"""The small networks of a distilled model around its rendering head.

All of them speak the full model's latent convention: the FLUX.2 VAE latent (32 channels, stride 8), patchified 2 x 2
to 128 channels at stride 16 and normalized with the VAE's batch-norm statistics.

  Encoder    RGB in [-1, 1] (N, 3, H, W), H and W multiples of 16 -> normalized latent (N, 128, H/16, W/16); replaces
             the VAE encoder for the simulated frame and the aligned reference photo
  Decoder    normalized latent -> RGB in [-1, 1] (N, 3, 16h, 16w): the FLUX.2 VAE decoder architecture at a reduced
             width, behind the same un-normalize / un-patchify steps
  Upsampler  the decoded picture at the internal resolution -> the output resolution: bicubic, then a small U-Net
             adds a correction, guided by the simulated frame at the output size and its high-pass (a learned
             per-pixel gate decides how much of the simulator's edges to let in)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_CH = 32
TOKEN_CH = 128


def unpatchify(z: torch.Tensor) -> torch.Tensor:
    n, c, h, w = z.shape
    return z.reshape(n, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(n, c // 4, h * 2, w * 2)


# ================================================================================================ encoder
class _Res(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.silu(self.conv1(F.silu(x))))


class _GlobalAttn(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(1, ch, eps=1e-6)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.out = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(n, 3, self.heads, c // self.heads, h * w).unbind(1)
        o = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.out(o.transpose(-1, -2).reshape(n, c, h, w))


class Encoder(nn.Module):
    """Convolutional stages at strides 2 / 4 / 8 / 16, one global attention at stride 16, a stride-8 skip."""

    def __init__(self, widths=(32, 64, 128, 256), depths=(1, 2, 2, 4), attn_heads: int = 4, skip_ch: int = 32):
        super().__init__()
        c0, c1, c2, c3 = widths
        self.stem = nn.Conv2d(3, c0, 3, stride=2, padding=1)
        self.stage1 = nn.Sequential(*[_Res(c0) for _ in range(depths[0])])
        self.down1 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)
        self.stage2 = nn.Sequential(*[_Res(c1) for _ in range(depths[1])])
        self.down2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.stage3 = nn.Sequential(*[_Res(c2) for _ in range(depths[2])])
        self.down3 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.stage4 = nn.Sequential(*[_Res(c3) for _ in range(depths[3])])
        self.attn = _GlobalAttn(c3, attn_heads) if attn_heads else None
        self.skip = nn.Conv2d(c2, skip_ch, 3, padding=1)
        self.head1 = nn.Conv2d(c3 + 4 * skip_ch, c3, 1)
        self.head2 = nn.Conv2d(c3, TOKEN_CH, 3, padding=1)

    def forward(self, x):
        h = self.stage1(F.silu(self.stem(x)))
        h = self.stage2(self.down1(h))
        h8 = self.stage3(self.down2(h))
        h = self.stage4(self.down3(h8))
        if self.attn is not None:
            h = self.attn(h)
        s = F.pixel_unshuffle(F.silu(self.skip(F.silu(h8))), 2)
        h = self.head1(torch.cat([F.silu(h), s], 1))
        return self.head2(F.silu(h))


# ================================================================================================ decoder
class Decoder(nn.Module):
    def __init__(self, block_out_channels, layers_per_block, norm_num_groups):
        super().__init__()
        from diffusers.models.autoencoders.vae import Decoder as VaeDecoder

        self.register_buffer("mean", torch.zeros(1, TOKEN_CH, 1, 1))
        self.register_buffer("std", torch.ones(1, TOKEN_CH, 1, 1))
        self.post_quant_conv = nn.Conv2d(LATENT_CH, LATENT_CH, 1)
        self.decoder = VaeDecoder(in_channels=LATENT_CH, out_channels=3, up_block_types=("UpDecoderBlock2D",) * 4,
                                  block_out_channels=tuple(block_out_channels), layers_per_block=int(layers_per_block),
                                  norm_num_groups=int(norm_num_groups), act_fn="silu", mid_block_add_attention=True)

    def forward(self, z):
        z = unpatchify(z.float() * self.std + self.mean)
        return self.decoder(self.post_quant_conv(z.to(self.post_quant_conv.weight.dtype)))


# ================================================================================================ upsampler
class _URes(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.silu(self.c1(F.silu(x))))


class Upsampler(nn.Module):
    """``up``: the decoded picture already enlarged to the output size (bicubic), ``sim``: the simulated frame at the
    output size, both (N, 3, H, W) in [-1, 1] -> up + correction (not clamped).  Any output size."""

    def __init__(self, widths=(24, 48, 64), blocks: int = 2):
        super().__init__()
        c0, c1, c2 = (int(w) for w in widths)
        self.register_buffer("blur_k", torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0, persistent=False)
        self.stem = nn.Conv2d(9, c0, 3, padding=1)
        self.down1 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)
        self.res1 = _URes(c1)
        self.down2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.res2 = nn.Sequential(*[_URes(c2) for _ in range(int(blocks))])
        self.up2 = nn.Conv2d(c2, c1, 3, padding=1)
        self.up1 = nn.Conv2d(c1, c0, 3, padding=1)
        self.detail = nn.Conv2d(3, c0, 3, padding=1)
        self.gate = nn.Conv2d(2 * c0, c0, 1)
        self.head = nn.Conv2d(c0, 3, 3, padding=1)

    def highpass(self, sim: torch.Tensor) -> torch.Tensor:
        c = sim.shape[1]
        k = self.blur_k.to(sim.dtype)
        x = F.pad(sim, (2, 2, 2, 2), mode="replicate")
        x = F.conv2d(x, k.view(1, 1, 1, 5).expand(c, 1, 1, 5), groups=c)
        x = F.conv2d(x, k.view(1, 1, 5, 1).expand(c, 1, 5, 1), groups=c)
        return sim - x

    def forward(self, up: torch.Tensor, sim: torch.Tensor) -> torch.Tensor:
        H, W = up.shape[-2:]
        ph, pw = (-H) % 4, (-W) % 4
        u, s = up, sim.to(up.dtype)
        if ph or pw:
            u = F.pad(u, (0, pw, 0, ph), mode="replicate")
            s = F.pad(s, (0, pw, 0, ph), mode="replicate")
        hp = self.highpass(s)
        x0 = self.stem(torch.cat([u, s, hp], 1))
        x1 = self.res1(self.down1(F.silu(x0)))
        x2 = self.res2(self.down2(F.silu(x1)))
        u1 = x1 + F.interpolate(self.up2(F.silu(x2)), size=x1.shape[-2:], mode="bilinear", align_corners=False)
        f = x0 + F.interpolate(self.up1(F.silu(u1)), size=x0.shape[-2:], mode="bilinear", align_corners=False)
        d = self.detail(hp)
        g = torch.sigmoid(self.gate(torch.cat([f, d], 1)))
        delta = self.head(F.silu(f + g * d))
        return up + delta[..., :H, :W]


def build(parts: dict) -> dict:
    """{"encoder": Encoder, "decoder": Decoder, "refiner": Upsampler | None} from the configuration's ``parts``."""
    e, d, r = parts["encoder"], parts["decoder"], parts.get("refiner")
    return dict(encoder=Encoder(e["widths"], e["depths"], e["attn_heads"], e["skip_ch"]),
                decoder=Decoder(d["block_out_channels"], d["layers_per_block"], d["norm_num_groups"]),
                refiner=None if not r else Upsampler(r["widths"], r["blocks"]))
