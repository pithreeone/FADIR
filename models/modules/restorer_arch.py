import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .module_util import (
    NonLinearity,
    Upsample, Downsample,
    default_conv,
    ResBlock,
    PreNorm, Residual,
    Identity)

from .attention import SpatialTransformer


class RestorerUNet(nn.Module):
    """Stage-1 regression restorer: a U-Net whose residual blocks are modulated by a
    learned degradation embedding (DA-FiLM), enabled per stage by `use_film_block`."""
    def __init__(self, in_nc, out_nc, nf, ch_mult, use_film_block, spatial_transformer_layer,
                 deg_types, transformer_depth=1):
        super().__init__()
        self.depth = len(ch_mult)
        self.deg_types = deg_types
        self.use_film_block = use_film_block

        num_head_channels = 32
        dim_head = num_head_channels

        block_class = functools.partial(ResBlock, conv=default_conv, act=NonLinearity())

        self.init_conv = default_conv(in_nc, nf, 7)

        time_dim = nf * 4
        if any(use_film_block.values()):
            self.deg_embedding = nn.Embedding(len(deg_types), time_dim)

        def film_block(stage, dim_in, dim_out):
            if use_film_block[stage]:
                return block_class(dim_in=dim_in, dim_out=dim_out, time_emb_dim=time_dim)
            return block_class(dim_in=dim_in, dim_out=dim_out)

        # layers
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        ch_mult = [1] + ch_mult

        for i in range(self.depth):
            dim_in = nf * ch_mult[i]
            dim_out = nf * ch_mult[i+1]

            num_heads_in = dim_in // num_head_channels
            num_heads_out = dim_out // num_head_channels

            # note: Residual(PreNorm(Identity)) computes x + LayerNorm(x); kept as trained
            att_down = Identity() if i not in spatial_transformer_layer else SpatialTransformer(dim_in, num_heads_in, dim_head, depth=transformer_depth)
            att_up = Identity() if i not in spatial_transformer_layer else SpatialTransformer(dim_out, num_heads_out, dim_head, depth=transformer_depth)

            self.downs.append(nn.ModuleList([
                film_block('enc', dim_in, dim_in),
                film_block('enc', dim_in, dim_in),
                Residual(PreNorm(dim_in, att_down)),
                Downsample(dim_in, dim_out) if i != (self.depth-1) else default_conv(dim_in, dim_out)
            ]))

            self.ups.insert(0, nn.ModuleList([
                film_block('dec', dim_out + dim_in, dim_out),
                film_block('dec', dim_out + dim_in, dim_out),
                Residual(PreNorm(dim_out, att_up)),
                Upsample(dim_out, dim_in) if i!=0 else default_conv(dim_out, dim_in)
            ]))

        mid_dim = nf * ch_mult[-1]
        num_heads_mid = mid_dim // num_head_channels
        self.mid_block1 = film_block('mid', mid_dim, mid_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformer(mid_dim, num_heads_mid, dim_head, depth=transformer_depth)))
        self.mid_block2 = film_block('mid', mid_dim, mid_dim)

        self.final_res_block = block_class(dim_in=nf * 2, dim_out=nf)
        self.final_conv = nn.Conv2d(nf, out_nc, 3, 1, 1)

    def check_image_size(self, x, h, w):
        s = int(math.pow(2, self.depth))
        mod_pad_h = (s - h % s) % s
        mod_pad_w = (s - w % s) % s
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def get_deg_ids(self, deg_type):
        unknown = [d for d in deg_type if d not in self.deg_types]
        if unknown:
            raise ValueError(f"Unknown degradation type {unknown}; expected one of {self.deg_types}")
        return torch.tensor([self.deg_types.index(d) for d in deg_type])

    def forward(self, input, deg_type=None):
        x = input

        H, W = x.shape[2:]
        x = self.check_image_size(x, H, W)

        x = self.init_conv(x)
        x_ = x.clone()

        if any(self.use_film_block.values()):
            deg_ids = self.get_deg_ids(deg_type).to(x.device)
            deg_emb = self.deg_embedding(deg_ids)
        else:
            deg_emb = None

        h = []
        for b1, b2, attn, downsample in self.downs:
            x = b1(x, deg_emb)
            h.append(x)

            x = b2(x, deg_emb)
            x = attn(x)
            h.append(x)

            x = downsample(x)

        x = self.mid_block1(x, deg_emb)
        x = self.mid_attn(x)
        x = self.mid_block2(x, deg_emb)

        for b1, b2, attn, upsample in self.ups:
            x = torch.cat([x, h.pop()], dim=1)
            x = b1(x, deg_emb)

            x = torch.cat([x, h.pop()], dim=1)
            x = b2(x, deg_emb)

            x = attn(x)
            x = upsample(x)

        x = torch.cat([x, x_], dim=1)
        x = self.final_res_block(x)
        x = self.final_conv(x)

        x = x[..., :H, :W].contiguous()

        return x
