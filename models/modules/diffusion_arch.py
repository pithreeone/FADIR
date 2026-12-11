import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .module_util import (
    SinusoidalPosEmb,
    NonLinearity,
    Upsample, Downsample,
    default_conv,
    ResBlock,
    LinearAttention,
    PreNorm, Residual)

from .attention import SpatialTransformerCond1D2DParallel


class DiffusionUNet(nn.Module):
    """Stage-2 noise network. It is conditioned on the time step plus a learned degradation
    embedding, and on the regression prediction x̂_R through dual-granularity context: an
    encoder turns x̂_R into a local map (emb_2d) and a pooled global embedding (emb_1d),
    which the CA-TB blocks (SpatialTransformerCond1D2DParallel) attend to in parallel."""
    def __init__(self, in_nc, out_nc, nf, ch_mult, spatial_transformer_layer, deg_types,
                 context_dim=512, transformer_depth=1):
        super().__init__()
        self.depth = len(ch_mult)
        self.deg_types = deg_types

        num_head_channels = 32
        dim_head = num_head_channels

        block_class = functools.partial(ResBlock, conv=default_conv, act=NonLinearity())

        self.init_conv = default_conv(in_nc*2, nf, 7)

        # time embeddings
        time_dim = nf * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(nf),
            nn.Linear(nf, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )
        self.deg_embedding = nn.Embedding(len(deg_types), time_dim)

        # layers
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        self.cond_downs = nn.ModuleList([])
        ch_mult = [1] + ch_mult

        def attention(i, dim):
            if i in spatial_transformer_layer:
                return SpatialTransformerCond1D2DParallel(dim, dim // num_head_channels, dim_head, depth=transformer_depth, context_dim=context_dim)
            return LinearAttention(dim)

        for i in range(self.depth):
            dim_in = nf * ch_mult[i]
            dim_out = nf * ch_mult[i+1]

            att_down = attention(i, dim_in)
            att_up = attention(i, dim_out)

            self.downs.append(nn.ModuleList([
                block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim),
                block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim),
                Residual(PreNorm(dim_in, att_down)),
                Downsample(dim_in, dim_out) if i != (self.depth-1) else default_conv(dim_in, dim_out)
            ]))

            self.ups.insert(0, nn.ModuleList([
                block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim),
                block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim),
                Residual(PreNorm(dim_out, att_up)),
                Upsample(dim_out, dim_in) if i!=0 else default_conv(dim_out, dim_in)
            ]))

            # Encoder for the regression-restorer prediction (x̂_R)
            self.cond_downs.append(nn.ModuleList([
                block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim),
                Downsample(dim_in, dim_out) if i != (self.depth-1) else default_conv(dim_in, dim_out)
            ]))

        mid_dim = nf * ch_mult[-1]
        self.init_conv_cond = default_conv(in_nc, nf, 7)
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.linear_deg_embedding = nn.Linear(mid_dim, context_dim)

        self.mid_block1 = block_class(dim_in=mid_dim, dim_out=mid_dim, time_emb_dim=time_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformerCond1D2DParallel(
            mid_dim, mid_dim // num_head_channels, dim_head, depth=transformer_depth, context_dim=context_dim)))
        self.mid_block2 = block_class(dim_in=mid_dim, dim_out=mid_dim, time_emb_dim=time_dim)

        self.final_res_block = block_class(dim_in=nf * 3, dim_out=nf, time_emb_dim=time_dim)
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

    def forward(self, xt, cond, time, deg_type, reg_pred):

        if isinstance(time, int) or isinstance(time, float):
            time = torch.tensor([time]).to(xt.device)

        x = xt - cond
        x = torch.cat([x, cond], dim=1)

        H, W = x.shape[2:]
        x = self.check_image_size(x, H, W)

        x = self.init_conv(x)
        x_ = x.clone()

        t = self.time_mlp(time)

        # dual-granularity context from the regression prediction
        emb_2d = self.init_conv_cond(reg_pred)
        emb_2d_hr = emb_2d.clone()
        for b1, downsample in self.cond_downs:
            emb_2d = b1(emb_2d, t)
            emb_2d = downsample(emb_2d)
        emb_1d = self.linear_deg_embedding(self.pooling(emb_2d).view(emb_2d.size(0), -1)).unsqueeze(1)

        deg_ids = self.get_deg_ids(deg_type).to(xt.device)
        t = t + self.deg_embedding(deg_ids)

        ##### UNet DownBlocks
        h = []
        for b1, b2, attn, downsample in self.downs:
            x = b1(x, t)
            h.append(x)

            x = b2(x, t)
            x = attn(x, emb_1d=emb_1d, emb_2d=emb_2d)
            h.append(x)

            x = downsample(x)

        ##### UNet MidBlocks
        x = self.mid_block1(x, t)
        x = self.mid_attn(x, emb_1d=emb_1d, emb_2d=emb_2d)
        x = self.mid_block2(x, t)

        ##### UNet UpBlocks
        for b1, b2, attn, upsample in self.ups:
            x = torch.cat([x, h.pop()], dim=1)
            x = b1(x, t)

            x = torch.cat([x, h.pop()], dim=1)
            x = b2(x, t)

            x = attn(x, emb_1d=emb_1d, emb_2d=emb_2d)
            x = upsample(x)

        x = torch.cat([x, x_, emb_2d_hr], dim=1)

        x = self.final_res_block(x, t)
        x = self.final_conv(x)

        x = x[..., :H, :W].contiguous()

        return x
