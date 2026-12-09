import torch
import torch.nn as nn
import torch.nn.functional as F
import math

import functools

from .module_util import (
    SinusoidalPosEmb,
    RandomOrLearnedSinusoidalPosEmb,
    NonLinearity,
    Upsample, Downsample,
    default_conv,
    ResBlock, Upsampler,
    LinearAttention, Attention,
    PreNorm, Residual, LayerNorm,
    Identity)

from .attention import SpatialTransformer
from utils.deg_utils import ood_mapping

class RestorerUNet(nn.Module):
    def __init__(self, in_nc, out_nc, nf, ch_mult=[1, 2, 4, 4], use_film_block=None, use_moe=None, spatial_transformer_layer=None,
                    transformer_depth=1, in_ch_scale=2, attn=True, deg_types=None):
        super().__init__()
        self.depth = len(ch_mult)
        self.attn = attn
        self.deg_types = deg_types
        self.use_film_block = use_film_block

        num_head_channels = 32
        dim_head = num_head_channels

        block_class = functools.partial(ResBlock, conv=default_conv, act=NonLinearity())

        self.init_conv = default_conv(in_nc*in_ch_scale, nf, 7)
        
        print(f"Training with {len(deg_types)} degradation types")
        time_dim = nf * 4
        if any(use_film_block.values()):
            self.deg_embedding = nn.Embedding(len(deg_types), time_dim)

        # layers
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        ch_mult = [1] + ch_mult

        for i in range(self.depth):
            dim_in = nf * ch_mult[i]
            dim_out = nf * ch_mult[i+1]

            num_heads_in = dim_in // num_head_channels
            num_heads_out = dim_out // num_head_channels
            dim_head_in = dim_in // num_heads_in

            if self.attn:
                att_down = Identity() if i not in spatial_transformer_layer else SpatialTransformer(dim_in, num_heads_in, dim_head, depth=transformer_depth, use_moe=use_moe['enc'])
                att_up = Identity() if i not in spatial_transformer_layer else SpatialTransformer(dim_out, num_heads_out, dim_head, depth=transformer_depth, use_moe=use_moe['dec'])

            self.downs.append(nn.ModuleList([
                block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim) if use_film_block['enc'] else block_class(dim_in=dim_in, dim_out=dim_in),
                block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim) if use_film_block['enc'] else block_class(dim_in=dim_in, dim_out=dim_in),
                Residual(PreNorm(dim_in, att_down)) if attn else LayerNorm(dim_in),
                Downsample(dim_in, dim_out) if i != (self.depth-1) else default_conv(dim_in, dim_out)
            ]))

            self.ups.insert(0, nn.ModuleList([
                block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim) if use_film_block['dec'] else block_class(dim_in=dim_out + dim_in, dim_out=dim_out),
                block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim) if use_film_block['dec'] else block_class(dim_in=dim_out + dim_in, dim_out=dim_out),
                Residual(PreNorm(dim_out, att_up)) if attn else LayerNorm(dim_out),
                Upsample(dim_out, dim_in) if i!=0 else default_conv(dim_out, dim_in)
            ]))

        mid_dim = nf * ch_mult[-1]
        num_heads_mid = mid_dim // num_head_channels
        self.mid_block1 = block_class(dim_in=mid_dim, dim_out=mid_dim, time_emb_dim=time_dim) if use_film_block['mid'] else block_class(dim_in=mid_dim, dim_out=mid_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformer(mid_dim, num_heads_mid, dim_head, depth=transformer_depth, use_moe=use_moe['mid'])))
        self.mid_block2 = block_class(dim_in=mid_dim, dim_out=mid_dim, time_emb_dim=time_dim) if use_film_block['mid'] else block_class(dim_in=mid_dim, dim_out=mid_dim)

        self.final_res_block = block_class(dim_in=nf * 2, dim_out=nf)
        self.final_conv = nn.Conv2d(nf, out_nc, 3, 1, 1)

    def get_last_layer(self):
        return self.final_conv.weight

    def check_image_size(self, x, h, w):
        s = int(math.pow(2, self.depth))
        mod_pad_h = (s - h % s) % s
        mod_pad_w = (s - w % s) % s
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def get_deg_ids(self, deg_type):
        processed_types = []
        for d in deg_type:
            target_d = d if d in self.deg_types else ood_mapping.get(d)
            if target_d is None:
                print(f"Unknown degradation type: {d}")
                target_d = self.deg_types[0]
            processed_types.append(self.deg_types.index(target_d))
        return torch.tensor(processed_types)

    def forward(self, input, cond=None, deg_type=None, return_dec_feat=False):
        x = input

        H, W = x.shape[2:]
        x = self.check_image_size(x, H, W)

        x = self.init_conv(x)
        x_ = x.clone()

        # deg_ids = torch.tensor([self.deg_types.index(d) for d in deg_type]).to(x.device)
        if any(self.use_film_block.values()):
            deg_ids = self.get_deg_ids(deg_type).to(x.device)
            deg_emb = self.deg_embedding(deg_ids)
        else:
            deg_emb = None

        h = []
        output_feat = {}
        for i, (b1, b2, attn, downsample) in enumerate(self.downs):
            x = b1(x, deg_emb)
            h.append(x)

            x = b2(x, deg_emb)
            # x = attn(x)
            x = attn(x, deg_emb=deg_emb)

            # x = attn(x, deg_emb=deg_ids)

            h.append(x)

            x = downsample(x)
            # if i == 3:
            #     output_feat = x.clone()
            output_feat[f"enc_{i}"] = x.cpu().clone()

        # x = self.mid_block1(x)
        x = self.mid_block1(x, deg_emb)
        # x = self.mid_attn(x)
        x = self.mid_attn(x, deg_emb=deg_emb)
        # output_feat = x.clone()
        # x = self.mid_attn(x, deg_emb=deg_ids)
        # output_feat = self.mid_attn.fn.fn.attn_out
        # output_feat = x
        # output_feat = x.clone()
        # x = self.mid_block2(x)
        x = self.mid_block2(x, deg_emb)
        # output_feat = x.clone()
        output_feat[f"mid"] = x.cpu().clone()

        dec_feats = []
        for i, (b1, b2, attn, upsample) in enumerate(self.ups):
            x = torch.cat([x, h.pop()], dim=1)
            x = b1(x, deg_emb)
            dec_feats.append(x)

            x = torch.cat([x, h.pop()], dim=1)
            x = b2(x, deg_emb)
            dec_feats.append(x)

            # x = attn(x)
            x = attn(x, deg_emb=deg_emb)
            # x = attn(x, deg_emb=deg_ids)
            x = upsample(x)
            # if i == 0:
            #     output_feat = x.clone()
            output_feat[f"dec_{i}"] = x.cpu().clone()

        x = torch.cat([x, x_], dim=1)
        x = self.final_res_block(x)
        x = self.final_conv(x)
        # output_feat = x.clone()

        x = x[..., :H, :W].contiguous()

        if return_dec_feat:
            return x, dec_feats, output_feat
        else:
            return x



