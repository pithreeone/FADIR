import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import deque

import functools

from .module_util import (
    SinusoidalPosEmb,
    RandomOrLearnedSinusoidalPosEmb,
    NonLinearity,
    Upsample, Downsample,
    default_conv,
    ResBlock, Upsampler,
    LinearAttention, Attention,
    PreNorm, Residual,
    Identity)

from .attention import SpatialTransformer


class ConditionalUNetParallel(nn.Module):
    def __init__(self, in_nc, out_nc, nf, ch_mult=[1, 2, 4, 4], 
                    context_dim=512, use_degra_context=True, use_image_context=False, upscale=1, transformer_depth=1, deg_types=None, 
                    daclip_deg_emb=True, use_first_stage=None, context_emb_shape=None):
        super().__init__()
        self.depth = len(ch_mult)
        self.upscale = upscale # not used
        self.context_dim = -1 if context_dim is None else context_dim
        self.use_image_context = use_image_context
        self.use_degra_context = use_degra_context
        self.deg_types = deg_types
        self.daclip_deg_emb = daclip_deg_emb
        self.use_first_stage = use_first_stage
        self.context_emb_shape = context_emb_shape

        num_head_channels = 32
        dim_head = num_head_channels

        block_class = functools.partial(ResBlock, conv=default_conv, act=NonLinearity())

        self.init_conv = default_conv(in_nc*2, nf, 7)
        
        # time embeddings
        time_dim = nf * 4

        self.random_or_learned_sinusoidal_cond = False

        if self.random_or_learned_sinusoidal_cond:
            learned_sinusoidal_dim = 16
            sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(learned_sinusoidal_dim, False)
            fourier_dim = learned_sinusoidal_dim + 1
        else:
            sinu_pos_emb = SinusoidalPosEmb(nf)
            fourier_dim = nf

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # self.daclip_deg_emb = False
        if self.context_dim > 0 and use_degra_context:
            if self.daclip_deg_emb:
                self.prompt = nn.Parameter(torch.rand(1, time_dim))
                self.text_mlp = nn.Sequential(
                    nn.Linear(context_dim, time_dim), NonLinearity(),
                    nn.Linear(time_dim, time_dim))
                self.prompt_mlp = nn.Linear(time_dim, time_dim)
                # pass
            else:
                print(f"Training with {len(deg_types)} degradation types")
                self.deg_embedding = nn.Embedding(len(deg_types), time_dim)

        # layers
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        self.cond_downs = nn.ModuleList([])
        ch_mult_ff = [1, 2, 4, 4]
        ch_mult = [1] + ch_mult
        ch_mult_ff = [1] + ch_mult_ff

        for i in range(self.depth):
            dim_in = nf * ch_mult[i]
            dim_out = nf * ch_mult[i+1]
            dim_out_ff = nf * ch_mult_ff[i+1]

            num_heads_in = dim_in // num_head_channels
            num_heads_out = dim_out // num_head_channels
            dim_head_in = dim_in // num_heads_in

            if use_image_context and context_dim > 0:
                # att_down = LinearAttention(dim_in) if i < 3 else SpatialTransformer(dim_in, num_heads_in, dim_head, depth=transformer_depth, context_dim=context_dim)
                # att_up = LinearAttention(dim_out) if i < 3 else SpatialTransformer(dim_out, num_heads_out, dim_head, depth=transformer_depth, context_dim=context_dim)
                att_down = LinearAttention(dim_in) if i < 3 else SpatialTransformer(dim_in, num_heads_in, dim_head, depth=transformer_depth, context_dim=dim_in)
                att_up = LinearAttention(dim_out) if i < 3 else SpatialTransformer(dim_out, num_heads_out, dim_head, depth=transformer_depth, context_dim=dim_out)
            else:
                att_down = LinearAttention(dim_in) # if i < 2 else Attention(dim_in)
                att_up = LinearAttention(dim_out) # if i < 2 else Attention(dim_out)

            self.downs.append(nn.ModuleList([
                block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim),
                block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim),
                Residual(PreNorm(dim_in, att_down)),
                Downsample(dim_in, dim_out) if i != (self.depth-1) else default_conv(dim_in, dim_out)
            ]))

            # division = 1
            # if self.use_first_stage:
            #     self.ups.insert(0, nn.ModuleList([
            #         block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim),
            #         # block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim) if i < 3 else block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim),
            #         block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim) if i < 3 else block_class(dim_in=dim_out + dim_in + int(dim_in/division), dim_out=dim_out, time_emb_dim=time_dim),
            #         Residual(PreNorm(dim_out, att_up)),
            #         Upsample(dim_out, dim_in) if i!=0 else default_conv(dim_out, dim_in)
            #     ]))
            # else:
            #     self.ups.insert(0, nn.ModuleList([
            #         block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim),
            #         block_class(dim_in=dim_out + dim_in, dim_out=dim_out, time_emb_dim=time_dim),
            #         Residual(PreNorm(dim_out, att_up)),
            #         Upsample(dim_out, dim_in) if i!=0 else default_conv(dim_out, dim_in)
            #     ]))
            self.ups.insert(0, nn.ModuleList([
                block_class(dim_in=dim_out + dim_out_ff + dim_in, dim_out=dim_out, time_emb_dim=time_dim),
                block_class(dim_in=dim_out + dim_out_ff + dim_in, dim_out=dim_out, time_emb_dim=time_dim),
                Residual(PreNorm(dim_out, att_up)),
                Upsample(dim_out, dim_in) if i!=0 else default_conv(dim_out, dim_in)
            ]))

            # FS Encoder
            # if self.use_first_stage:
            #     if context_emb_shape == '1d':
            #         self.cond_downs.append(nn.ModuleList([
            #             block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim),
            #             Downsample(dim_in, dim_out) if i != (self.depth-1) else default_conv(dim_in, dim_out)
            #         ]))
            #     elif context_emb_shape == '2d':
            #         self.cond_downs.append(nn.ModuleList([
            #             block_class(dim_in=int(dim_in/division), dim_out=int(dim_in/division), time_emb_dim=time_dim, use_dropout=False),
            #             Downsample(int(dim_in/division), int(dim_out/division)) if i != (self.depth-1) else Identity()
            #         ]))
        # if self.use_first_stage:
        #     if context_emb_shape == '1d':
        #         self.init_conv_cond = default_conv(in_nc, nf, 7)
        #         self.pooling = nn.AdaptiveAvgPool2d(1)
        #         self.linear_deg_embedding = nn.Linear(dim_out, context_dim)
        #     elif context_emb_shape == '2d':
        #         self.init_conv_cond = default_conv(in_nc, int(nf/division), 7)

        mid_dim = nf * ch_mult[-1]
        num_heads_mid = mid_dim // num_head_channels
        self.mid_block1 = block_class(dim_in=mid_dim, dim_out=mid_dim, time_emb_dim=time_dim)
        if use_image_context and context_dim > 0:
            # self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformer(mid_dim, num_heads_mid, dim_head, depth=transformer_depth, context_dim=context_dim)))
            self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformer(mid_dim, num_heads_mid, dim_head, depth=transformer_depth, context_dim=mid_dim)))
        else:
            self.mid_attn = Residual(PreNorm(mid_dim, LinearAttention(mid_dim)))
        self.mid_block2 = block_class(dim_in=mid_dim, dim_out=mid_dim, time_emb_dim=time_dim)

        self.final_res_block = block_class(dim_in=nf * 2, dim_out=nf, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(nf, out_nc, 3, 1, 1)

    def check_image_size(self, x, h, w):
        s = int(math.pow(2, self.depth))
        mod_pad_h = (s - h % s) % s
        mod_pad_w = (s - w % s) % s
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def check_image_size_crop(self, x, h, w):
        s = int(2 ** self.depth)
        new_h = h - (h % s)
        new_w = w - (w % s)

        x = x[:, :, :new_h, :new_w]
        return x

    def forward(self, xt, cond, time, text_context=None, image_context=None, deg_type=None, FS=None, dec_feats=None):

        if isinstance(time, int) or isinstance(time, float):
            time = torch.tensor([time]).to(xt.device)
        
        x = xt - cond
        x = torch.cat([x, cond], dim=1)

        H, W = x.shape[2:]
        x = self.check_image_size(x, H, W)

        x = self.init_conv(x)
        x_ = x.clone()

        t = self.time_mlp(time) 

        residual_context = []
        # if self.use_first_stage:
        #     residual_emb = FS - cond
        #     # residual_emb = FS
        #     residual_emb = self.init_conv_cond(residual_emb)
        #     for layer, (b1, downsample) in enumerate(self.cond_downs):
        #         residual_emb = b1(residual_emb, t)
        #         if layer >= 3:
        #             residual_context.append(residual_emb)
        #         residual_emb = downsample(residual_emb)
        #     if self.context_emb_shape == '1d':
        #         residual_emb = self.pooling(residual_emb).view(residual_emb.size(0), -1)
        #         context_emb = self.linear_deg_embedding(residual_emb)

        if self.context_dim > 0:
            if self.use_degra_context and text_context is not None:
                if self.daclip_deg_emb:
                    # prompt_embedding = torch.softmax(self.text_mlp(text_context), dim=1) * self.prompt
                    # prompt_embedding = self.prompt_mlp(prompt_embedding)
                    # t = t + prompt_embedding
                    pass
                else:
                    assert deg_type is not None
                    deg_ids = torch.tensor([self.deg_types.index(d) for d in deg_type]).to(xt.device)
                    deg_emb = self.deg_embedding(deg_ids)
                    t = t + deg_emb

            # if self.use_image_context and image_context is not None:
            #     if self.use_first_stage and self.context_emb_shape == '1d':
            #         image_context = context_emb.unsqueeze(1)
            #     else:
            #         image_context = image_context.unsqueeze(1)

        ##### UNet DownBlocks
        h = []
        for b1, b2, attn, downsample in self.downs:
            x = b1(x, t)
            h.append(x)

            x = b2(x, t)
            if self.context_emb_shape == '1d':
                x = attn(x, context=image_context)
            else:
                x = attn(x)
            h.append(x)

            x = downsample(x)

        ##### UNet MidBlocks
        x = self.mid_block1(x, t)
        if self.context_emb_shape == '1d':
            x = self.mid_attn(x, context=image_context)
        else:
            x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        ##### UNet UpBlocks
        dec_feats = deque(dec_feats)
        for layer, (b1, b2, attn, upsample) in enumerate(self.ups):
            x = torch.cat([x, h.pop(), dec_feats.popleft()], dim=1)
            x = b1(x, t)
            
            # if self.use_first_stage and self.context_emb_shape == '2d':
            #     x = torch.cat([x, h.pop(), dec_feats.pop()], dim=1)
            # else:
            #     x = torch.cat([x, h.pop()], dim=1)
            x = torch.cat([x, h.pop(), dec_feats.popleft()], dim=1)
            x = b2(x, t)

            if self.context_emb_shape == '1d':
                x = attn(x, context=image_context)
            else:
                x = attn(x)
            x = upsample(x)

        x = torch.cat([x, x_], dim=1)

        x = self.final_res_block(x, t)
        x = self.final_conv(x)

        x = x[..., :H, :W].contiguous()
        
        return x



