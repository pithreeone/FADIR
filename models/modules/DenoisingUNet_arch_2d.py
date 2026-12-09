import logging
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
    PreNorm, Residual,
    Identity)

from .attention import SpatialTransformer, SpatialTransformerCond, SpatialTransformerCond1D2DParallel
import matplotlib.pyplot as plt
from utils.deg_utils import ood_mapping

logger = logging.getLogger("base")
class ConditionalUNet2d(nn.Module):
    def __init__(self, in_nc, out_nc, nf, ch_mult=[1, 2, 4, 4], spatial_transformer_layer=None,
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
        print(f"Use context embedding shape: {context_emb_shape}")
        logger.info("Use context embedding shape: {}".format(context_emb_shape))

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
        ch_mult = [1] + ch_mult

        for i in range(self.depth):
            dim_in = nf * ch_mult[i]
            dim_out = nf * ch_mult[i+1]

            num_heads_in = dim_in // num_head_channels
            num_heads_out = dim_out // num_head_channels
            dim_head_in = dim_in // num_heads_in

            if use_image_context and context_dim > 0:
                if self.context_emb_shape is None:       # self-attn
                    att_down = LinearAttention(dim_in) if i not in spatial_transformer_layer else SpatialTransformer(dim_in, num_heads_in, dim_head, depth=transformer_depth, context_dim=dim_in)
                    att_up = LinearAttention(dim_out) if i not in spatial_transformer_layer else SpatialTransformer(dim_out, num_heads_out, dim_head, depth=transformer_depth, context_dim=dim_out)
                elif self.context_emb_shape == '1d':        # 1d
                    att_down = LinearAttention(dim_in) if i not in spatial_transformer_layer else SpatialTransformer(dim_in, num_heads_in, dim_head, depth=transformer_depth, context_dim=context_dim)
                    att_up = LinearAttention(dim_out) if i not in spatial_transformer_layer else SpatialTransformer(dim_out, num_heads_out, dim_head, depth=transformer_depth, context_dim=context_dim)
                elif self.context_emb_shape == '2d':
                    att_down = LinearAttention(dim_in) if i not in spatial_transformer_layer else SpatialTransformerCond(dim_in, num_heads_in, dim_head, depth=transformer_depth, context_dim=dim_in)
                    att_up = LinearAttention(dim_out) if i not in spatial_transformer_layer else SpatialTransformerCond(dim_out, num_heads_out, dim_head, depth=transformer_depth, context_dim=dim_out)
                elif self.context_emb_shape == '1d2d':
                    att_down = LinearAttention(dim_in) if i not in spatial_transformer_layer else SpatialTransformerCond1D2D(dim_in, num_heads_in, dim_head, depth=transformer_depth, context_dim=dim_in)
                    att_up = LinearAttention(dim_out) if i not in spatial_transformer_layer else SpatialTransformerCond1D2D(dim_out, num_heads_out, dim_head, depth=transformer_depth, context_dim=dim_out)
                elif self.context_emb_shape == '1d2d_parallel':
                    att_down = LinearAttention(dim_in) if i not in spatial_transformer_layer else SpatialTransformerCond1D2DParallel(dim_in, num_heads_in, dim_head, depth=transformer_depth, context_dim=context_dim)
                    att_up = LinearAttention(dim_out) if i not in spatial_transformer_layer else SpatialTransformerCond1D2DParallel(dim_out, num_heads_out, dim_head, depth=transformer_depth, context_dim=context_dim)
            else:
                att_down = LinearAttention(dim_in) # if i < 2 else Attention(dim_in)
                att_up = LinearAttention(dim_out) # if i < 2 else Attention(dim_out)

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

            # FS Encoder
            if self.use_first_stage:
                if context_emb_shape == '1d' or context_emb_shape == '1d2d_parallel':
                    self.cond_downs.append(nn.ModuleList([
                        block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim),
                        Downsample(dim_in, dim_out) if i != (self.depth-1) else default_conv(dim_in, dim_out)
                    ]))
                elif context_emb_shape == '2d' or context_emb_shape == '1d2d':
                    self.cond_downs.append(nn.ModuleList([
                        block_class(dim_in=dim_in, dim_out=dim_in, time_emb_dim=time_dim, use_dropout=False),
                        Downsample(dim_in, dim_out) if i != (self.depth-1) else Identity()
                    ]))
        if self.use_first_stage:
            self.init_conv_cond = default_conv(in_nc, nf, 7)
            if context_emb_shape == '1d' or context_emb_shape == '1d2d' or self.context_emb_shape == '1d2d_parallel':
                self.pooling = nn.AdaptiveAvgPool2d(1)
                # self.pooling = nn.AdaptiveMaxPool2d(1)
                # self.linear_deg_embedding = nn.Linear(dim_out, context_dim)
                # self.linear_deg_embedding = nn.Linear(dim_in, context_dim)
                # self.linear_deg_embedding = nn.Linear(dim_in, 256)
                self.linear_deg_embedding = nn.Linear(dim_out, context_dim)

        mid_dim = nf * ch_mult[-1]
        num_heads_mid = mid_dim // num_head_channels
        self.mid_block1 = block_class(dim_in=mid_dim, dim_out=mid_dim, time_emb_dim=time_dim)
        if use_image_context and context_dim > 0:
            if self.context_emb_shape is None:
                self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformer(mid_dim, num_heads_mid, dim_head, depth=transformer_depth, context_dim=mid_dim)))     # self-attn
            elif self.context_emb_shape == '1d':
                self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformer(mid_dim, num_heads_mid, dim_head, depth=transformer_depth, context_dim=context_dim)))   # 1d
            elif self.context_emb_shape == '2d':
                self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformerCond(mid_dim, num_heads_mid, dim_head, depth=transformer_depth, context_dim=mid_dim))) # 2d cross-attn
            elif self.context_emb_shape == '1d2d':
                self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformerCond1D2D(mid_dim, num_heads_mid, dim_head, depth=transformer_depth, context_dim=mid_dim))) # 1d2d cross-attn
            elif self.context_emb_shape == '1d2d_parallel':
                self.mid_attn = Residual(PreNorm(mid_dim, SpatialTransformerCond1D2DParallel(mid_dim, num_heads_mid, dim_head, depth=transformer_depth, context_dim=context_dim))) # 1d2d parallel cross-attn
        else:
            self.mid_attn = Residual(PreNorm(mid_dim, LinearAttention(mid_dim)))
        self.mid_block2 = block_class(dim_in=mid_dim, dim_out=mid_dim, time_emb_dim=time_dim)

        if not self.use_first_stage:
            self.final_res_block = block_class(dim_in=nf * 2, dim_out=nf, time_emb_dim=time_dim)
        else:
            self.final_res_block = block_class(dim_in=nf * 3, dim_out=nf, time_emb_dim=time_dim)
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

    def get_deg_ids(self, deg_type):
        processed_types = []
        for d in deg_type:
            target_d = d if d in self.deg_types else ood_mapping.get(d)
            if target_d is None:
                print(f"Unknown degradation type: {d}")
                target_d = self.deg_types[0]
            processed_types.append(self.deg_types.index(target_d))
        return torch.tensor(processed_types)

    def forward(self, xt, cond, time, text_context=None, image_context=None, deg_type=None, FS=None, img_name=None):

        if isinstance(time, int) or isinstance(time, float):
            time = torch.tensor([time]).to(xt.device)
        
        x = xt - cond
        x = torch.cat([x, cond], dim=1)

        H, W = x.shape[2:]
        x = self.check_image_size(x, H, W)

        x = self.init_conv(x)
        x_ = x.clone()

        t = self.time_mlp(time) 

        # residual_context = []
        if self.use_first_stage:
            residual_emb_2d = self.init_conv_cond(FS)
            emb_2d_hr = residual_emb_2d.clone()
            for layer, (b1, downsample) in enumerate(self.cond_downs):
                residual_emb_2d = b1(residual_emb_2d, t)
                # if layer >= 3:
                #     residual_context.append(residual_emb_2d)
                residual_emb_2d = downsample(residual_emb_2d)
            if self.context_emb_shape == '1d' or self.context_emb_shape == '1d2d' or self.context_emb_shape == '1d2d_parallel':
                residual_emb_1d = self.pooling(residual_emb_2d).view(residual_emb_2d.size(0), -1)
                residual_emb_1d = self.linear_deg_embedding(residual_emb_1d)

        if self.context_dim > 0:
            # if self.use_degra_context and text_context is not None:
            assert deg_type is not None
            # deg_ids = torch.tensor([self.deg_types.index(d) for d in deg_type]).to(xt.device)
            deg_ids = self.get_deg_ids(deg_type).to(xt.device)
            deg_emb = self.deg_embedding(deg_ids)
            # deg_emb = None
            t = t + deg_emb
            # t = t + residual_emb_1d

            # if self.use_image_context and image_context is not None:
            emb_1d, emb_2d = None, None
            if self.use_first_stage and (self.context_emb_shape == '1d' or self.context_emb_shape == '1d2d' or self.context_emb_shape == '1d2d_parallel'):
                emb_1d = residual_emb_1d.unsqueeze(1)
                self.emb_1d = emb_1d
            if self.use_first_stage and (self.context_emb_shape == '2d' or self.context_emb_shape == '1d2d' or self.context_emb_shape == '1d2d_parallel'):
                emb_2d = residual_emb_2d
                self.emb_2d = emb_2d
            # else:
            #     image_context = image_context.unsqueeze(1)
        ##### UNet DownBlocks
        h = []
        for b1, b2, attn, downsample in self.downs:
            x = b1(x, t)
            h.append(x)

            x = b2(x, t)
            if self.use_first_stage:
                if self.context_emb_shape == '1d':
                    x = attn(x, context=emb_1d)
                elif self.context_emb_shape == '2d':
                    x = attn(x, context=emb_2d)
                elif self.context_emb_shape == '1d2d' or self.context_emb_shape == '1d2d_parallel':
                    x = attn(x, emb_1d=emb_1d, emb_2d=emb_2d, deg_emb=deg_emb, time_emb=t)
            else:
                x = attn(x)
            h.append(x)

            x = downsample(x)

        ##### UNet MidBlocks
        x = self.mid_block1(x, t)
        # print("Mid:", x.shape)
        if self.use_image_context:
            if self.context_emb_shape == '1d':
                x = self.mid_attn(x, context=emb_1d)
            elif self.context_emb_shape == '2d':
                x = self.mid_attn(x, context=emb_2d)
            elif self.context_emb_shape == '1d2d' or self.context_emb_shape == '1d2d_parallel':
                x = self.mid_attn(x, emb_1d=emb_1d, emb_2d=emb_2d, deg_emb=deg_emb, time_emb=t)
        else:
            x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        # # Visualization of Attention Map
        # # self.mid_transformer = self.mid_attn.fn.fn.transformer_blocks[0]
        # local_attention_map = self.downs[3][2].fn.fn.transformer_blocks[0].local_attention_map
        # global_attention_map = self.downs[3][2].fn.fn.transformer_blocks[0].global_attention_map
        # # attention_map = self.mid_attn.fn.fn.transformer_blocks[0].local_attention_map
        # # print(attention_map.shape)
        # if time.item() == 1:
        #     num_heads = 2
        #     height, width = xt.shape[-2:]
        #     height, width = height // 8, width // 8
        #     # choose query pixels (y, x)
        #     query_pixels = [
        #         (5, 5), (5, width // 2), (5, width - 5),
        #         (height // 2, 5), (height // 2, width // 2), (height // 2, width - 5),
        #         (height - 5, 5), (height - 5, width // 2), (height - 5, width - 5),
        #     ]
        #     num_queries = len(query_pixels) + 1
        #     fig, axes = plt.subplots(
        #         num_heads, num_queries, 
        #         figsize=(2*num_queries, 2*num_heads),
        #         gridspec_kw={'wspace': 0.05, 'hspace': 0.2},
        #         # constrained_layout=True,
        #     )
        #     fig.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.05, wspace=0.05, hspace=0.05)

        #     for head in range(num_heads):
        #         local_attn_head = local_attention_map[head]
        #         global_attn_head = global_attention_map[head]
        #         # print(attn_head.shape)
                
        #         ### global attention map
        #         attn2d = global_attn_head.reshape(height, width).float().cpu()
        #         attn2d = (attn2d - attn2d.min()) / (attn2d.max() - attn2d.min())
        #         ax = axes[head, 0] if num_heads > 1 else axes[0]
        #         im = ax.imshow(attn2d, cmap="inferno")
        #         ax.axis("off")

        #         ### local attention map
        #         for q_idx, (pos_y, pos_x) in enumerate(query_pixels):
        #             ax = axes[head, 1+q_idx] if num_heads > 1 else axes[1+q_idx]  # handle single row case
        #             query_idx = pos_y * width + pos_x
        #             attn2d = local_attn_head[query_idx].reshape(height, width).float().cpu()
        #             # attn2d = attn2d / attn2d.max()
        #             attn2d = (attn2d - attn2d.min()) / (attn2d.max() - attn2d.min())

        #             im = ax.imshow(attn2d, cmap="inferno")
        #             ax.scatter(pos_x, pos_y, c='cyan', s=40, marker='o', edgecolors='black')
        #             ax.axis("off")
            
        #     cbar_ax = fig.add_axes([0.70, 0.97, 0.25, 0.015])
        #     cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
        #     cbar.ax.tick_params(labelsize=8)
        #     # plt.tight_layout(pad=0.4)
        #     plt.savefig(f"visualization/attn_map/attn_grid_{deg_type[0]}_{img_name}.png", dpi=300, transparent=True)

        ##### UNet UpBlocks
        for layer, (b1, b2, attn, upsample) in enumerate(self.ups):
            x = torch.cat([x, h.pop()], dim=1)
            x = b1(x, t)
            
            x = torch.cat([x, h.pop()], dim=1)
            x = b2(x, t)

            if self.use_image_context:
                if self.context_emb_shape == '1d':
                    x = attn(x, context=emb_1d)
                elif self.context_emb_shape == '2d':
                    x = attn(x, context=emb_2d)
                elif self.context_emb_shape == '1d2d' or self.context_emb_shape == '1d2d_parallel':
                    x = attn(x, emb_1d=emb_1d, emb_2d=emb_2d, deg_emb=deg_emb, time_emb=t)
            else:
                x = attn(x)
            x = upsample(x)

        if not self.use_first_stage:
            x = torch.cat([x, x_], dim=1)
        else:
            x = torch.cat([x, x_, emb_2d_hr], dim=1)

        x = self.final_res_block(x, t)
        x = self.final_conv(x)

        x = x[..., :H, :W].contiguous()
        
        return x



