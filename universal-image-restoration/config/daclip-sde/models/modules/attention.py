from inspect import isfunction
import math
import torch
import torch.nn.functional as F
from torch import nn, einsum
from einops import rearrange, repeat

from .module_util import checkpoint


def exists(val):
    return val is not None


def uniq(arr):
    return{el: True for el in arr}.keys()


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def max_neg_value(t):
    return -torch.finfo(t.dtype).max


def init_(tensor):
    dim = tensor.shape[-1]
    std = 1 / math.sqrt(dim)
    tensor.uniform_(-std, std)
    return tensor


# feedforward
class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = default(dim_out, dim)
        project_in = nn.Sequential(
            nn.Linear(dim, inner_dim),
            nn.GELU()
        ) if not glu else GEGLU(dim, inner_dim)

        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x, **kwargs):
        return self.net(x)

class MoEFeedForward(nn.Module):
    def __init__(self, dim, mult=4, num_experts=8, top_k=2, dropout=0., glu=False):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.experts = nn.ModuleList([
            FeedForward(dim, mult=mult, dropout=dropout, glu=glu)
            for _ in range(num_experts)
        ])
        self.router = nn.Linear(dim, num_experts)
    
    def forward(self, x):
        B, T, D = x.shape
        # print(x.shape)
        x_flat = x.view(B * T, D)

        # ----- routing -----
        logits = self.router(x_flat)
        probs = torch.softmax(logits, dim=-1)

        topk_probs, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        # ---- expert computation ----
        output = torch.zeros_like(x_flat)

        for i in range(self.top_k):
            expert_idx = topk_idx[:, i]             # (B*T,)
            expert_prob = topk_probs[:, i]          # (B*T,)

            for e in range(self.num_experts):
                mask = expert_idx == e
                if mask.any():
                    expert_out = self.experts[e](x_flat[mask])
                    # print(mask.shape, output[mask].shape, expert_prob[mask].unsqueeze(-1).shape, expert_out.shape)
                    output[mask] += expert_prob[mask].unsqueeze(-1) * expert_out

        return output.view(B, T, D)

class MoEFeedForwardDeg(nn.Module):
    def __init__(self, dim, deg_dim, mult=4, num_experts=8, top_k=2, dropout=0., glu=False):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.deg_dim = deg_dim
        self.experts = nn.ModuleList([
            FeedForward(dim, mult=mult, dropout=dropout, glu=glu)
            for _ in range(num_experts)
        ])
        self.router = nn.Linear(deg_dim, num_experts)
    
    def forward(self, x, deg_emb=None):
        B, T, D = x.shape
        # print(x.shape)
        x_flat = x.view(B * T, D)

        # ----- routing -----
        deg_emb_flat = deg_emb.unsqueeze(1).expand(-1, T, -1).reshape(B*T, self.deg_dim)
        logits = self.router(deg_emb_flat)
        topk_logits, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        topk_probs = torch.softmax(topk_logits, dim=-1)        # (B*T, k)

        # ---- expert computation ----
        # Expand each token k times so it can be dispatched to its top-k experts
        x_expanded = x_flat.unsqueeze(1).expand(-1, self.top_k, -1)    # (B*T, k, D)
        x_expanded = x_expanded.reshape(-1, D)                         # (B*T*k, D)

        expert_idx = topk_idx.reshape(-1)            # (B*T*k,)
        expert_prob = topk_probs.reshape(-1)         # (B*T*k,)

        # Output buffer (one output per original token)
        output = torch.zeros_like(x_flat)

        # For each expert, process all tokens routed to it in a single batch
        for e in range(self.num_experts):
            mask = expert_idx == e                   # (B*T*k,) 
            if not mask.any():
                continue
            
            expert_in = x_expanded[mask]                               # Gather all tokens assigned to expert e
            expert_out = self.experts[e](expert_in)                    # Forward pass through expert e
            expert_out = expert_out * expert_prob[mask].unsqueeze(-1)  # Apply routing weights (soft mixture)

            token_idx = mask.nonzero(as_tuple=False).squeeze(1) // self.top_k   # Map flattened (token, slot) indices back to original token indices
            output.index_add_(0, token_idx, expert_out)                         # Accumulate expert contributions back to the corresponding tokens

        return output.view(B, T, D)

class HardMoEFeedForwardDeg(nn.Module):
    def __init__(self, dim, mult=4, num_experts=8, dropout=0., glu=False):
        super().__init__()
        self.num_experts = num_experts

        self.experts = nn.ModuleList([
            FeedForward(dim, mult=mult, dropout=dropout, glu=glu)
            for _ in range(num_experts)
        ])

    def forward(self, x, deg_emb):
        """
        x:      (B, T, D)
        deg_id: (B,) integer expert index
        """
        B, T, D = x.shape
        x_flat = x.view(B * T, D)

        # expand degradation id to token level
        deg_id = deg_emb
        deg_id_flat = deg_id.unsqueeze(1).expand(-1, T).reshape(-1)

        output = torch.zeros_like(x_flat, dtype=torch.bfloat16)

        for e in range(self.num_experts):
            mask = deg_id_flat == e
            if not mask.any():
                continue

            expert_in = x_flat[mask]          # (N, D)
            expert_out = self.experts[e](expert_in)
            output[mask] = expert_out

        return output.view(B, T, D)

class MoEFeedForwardDegGumbel(nn.Module):
    def __init__(self, dim, deg_dim, mult=4, num_experts=8, dropout=0., glu=False, tau=1.0):
        super().__init__()
        self.num_experts = num_experts
        self.deg_dim = deg_dim
        self.tau = tau

        self.experts = nn.ModuleList([
            FeedForward(dim, mult=mult, dropout=dropout, glu=glu)
            for _ in range(num_experts)
        ])

        self.router = nn.Linear(deg_dim, num_experts)

    def forward(self, x, deg_emb):
        B, T, D = x.shape
        x_flat = x.view(B * T, D)

        # Compute routing logits
        deg_emb_flat = deg_emb.unsqueeze(1).expand(-1, T, -1).reshape(B * T, self.deg_dim)
        logits = self.router(deg_emb_flat)  # (B*T, num_experts)

        # Gumbel-Softmax routing (hard=False ensures differentiability)
        gates = F.gumbel_softmax(logits, tau=self.tau, hard=False, dim=-1)  # (B*T, num_experts)

        # Expert computation with weighted sum
        # Collect outputs from all experts
        expert_outputs = []
        for e, expert in enumerate(self.experts):
            expert_out = expert(x_flat)            # (B*T, D)
            expert_out = expert_out * gates[:, e:e+1]  # Weight by routing probability
            expert_outputs.append(expert_out)

        output = torch.stack(expert_outputs, dim=0).sum(dim=0)  # Sum across experts
        return output.view(B, T, D)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias = False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x)
        q, k, v = rearrange(qkv, 'b (qkv heads c) h w -> qkv b heads c (h w)', heads = self.heads, qkv=3)
        k = k.softmax(dim=-1)  
        context = torch.einsum('bhdn,bhen->bhde', k, v)
        out = torch.einsum('bhde,bhdn->bhen', context, q)
        out = rearrange(out, 'b heads c (h w) -> b (heads c) h w', heads=self.heads, h=h, w=w)
        return self.to_out(out)


class SpatialSelfAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv2d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b,c,h,w = q.shape
        q = rearrange(q, 'b c h w -> b (h w) c')
        k = rearrange(k, 'b c h w -> b c (h w)')
        w_ = torch.einsum('bij,bjk->bik', q, k)

        w_ = w_ * (int(c)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = rearrange(v, 'b c h w -> b c (h w)')
        w_ = rearrange(w_, 'b i j -> b j i')
        h_ = torch.einsum('bij,bjk->bik', v, w_)
        h_ = rearrange(h_, 'b c (h w) -> b c h w', h=h)
        h_ = self.proj_out(h_)

        return x+h_


class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None, mask=None, **kwargs):
        h = self.heads

        q = self.to_q(x)
        context = default(context, x)
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (q, k, v))

        if exists(mask):
            mask = rearrange(mask, 'b ... -> b 1 1 (...)')
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v)

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class MoECrossAttentionDeg(nn.Module):
    def __init__(
        self,
        dim,
        deg_dim,
        context_dim=None,
        heads=8,
        dim_head=64,
        num_experts=8,
        top_k=2,
        dropout=0.
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.deg_dim = deg_dim
        # print(dim, context_dim, heads, dim_head, dropout)
        self.experts = nn.ModuleList([
            CrossAttention(dim, context_dim, heads, dim_head, dropout)
            for _ in range(num_experts)
        ])

        self.router = nn.Linear(deg_dim, num_experts)

    def forward(self, x, context=None, deg_emb=None):
        """
        x:        (B, T, D)
        context:  (B, S, C) or None
        deg_emb:  (B, deg_dim)
        """
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)

        # ----- routing (degradation-level) -----
        deg_flat = deg_emb.unsqueeze(1).expand(-1, T, -1).reshape(B * T, self.deg_dim)
        logits = self.router(deg_flat)

        topk_logits, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        topk_probs = torch.softmax(topk_logits, dim=-1)  # (B*T, k)

        # ----- expand queries for top-k -----
        x_expanded = x_flat.unsqueeze(1).expand(-1, self.top_k, -1)
        x_expanded = x_expanded.reshape(-1, D)  # (B*T*k, D)

        expert_idx = topk_idx.reshape(-1)        # (B*T*k,)
        expert_prob = topk_probs.reshape(-1)     # (B*T*k,)

        output = torch.zeros_like(x_flat)

        # ----- expert computation -----
        for e in range(self.num_experts):
            mask = expert_idx == e
            if not mask.any():
                continue

            x_e = x_expanded[mask].unsqueeze(1)  # (N, 1, D)

            if context is not None:
                # repeat context to match x_e batch size
                ctx = context.repeat_interleave(T * self.top_k, dim=0)
                ctx_e = ctx[mask]
            else:
                ctx_e = None

            y_e = self.experts[e](x_e, ctx_e).squeeze(1)
            y_e = y_e * expert_prob[mask].unsqueeze(-1)

            token_idx = mask.nonzero(as_tuple=False).squeeze(1) // self.top_k
            output.index_add_(0, token_idx, y_e)

        return output.view(B, T, D)

class HardMoECrossAttentionDeg(nn.Module):
    def __init__(
        self,
        dim, 
        context_dim=None,
        heads=8,
        dim_head=64,
        num_experts=8,
        dropout=0.
    ):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            CrossAttention(dim, context_dim, heads, dim_head, dropout) for _ in range(num_experts)
        ])
    
    def forward(self, x, context=None, deg_emb=None):
        B, T, D = x.shape
        x_flat = x.view(B*T, D)
        deg_id = deg_emb
        deg_id_flat = deg_id.unsqueeze(1).expand(-1, T).reshape(-1)

        output = torch.zeros_like(x_flat, dtype=torch.bfloat16)

        for e in range(self.num_experts):
            mask = deg_id_flat == e
            if not mask.any():
                continue
            
            x_e = x_flat[mask].unsqueeze(1)

            y_e = self.experts[e](x_e).squeeze(1)
            output[mask] = y_e

        return output.view(B, T, D)

class BasicTransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, d_head, dropout=0., context_dim=None, gated_ff=True, checkpoint=True, use_moe=False):
        super().__init__()
        if not use_moe:
            self.attn1 = CrossAttention(query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # is a self-attention
        else:
            self.attn1 = MoECrossAttentionDeg(dim=dim, deg_dim=256, context_dim=context_dim, heads=int(n_heads), dim_head=d_head, num_experts=4, top_k=2, dropout=dropout)
            # self.attn1 = MoECrossAttentionDeg(dim=dim, deg_dim=256, context_dim=context_dim, heads=int(n_heads/2), dim_head=d_head, num_experts=4, top_k=2, dropout=dropout)
        # self.attn1 = HardMoECrossAttentionDeg(dim=dim, context_dim=context_dim, heads=n_heads, dim_head=d_head, num_experts=5, dropout=dropout)
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)                                             # baseline
        # self.ff = HardMoEFeedForwardDeg(dim, mult=4, num_experts=5, dropout=dropout, glu=gated_ff)            # Hard-MoE
        # self.ff = MoEFeedForward(dim, mult=4, num_experts=4, top_k=2, dropout=dropout, glu=gated_ff)          # MoE (pixel-level)
        # self.ff = MoEFeedForward(dim, mult=4, num_experts=8, top_k=2, dropout=dropout, glu=gated_ff)
        # self.ff = MoEFeedForwardDeg(dim, 256, mult=4, num_experts=4, top_k=2, dropout=dropout, glu=gated_ff)  # MoE (deg-level)
        # self.ff = MoEFeedForwardDeg(dim, 256, mult=2, num_experts=4, top_k=2, dropout=dropout, glu=gated_ff)  # MoE (deg-level) preserve the number of parameters
        # self.ff = MoEFeedForwardDegGumbel(dim, 256, mult=4, num_experts=5, dropout=dropout, glu=gated_ff)  # MoE (deg-level) New setting
        if not use_moe:
            self.attn2 = CrossAttention(query_dim=dim, heads=n_heads, context_dim=context_dim, dim_head=d_head, dropout=dropout)  # is self-attn if context is none
        else:
            self.attn2 = MoECrossAttentionDeg(dim=dim, deg_dim=256, context_dim=context_dim, heads=int(n_heads), dim_head=d_head, num_experts=4, top_k=2, dropout=dropout)
            # self.attn2 = MoECrossAttentionDeg(dim=dim, deg_dim=256, context_dim=context_dim, heads=int(n_heads/2), dim_head=d_head, num_experts=4, top_k=2, dropout=dropout)
        # self.attn2 = HardMoECrossAttentionDeg(dim=dim, context_dim=context_dim, heads=n_heads, dim_head=d_head, num_experts=5, dropout=dropout)
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, context=None, deg_emb=None):
        return checkpoint(self._forward, (x, context, deg_emb), self.parameters(), self.checkpoint)

    def _forward(self, x, context=None, deg_emb=None):
        # x = self.attn1(self.norm1(x)) + x
        x = self.attn1(self.norm1(x), deg_emb=deg_emb) + x
        # x = self.attn2(self.norm2(x), context=context) + x
        attn2_out = self.attn2(self.norm2(x), context=context, deg_emb=deg_emb)
        x = x + attn2_out
        # x = self.attn2(self.norm2(x), context=context, deg_emb=deg_emb) + x
        
        # x_attn, sim1 = self.attn1(self.norm1(x))
        # x += x_attn
        # x_attn, sim2 = self.attn2(self.norm2(x), context=context)
        # x += x_attn
        x = self.ff(self.norm3(x), deg_emb=deg_emb) + x
        # return x, sim1, sim2
        # return x, attn2_out
        return x

class SpatialTransformer(nn.Module):
    """
    Transformer block for image-like data.
    First, project the input (aka embedding)
    and reshape to b, t, d.
    Then apply standard transformer action.
    Finally, reshape to image
    """
    def __init__(self, in_channels, n_heads, d_head,
                 depth=1, dropout=0., context_dim=None, use_moe=False):
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = Normalize(in_channels)

        self.proj_in = nn.Conv2d(in_channels,
                                 inner_dim,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)

        self.transformer_blocks = nn.ModuleList(
            [BasicTransformerBlock(inner_dim, n_heads, d_head, dropout=dropout, context_dim=context_dim, checkpoint=False, use_moe=use_moe)
            # [BasicTransformerBlock(inner_dim, n_heads, d_head, dropout=dropout, context_dim=context_dim)
                for d in range(depth)]
        )

        self.proj_out = zero_module(nn.Conv2d(inner_dim,
                                              in_channels,
                                              kernel_size=1,
                                              stride=1,
                                              padding=0))

    def forward(self, x, context=None, deg_emb=None):
        # note: if no context is given, cross-attention defaults to self-attention
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        x = self.proj_in(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        for block in self.transformer_blocks:
            # x, attn_out = block(x, context=context, deg_emb=deg_emb)
            x = block(x, context=context, deg_emb=deg_emb)
        # self.attn_out = attn_out
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        x = self.proj_out(x)
        return x + x_in

class SpatialTransformerCond(nn.Module):
    def __init__(self, in_channels, n_heads, d_head, depth=1, dropout=0., context_dim=None):
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = Normalize(in_channels)

        self.proj_in = nn.Conv2d(in_channels,
                                 inner_dim,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)

        self.proj_context = nn.Conv2d(256, inner_dim, kernel_size=1, stride=1, padding=0)

        self.transformer_blocks = nn.ModuleList(
            [BasicTransformerBlock(inner_dim, n_heads, d_head, dropout=dropout, context_dim=context_dim, checkpoint=False)
            # [BasicTransformerBlock(inner_dim, n_heads, d_head, dropout=dropout, context_dim=context_dim)
                for d in range(depth)]
        )

        self.proj_out = zero_module(nn.Conv2d(inner_dim,
                                              in_channels,
                                              kernel_size=1,
                                              stride=1,
                                              padding=0))

    def forward(self, x, context=None):
        # note: if no context is given, cross-attention defaults to self-attention
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        x = self.proj_in(x)
        x = rearrange(x, 'b c h w -> b (h w) c')

        if context is not None:
            context = self.proj_context(context)
            context = rearrange(context, 'b c h w -> b (h w) c')
        for block in self.transformer_blocks:
            x = block(x, context=context)
            # x, sim1, sim2 = block(x, context=context)
            # print(x.shape, sim1.shape, sim2.shape)
        # self.sim1, self.sim2 = sim1, sim2
        # self.sim2 = sim2
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        x = self.proj_out(x)
        return x + x_in

class Gate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 2)
        )

    def forward(self, x):
        """
        x: (B, dim)
        return: (B, 2) weights for 1D and 2D branches
        """
        return F.softmax(self.net(x), dim=-1)

class BasicTransformerBlock1D2DParallel(nn.Module):
    def __init__(self, dim, n_heads, d_head, dropout=0., context_dim=None, gated_ff=True, checkpoint=True, deg_dim=256):
        super().__init__()
        self.attn1 = CrossAttention(query_dim=dim, heads=n_heads, dim_head=d_head, dropout=dropout)  # Self-Attention
        self.ff = FeedForward(dim, dropout=dropout, glu=gated_ff)
        
        # Parallel Cross-Attentions
        self.attn2 = CrossAttention(query_dim=dim, context_dim=context_dim,
                                    heads=n_heads, dim_head=d_head, dropout=dropout)  # 1D Context (CLIP Global)
        self.attn3 = CrossAttention(query_dim=dim, context_dim=context_dim,
                                    heads=n_heads, dim_head=d_head, dropout=dropout)  # 2D Context (Spatial Map)
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        
        # self.gate = Gate(deg_dim)
        # self.attn_fuse = nn.Linear(2 * dim, dim)
        self.fuse_proj = nn.Linear(dim, dim * 2)
        # self.fuse = nn.Linear(dim * 2, dim)
        
        self.checkpoint = checkpoint

    def forward(self, x, emb_1d=None, emb_2d=None, deg_emb=None, time_emb=None):
        return checkpoint(self._forward, (x, emb_1d, emb_2d, deg_emb, time_emb), self.parameters(), self.checkpoint)

    def _forward(self, x, emb_1d=None, emb_2d=None, deg_emb=None, time_emb=None):
        x = self.attn1(self.norm1(x)) + x
        
        # w = self.gate(deg_emb)
        # w = self.gate(time_emb)     # actually time-emb is t+deg
        # w_1d = w[:, 0].view(-1, 1, 1)  # (B, 1, 1) for broadcasting
        # w_2d = w[:, 1].view(-1, 1, 1)
        
        out_1d = self.attn2(self.norm2(x), context=emb_1d)
        out_2d = self.attn3(self.norm3(x), context=emb_2d)
        # self.global_attention_map = self.attn2.attention_map
        # self.local_attention_map = self.attn3.attention_map
        # print(w_1d.item(), ", ", w_2d.item())
        # importance_1d = w_1d.item() * out_1d.abs().mean().item()
        # importance_2d = w_2d.item() * out_2d.abs().mean().item()
        # importance_1d_norm = importance_1d / (importance_1d + importance_2d)
        # importance_2d_norm = importance_2d / (importance_1d + importance_2d)
        # print(importance_1d_norm, ", ", importance_2d_norm)
        # print(w_1d.item() * out_1d.mean().item(), ", ", w_2d.item() * out_2d.mean().item())
        # x = x + w_1d * out_1d + w_2d * out_2d                          # version1: only two weight
        # x = x + self.attn_fuse(torch.cat([out_1d, out_2d], dim=-1))    # version2: a linear layer to fuse two outputs
        weights = self.fuse_proj(x)
        weights = weights.view(*out_1d.shape, 2)
        weights = torch.softmax(weights, dim=-1)
        w_1d = weights[..., 0]
        w_2d = weights[..., 1]
        x = x + w_1d * out_1d + w_2d * out_2d
        # x = x + self.fuse(torch.cat([w_1d * out_1d, w_2d * out_2d], dim=-1))
        
        x = self.ff(self.norm4(x)) + x
        return x

class SpatialTransformerCond1D2DParallel(nn.Module):
    def __init__(self, in_channels, n_heads, d_head, depth=1, dropout=0., context_dim=None, deg_dim=256):
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head
        self.norm = Normalize(in_channels)

        self.proj_in = nn.Conv2d(in_channels,
                                 inner_dim,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)

        # Projection for 2D spatial context map
        # self.proj_context = nn.Conv2d(context_dim, inner_dim, kernel_size=1, stride=1, padding=0)

        self.transformer_blocks = nn.ModuleList(
            [BasicTransformerBlock1D2DParallel(inner_dim, n_heads, d_head, dropout=dropout, context_dim=context_dim, checkpoint=False, deg_dim=deg_dim)
                for d in range(depth)]
        )

        self.proj_out = zero_module(nn.Conv2d(inner_dim,
                                              in_channels,
                                              kernel_size=1,
                                              stride=1,
                                              padding=0))

    def forward(self, x, emb_1d=None, emb_2d=None, deg_emb=None, time_emb=None):
        """
        x: (B, C, H, W) Input Feature
        emb_1d: (B, 1, 512) Global CLIP embedding
        emb_2d: (B, context_dim, H, W) Spatial Degradation Map
        deg_emb: (B, deg_dim) specific degradation embedding (e.g. prompt/one-hot)
        """
        b, c, h, w = x.shape
        x_in = x
        x = self.norm(x)
        x = self.proj_in(x)
        x = rearrange(x, 'b c h w -> b (h w) c')

        if emb_2d is not None:
            # emb_2d = self.proj_context(emb_2d)
            emb_2d = rearrange(emb_2d, 'b c h w -> b (h w) c')
            
        for block in self.transformer_blocks:
            x = block(x, emb_1d=emb_1d, emb_2d=emb_2d, deg_emb=deg_emb, time_emb=time_emb)
            
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        x = self.proj_out(x)
        return x + x_in