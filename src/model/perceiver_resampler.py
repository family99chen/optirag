"""Perceiver Resampler: compress variable-length visual tokens to fixed-length latents.

Based on the Flamingo paper (Alayrac et al., 2022). Uses learned latent queries
that cross-attend to visual features, producing a fixed set of visual tokens.
"""

import torch
import torch.nn as nn
from einops import rearrange


class PerceiverAttention(nn.Module):
    """Cross- or self-attention block used within the Perceiver Resampler."""

    def __init__(self, dim: int, num_heads: int = 16, head_dim: int = 64):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim
        self.scale = head_dim ** -0.5

        self.q_proj = nn.Linear(dim, inner_dim, bias=False)
        self.k_proj = nn.Linear(dim, inner_dim, bias=False)
        self.v_proj = nn.Linear(dim, inner_dim, bias=False)
        self.o_proj = nn.Linear(inner_dim, dim, bias=False)

        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)

    def forward(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query: [B, N_q, D]
            kv: [B, N_kv, D]
        Returns:
            [B, N_q, D]
        """
        B, Nq, _ = query.shape

        q = rearrange(self.q_proj(query), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.k_proj(kv), "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.v_proj(kv), "b n (h d) -> b h n d", h=self.num_heads)

        q = self.q_norm(q)
        k = self.k_norm(k)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v)

        out = rearrange(out, "b h n d -> b n (h d)")
        return self.o_proj(out)


class PerceiverResamplerLayer(nn.Module):
    """One layer of the Perceiver Resampler: cross-attention + self-attention + FFN."""

    def __init__(self, dim: int, num_heads: int = 16, head_dim: int = 64, ff_mult: int = 4):
        super().__init__()
        self.cross_attn_norm = nn.LayerNorm(dim)
        self.cross_kv_norm = nn.LayerNorm(dim)
        self.cross_attn = PerceiverAttention(dim, num_heads, head_dim)

        self.self_attn_norm = nn.LayerNorm(dim)
        self.self_attn = PerceiverAttention(dim, num_heads, head_dim)

        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Linear(dim * ff_mult, dim),
        )

    def forward(
        self,
        latents: torch.Tensor,
        visual_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            latents: [B, N_latent, D]
            visual_tokens: [B, N_vis, D]
        Returns:
            [B, N_latent, D]
        """
        latents = latents + self.cross_attn(
            self.cross_attn_norm(latents),
            self.cross_kv_norm(visual_tokens),
        )
        latents = latents + self.self_attn(
            self.self_attn_norm(latents),
            self.self_attn_norm(latents),
        )
        latents = latents + self.ff(self.ff_norm(latents))
        return latents


class PerceiverResampler(nn.Module):
    """Perceiver Resampler that compresses visual tokens to fixed-length latents.

    Takes SigLIP output [B, 729, 1152] and produces [B, num_latents, dim].
    """

    def __init__(
        self,
        dim: int = 1152,
        num_latents: int = 64,
        num_layers: int = 6,
        num_heads: int = 16,
        head_dim: int = 72,
        ff_mult: int = 4,
    ):
        super().__init__()
        self.num_latents = num_latents

        self.latent_queries = nn.Parameter(torch.randn(num_latents, dim) * 0.02)
        self.input_norm = nn.LayerNorm(dim)

        self.layers = nn.ModuleList([
            PerceiverResamplerLayer(dim, num_heads, head_dim, ff_mult)
            for _ in range(num_layers)
        ])

        self.output_norm = nn.LayerNorm(dim)

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            visual_tokens: [B, N_vis, D] from SigLIP (e.g. [B, 729, 1152])
        Returns:
            [B, num_latents, D] compressed visual tokens (e.g. [B, 64, 1152])
        """
        B = visual_tokens.shape[0]
        visual_tokens = self.input_norm(visual_tokens)

        latents = self.latent_queries.unsqueeze(0).expand(B, -1, -1)

        for layer in self.layers:
            latents = layer(latents, visual_tokens)

        return self.output_norm(latents)
