"""Gated Cross-Attention Block for injecting visual information into LLM layers.

Based on the Flamingo paper (Alayrac et al., 2022). Each block performs cross-attention
from LLM hidden states (queries) to visual tokens (keys/values), with a learnable
tanh gate initialized to zero for stable training.
"""

import torch
import torch.nn as nn
from einops import rearrange


class GatedCrossAttentionBlock(nn.Module):
    """A single gated cross-attention block inserted after a decoder layer.

    Architecture: LayerNorm -> CrossAttention -> tanh(gate) -> residual -> FFN

    The gate is initialized to 0 so the model initially behaves identically
    to the original LLM, then gradually learns to incorporate visual features.
    """

    def __init__(
        self,
        hidden_size: int = 4096,
        num_heads: int = 32,
        head_dim: int = 128,
        ff_mult: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim

        self.xattn_norm = nn.LayerNorm(hidden_size)
        self.kv_norm = nn.LayerNorm(hidden_size)

        self.q_proj = nn.Linear(hidden_size, inner_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, inner_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, inner_dim, bias=False)
        self.o_proj = nn.Linear(inner_dim, hidden_size, bias=False)

        self.attn_gate = nn.Parameter(torch.zeros(1))

        self.ff_norm = nn.LayerNorm(hidden_size)
        ff_inner = hidden_size * ff_mult
        self.ff_gate_proj = nn.Linear(hidden_size, ff_inner, bias=False)
        self.ff_up_proj = nn.Linear(hidden_size, ff_inner, bias=False)
        self.ff_down_proj = nn.Linear(ff_inner, hidden_size, bias=False)
        self.ff_act = nn.SiLU()

        self.ff_gate = nn.Parameter(torch.zeros(1))

        self.scale = head_dim ** -0.5

    def forward(
        self,
        hidden_states: torch.Tensor,
        visual_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: [B, seq_len, hidden_size] from the decoder layer
            visual_tokens: [B, num_visual, hidden_size] projected visual features
        Returns:
            [B, seq_len, hidden_size] with visual information gated in
        """
        residual = hidden_states

        normed_hidden = self.xattn_norm(hidden_states)
        normed_visual = self.kv_norm(visual_tokens)

        q = rearrange(self.q_proj(normed_hidden), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.k_proj(normed_visual), "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.v_proj(normed_visual), "b n (h d) -> b h n d", h=self.num_heads)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.o_proj(out)

        hidden_states = residual + self.attn_gate.tanh() * out

        residual = hidden_states
        normed = self.ff_norm(hidden_states)
        ff_out = self.ff_down_proj(self.ff_act(self.ff_gate_proj(normed)) * self.ff_up_proj(normed))
        hidden_states = residual + self.ff_gate.tanh() * ff_out

        return hidden_states


class GatedCrossAttentionInjector:
    """Creates and manages cross-attention blocks for designated LLM layers."""

    def __init__(
        self,
        model: nn.Module,
        hidden_size: int = 4096,
        num_heads: int = 32,
        head_dim: int = 128,
        ff_mult: int = 4,
        cross_attn_every_n_layers: int = 4,
        num_layers: int = 36,
        **kwargs,
    ):
        self.xattn_blocks = nn.ModuleList()
        self.layer_indices = []

        for layer_idx in range(0, num_layers, cross_attn_every_n_layers):
            block = GatedCrossAttentionBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                head_dim=head_dim,
                ff_mult=ff_mult,
            )
            self.xattn_blocks.append(block)
            self.layer_indices.append(layer_idx)

    def get_blocks(self) -> nn.ModuleList:
        return self.xattn_blocks

    def get_block_for_layer(self, layer_idx: int):
        if layer_idx in self.layer_indices:
            block_idx = self.layer_indices.index(layer_idx)
            return self.xattn_blocks[block_idx]
        return None
