"""PrefixOptiRAG: visual prefix model with frozen LLM.

Frozen LLM + frozen SigLIP. Only trains:
- Perceiver Resampler (compresses visual tokens)
- MLP projector (maps to LLM embedding space)
Visual tokens are prepended as soft prefix to the text input embeddings.
Uses ITC (Image-Text Contrastive) loss to force query tokens into LLM-comprehensible embeddings.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.model.vision_encoder import FrozenSigLIPEncoder
from src.model.perceiver_resampler import PerceiverResampler


class VisualProjectorMLP(nn.Module):
    """Two-layer MLP to project visual tokens into LLM embedding space."""

    def __init__(self, vis_dim: int, llm_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vis_dim, llm_dim, bias=False),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PrefixOptiRAGModel(nn.Module):
    """Visual prefix model with fully frozen LLM.

    Architecture:
        Image -> SigLIP (frozen) -> Perceiver (trainable) -> MLP (trainable)
        -> [visual_prefix_tokens ; text_input_tokens] -> LLM (frozen) -> output

    Trainable: Perceiver (~67M) + MLP (~33M) = ~100M total
    Frozen: SigLIP (~400M) + Qwen3-8B (~8.2B)
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        self.vision_encoder = FrozenSigLIPEncoder(
            model_path=config["siglip_path"],
        )
        vis_dim = self.vision_encoder.hidden_size

        self.perceiver = PerceiverResampler(
            dim=vis_dim,
            num_latents=config.get("num_latents", 32),
            num_layers=config.get("perceiver_layers", 4),
            num_heads=config.get("perceiver_heads", 16),
            head_dim=vis_dim // config.get("perceiver_heads", 16),
            ff_mult=config.get("perceiver_ff_mult", 4),
        )

        llm_hidden = config.get("llm_hidden_size", 4096)
        self.visual_projector = VisualProjectorMLP(vis_dim, llm_hidden)

        self.llm, self.tokenizer = self._load_llm(config)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vision_encoder = self.vision_encoder.to(device)
        self.perceiver = self.perceiver.to(device).to(torch.bfloat16)
        self.visual_projector = self.visual_projector.to(device).to(torch.bfloat16)

    def _load_llm(self, config: dict):
        """Load Qwen3-8B fully frozen."""
        llm = AutoModelForCausalLM.from_pretrained(
            config["llm_path"],
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="eager",
        )

        for param in llm.parameters():
            param.requires_grad = False

        tokenizer = AutoTokenizer.from_pretrained(
            config["llm_path"],
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        return llm, tokenizer

    def _get_inner_model(self):
        """Navigate to the inner Qwen3Model (which has embed_tokens)."""
        m = self.llm
        if hasattr(m, "model") and hasattr(m.model, "embed_tokens"):
            return m.model
        if hasattr(m, "embed_tokens"):
            return m
        raise AttributeError(f"Cannot find embed_tokens in {type(m)}")

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Image -> SigLIP -> Perceiver -> MLP -> prefix tokens.

        Returns:
            [N, num_latents, llm_hidden] visual prefix tokens
        """
        visual_features = self.vision_encoder(pixel_values)
        visual_features = visual_features.to(self.perceiver.latent_queries.dtype)
        resampled = self.perceiver(visual_features)
        projected = self.visual_projector(resampled)
        return projected

    def get_text_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get LLM embedding for ITC loss."""
        inner = self._get_inner_model()
        return inner.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        evidence_pixels: torch.Tensor | None = None,
        neg_pixels: torch.Tensor | None = None,
        highlighted_ids: torch.Tensor | None = None,
        highlighted_mask: torch.Tensor | None = None,
        ev_counts: list[int] | None = None,
        neg_counts: list[int] | None = None,
        **kwargs,
    ) -> dict:
        inner = self._get_inner_model()
        text_embeds = inner.embed_tokens(input_ids)
        B, T, D = text_embeds.shape

        visual_tokens = None
        neg_visual_tokens = None
        batched_visual = None

        if evidence_pixels is not None and evidence_pixels.numel() > 0:
            visual_tokens = self.encode_images(evidence_pixels)

            if ev_counts is not None:
                batched_parts = []
                offset = 0
                for cnt in ev_counts:
                    if cnt > 0:
                        chunk = visual_tokens[offset:offset + cnt]
                        pooled = chunk.mean(dim=0, keepdim=True)
                        batched_parts.append(pooled)
                        offset += cnt
                    else:
                        dummy = torch.zeros(
                            1, visual_tokens.shape[1], visual_tokens.shape[2],
                            device=visual_tokens.device, dtype=visual_tokens.dtype,
                        )
                        batched_parts.append(dummy)
                batched_visual = torch.cat(batched_parts, dim=0)
            else:
                batched_visual = visual_tokens.mean(dim=0, keepdim=True).expand(B, -1, -1)

            prefix_len = batched_visual.shape[1]
            inputs_embeds = torch.cat([batched_visual, text_embeds], dim=1)

            prefix_attn = torch.ones(B, prefix_len, device=attention_mask.device, dtype=attention_mask.dtype)
            full_attention_mask = torch.cat([prefix_attn, attention_mask], dim=1)

            if labels is not None:
                prefix_labels = torch.full((B, prefix_len), -100, device=labels.device, dtype=labels.dtype)
                full_labels = torch.cat([prefix_labels, labels], dim=1)
            else:
                full_labels = None
        else:
            inputs_embeds = text_embeds
            full_attention_mask = attention_mask
            full_labels = labels

        if neg_pixels is not None and neg_pixels.numel() > 0:
            neg_visual_tokens = self.encode_images(neg_pixels)

        with torch.no_grad():
            outputs = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=full_attention_mask,
                labels=full_labels,
            )

        loss_answer = outputs.loss
        logits = outputs.logits

        return {
            "loss_answer": loss_answer,
            "logits": logits,
            "hidden_states": None,
            "visual_tokens": visual_tokens,
            "neg_visual_tokens": neg_visual_tokens,
            "batched_visual": batched_visual,
            "ev_counts": ev_counts,
            "neg_counts": neg_counts,
        }

    def get_trainable_params(self) -> list[nn.Parameter]:
        params = []
        for p in self.perceiver.parameters():
            params.append(p)
        for p in self.visual_projector.parameters():
            params.append(p)
        return params

    def get_param_groups(self, lr: float, weight_decay: float = 0.01) -> list[dict]:
        no_decay = {"bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight"}

        decay_params = []
        no_decay_params = []
        for name, p in self.perceiver.named_parameters():
            if any(nd in name for nd in no_decay):
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        for name, p in self.visual_projector.named_parameters():
            if any(nd in name for nd in no_decay):
                no_decay_params.append(p)
            else:
                decay_params.append(p)

        return [
            {"params": decay_params, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay_params, "lr": lr, "weight_decay": 0.0},
        ]
