"""OptiRAG: Full model assembly combining vision encoder, perceiver, cross-attention, and LLM.

Flamingo-style architecture: frozen SigLIP -> Perceiver Resampler -> Projection ->
Gated Cross-Attention injected into LoRA-adapted Qwen3-8B-Instruct.

Supports both bf16 full-precision (recommended for 80+GB VRAM) and 4-bit QLoRA modes.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .vision_encoder import FrozenSigLIPEncoder
from .perceiver_resampler import PerceiverResampler
from .gated_cross_attention import GatedCrossAttentionInjector


class OptiRAGModel(nn.Module):
    """Full OptiRAG model with Flamingo-style visual injection.

    Components:
    - Frozen SigLIP vision encoder
    - Trainable Perceiver Resampler (compresses 729 -> 64 visual tokens)
    - Trainable Linear Projection (1152 -> 4096 dim)
    - Trainable Gated Cross-Attention blocks (injected every N layers)
    - LoRA-adapted Qwen3-8B-Instruct backbone (bf16 or 4-bit QLoRA)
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
            num_latents=config.get("num_latents", 64),
            num_layers=config.get("perceiver_layers", 6),
            num_heads=config.get("perceiver_heads", 16),
            head_dim=vis_dim // config.get("perceiver_heads", 16),
            ff_mult=config.get("perceiver_ff_mult", 4),
        )

        llm_hidden = config.get("llm_hidden_size", 4096)
        self.visual_projection = nn.Linear(vis_dim, llm_hidden, bias=False)

        self.llm, self.tokenizer = self._load_llm(config)

        num_layers = self.llm.config.num_hidden_layers
        self.xattn_injector = GatedCrossAttentionInjector(
            model=self.llm,
            hidden_size=llm_hidden,
            num_heads=config.get("xattn_heads", 32),
            head_dim=config.get("xattn_head_dim", 128),
            ff_mult=config.get("xattn_ff_mult", 4),
            cross_attn_every_n_layers=config.get("xattn_every_n_layers", 4),
            num_layers=num_layers,
        )
        self.xattn_blocks = self.xattn_injector.get_blocks()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vision_encoder = self.vision_encoder.to(device)
        self.perceiver = self.perceiver.to(device).to(torch.bfloat16)
        self.visual_projection = self.visual_projection.to(device).to(torch.bfloat16)
        self.xattn_blocks = self.xattn_blocks.to(device).to(torch.bfloat16)

    def _load_llm(self, config: dict):
        """Load Qwen3-8B-Instruct with LoRA.

        Supports two modes controlled by config['load_in_4bit']:
        - False (default): bf16 full precision + LoRA (recommended for >=80GB VRAM)
        - True: 4-bit NF4 QLoRA (for constrained VRAM)
        """
        use_4bit = config.get("load_in_4bit", False)

        load_kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": {"": 0},
            "attn_implementation": "eager",
        }

        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["quantization_config"] = bnb_config

        llm = AutoModelForCausalLM.from_pretrained(config["llm_path"], **load_kwargs)

        tokenizer = AutoTokenizer.from_pretrained(
            config["llm_path"],
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if use_4bit:
            llm = prepare_model_for_kbit_training(
                llm,
                use_gradient_checkpointing=config.get("gradient_checkpointing", True),
            )
        elif config.get("gradient_checkpointing", True):
            llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        lora_config = LoraConfig(
            r=config.get("lora_r", 16),
            lora_alpha=config.get("lora_alpha", 32),
            lora_dropout=config.get("lora_dropout", 0.05),
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            bias="none",
            task_type="CAUSAL_LM",
        )
        llm = get_peft_model(llm, lora_config)

        return llm, tokenizer

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode images through SigLIP -> Perceiver -> Projection.

        Args:
            pixel_values: [N, 3, 384, 384] (N can be > batch_size for multiple images)
        Returns:
            [N, num_latents, llm_hidden_size] projected visual tokens
        """
        visual_features = self.vision_encoder(pixel_values)
        visual_features = visual_features.to(self.perceiver.latent_queries.dtype)
        resampled = self.perceiver(visual_features)
        projected = self.visual_projection(resampled)
        return projected

    def get_text_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get text token embeddings from the LLM's embedding layer.

        Used as ground truth for the alignment loss.
        """
        base_model = self.llm.get_base_model()
        if hasattr(base_model, "model"):
            embed = base_model.model.embed_tokens
        else:
            embed = base_model.embed_tokens
        return embed(input_ids)

    def forward_llm_with_xattn(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        visual_tokens: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict:
        """Run LLM forward with cross-attention injection at designated layers.

        Instead of modifying the HuggingFace model code, we manually iterate
        through decoder layers and inject cross-attention after designated ones.
        """
        base_model = self.llm.get_base_model()
        lm_model = base_model
        if hasattr(lm_model, "model"):
            inner_model = lm_model.model
        else:
            inner_model = lm_model

        inputs_embeds = inner_model.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        cache_position = torch.arange(seq_len, device=device)
        position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)

        position_embeddings = inner_model.rotary_emb(hidden_states, position_ids)

        causal_mask = self._make_causal_mask(
            batch_size, seq_len, device, hidden_states.dtype
        )

        for layer_idx, decoder_layer in enumerate(inner_model.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=False,
                cache_position=cache_position,
            )

            xattn_block = self.xattn_injector.get_block_for_layer(layer_idx)
            if xattn_block is not None and visual_tokens is not None:
                hidden_states = xattn_block(hidden_states, visual_tokens)

        hidden_states = inner_model.norm(hidden_states)

        logits = lm_model.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return {
            "loss": loss,
            "logits": logits,
            "hidden_states": hidden_states,
        }

    def _make_causal_mask(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Create a standard causal attention mask."""
        mask = torch.full(
            (batch_size, 1, seq_len, seq_len),
            float("-inf"),
            device=device,
            dtype=dtype,
        )
        mask = torch.triu(mask, diagonal=1)
        return mask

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
        """Full forward pass computing all three losses.

        Returns dict with loss, loss_answer, loss_align, loss_contrast,
        logits, visual_tokens, neg_visual_tokens.
        """
        visual_tokens = None
        if evidence_pixels is not None and evidence_pixels.numel() > 0:
            visual_tokens = self.encode_images(evidence_pixels)

        neg_visual_tokens = None
        if neg_pixels is not None and neg_pixels.numel() > 0:
            neg_visual_tokens = self.encode_images(neg_pixels)

        batched_visual = None
        if visual_tokens is not None and ev_counts is not None:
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

        llm_out = self.forward_llm_with_xattn(
            input_ids=input_ids,
            attention_mask=attention_mask,
            visual_tokens=batched_visual,
            labels=labels,
        )

        return {
            "loss_answer": llm_out["loss"],
            "logits": llm_out["logits"],
            "hidden_states": llm_out["hidden_states"],
            "visual_tokens": visual_tokens,
            "neg_visual_tokens": neg_visual_tokens,
            "batched_visual": batched_visual,
            "ev_counts": ev_counts,
            "neg_counts": neg_counts,
        }

    def get_trainable_params(self) -> list[nn.Parameter]:
        """Collect all trainable parameters for the optimizer."""
        params = []
        for p in self.perceiver.parameters():
            params.append(p)
        for p in self.visual_projection.parameters():
            params.append(p)
        for p in self.xattn_blocks.parameters():
            params.append(p)
        for p in self.llm.parameters():
            if p.requires_grad:
                params.append(p)
        return params

    def get_param_groups(self, lr: float, weight_decay: float = 0.01) -> list[dict]:
        """Get parameter groups with separate learning rates."""
        no_decay = {"bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight"}

        xattn_params_decay = []
        xattn_params_no_decay = []
        for name, p in self.xattn_blocks.named_parameters():
            if any(nd in name for nd in no_decay):
                xattn_params_no_decay.append(p)
            else:
                xattn_params_decay.append(p)

        perceiver_params_decay = []
        perceiver_params_no_decay = []
        for name, p in self.perceiver.named_parameters():
            if any(nd in name for nd in no_decay):
                perceiver_params_no_decay.append(p)
            else:
                perceiver_params_decay.append(p)

        proj_params = list(self.visual_projection.parameters())

        lora_params = [p for p in self.llm.parameters() if p.requires_grad]

        return [
            {"params": xattn_params_decay, "lr": lr, "weight_decay": weight_decay},
            {"params": xattn_params_no_decay, "lr": lr, "weight_decay": 0.0},
            {"params": perceiver_params_decay, "lr": lr, "weight_decay": weight_decay},
            {"params": perceiver_params_no_decay, "lr": lr, "weight_decay": 0.0},
            {"params": proj_params, "lr": lr, "weight_decay": weight_decay},
            {"params": lora_params, "lr": lr * 0.5, "weight_decay": weight_decay},
        ]
