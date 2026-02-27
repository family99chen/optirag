"""Frozen SigLIP Vision Encoder wrapper for extracting patch-level visual features."""

import torch
import torch.nn as nn
from transformers import SiglipVisionModel, SiglipImageProcessor


class FrozenSigLIPEncoder(nn.Module):
    """Wraps SigLIP vision model as a frozen feature extractor.

    Outputs patch tokens (no CLS token in SigLIP) of shape [B, 729, 1152].
    All parameters are frozen and inference runs in fp16 with torch.no_grad().
    """

    def __init__(self, model_path: str = "google/siglip-so400m-patch14-384"):
        super().__init__()
        self.vision_model = SiglipVisionModel.from_pretrained(
            model_path, torch_dtype=torch.float16
        )
        self.processor = SiglipImageProcessor.from_pretrained(model_path)

        for param in self.vision_model.parameters():
            param.requires_grad = False

        self.vision_model.eval()

    @property
    def hidden_size(self) -> int:
        return self.vision_model.config.hidden_size

    @property
    def image_size(self) -> int:
        return self.vision_model.config.image_size

    def get_processor(self):
        return self.processor

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: [B, 3, 384, 384] preprocessed image tensors
        Returns:
            [B, 729, 1152] patch-level visual features
        """
        pixel_values = pixel_values.to(
            device=self.vision_model.device,
            dtype=self.vision_model.dtype,
        )
        outputs = self.vision_model(pixel_values=pixel_values)
        return outputs.last_hidden_state.float()

    def train(self, mode: bool = True):
        """Override to keep vision model always in eval mode."""
        super().train(mode)
        self.vision_model.eval()
        return self
