"""Losses for PrefixOptiRAG.

L_answer:   Cross-entropy on answer tokens (computed inside the model forward)
L_itc:      Image-Text Contrastive loss (BLIP-2 style, per-query max similarity)
L_contrast: InfoNCE with hard negatives (reused from main losses)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ITCLoss(nn.Module):
    """Image-Text Contrastive loss (BLIP-2 style).

    For each (image, text) pair in the batch:
    - Compute cosine similarity between each of the N visual query tokens
      and the text representation
    - Take the MAX similarity across N queries -> this is the pair's score
    - Apply symmetric InfoNCE across the batch

    This encourages each query token to specialize on different aspects,
    and produces visual tokens that live in the LLM's embedding space.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / temperature)))

    def forward(
        self,
        visual_tokens: torch.Tensor,
        text_embeddings: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        ev_counts: list[int] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            visual_tokens: [N_total, num_queries, D] from perceiver+projection
            text_embeddings: [B, seq_len, D] from LLM embedding layer
            text_mask: [B, seq_len] mask for valid text tokens
            ev_counts: per-sample evidence image counts (to pool multiple images)
        Returns:
            scalar ITC loss
        """
        if visual_tokens is None or text_embeddings is None:
            return torch.tensor(0.0, device=text_embeddings.device if text_embeddings is not None else "cpu")

        visual_tokens = visual_tokens.float()
        text_embeddings = text_embeddings.float()

        if text_mask is not None:
            mask_expanded = text_mask.unsqueeze(-1).float()
            text_sum = (text_embeddings * mask_expanded).sum(dim=1)
            text_count = mask_expanded.sum(dim=1).clamp(min=1.0)
            text_pooled = text_sum / text_count
        else:
            text_pooled = text_embeddings.mean(dim=1)

        text_pooled = F.normalize(text_pooled, dim=-1)
        B = text_pooled.shape[0]

        visual_per_sample = []
        if ev_counts is not None:
            offset = 0
            for cnt in ev_counts:
                if cnt > 0:
                    chunk = visual_tokens[offset:offset + cnt]
                    pooled = chunk.mean(dim=0)
                    visual_per_sample.append(pooled)
                    offset += cnt
                else:
                    N, D = visual_tokens.shape[1], visual_tokens.shape[2]
                    visual_per_sample.append(torch.zeros(N, D, device=visual_tokens.device))
        else:
            for i in range(min(B, visual_tokens.shape[0])):
                visual_per_sample.append(visual_tokens[i])

        while len(visual_per_sample) < B:
            N, D = visual_tokens.shape[1], visual_tokens.shape[2]
            visual_per_sample.append(torch.zeros(N, D, device=visual_tokens.device))

        vis_queries = torch.stack(visual_per_sample[:B], dim=0)
        vis_queries = F.normalize(vis_queries, dim=-1)

        logit_scale = self.logit_scale.exp().clamp(max=100.0)

        sim_q2t = torch.einsum("b n d, c d -> b n c", vis_queries, text_pooled)
        sim_i2t, _ = sim_q2t.max(dim=1)
        sim_i2t = sim_i2t * logit_scale

        sim_t2q = torch.einsum("c d, b n d -> c b n", text_pooled, vis_queries)
        sim_t2i, _ = sim_t2q.max(dim=2)
        sim_t2i = sim_t2i * logit_scale

        targets = torch.arange(B, device=vis_queries.device)
        loss_i2t = F.cross_entropy(sim_i2t, targets)
        loss_t2i = F.cross_entropy(sim_t2i, targets)

        return (loss_i2t + loss_t2i) / 2


class PrefixOptiRAGLoss(nn.Module):
    """Combined loss for prefix model: L_answer + alpha * L_itc.

    Uses ITC instead of simple cosine alignment.
    Drops L_contrast (ITC already provides contrastive signal via batch negatives).
    """

    def __init__(self, alpha: float = 1.0, temperature: float = 0.07):
        super().__init__()
        self.alpha = alpha
        self.itc_loss = ITCLoss(temperature=temperature)

    def forward(
        self,
        model_output: dict,
        model: nn.Module,
        highlighted_ids: torch.Tensor | None = None,
        highlighted_mask: torch.Tensor | None = None,
    ) -> dict:
        loss_answer = model_output.get("loss_answer")
        if loss_answer is None:
            loss_answer = torch.tensor(0.0, device=next(model.parameters()).device)

        loss_itc = torch.tensor(0.0, device=loss_answer.device)

        visual_tokens = model_output.get("visual_tokens")

        if highlighted_ids is not None and visual_tokens is not None:
            with torch.no_grad():
                text_embeds = model.get_text_embeddings(highlighted_ids)
            text_embeds = text_embeds.detach()

            loss_itc = self.itc_loss(
                visual_tokens=visual_tokens,
                text_embeddings=text_embeds,
                text_mask=highlighted_mask,
                ev_counts=model_output.get("ev_counts"),
            )

        total_loss = loss_answer + self.alpha * loss_itc

        return {
            "total_loss": total_loss,
            "loss_answer": loss_answer,
            "loss_align": loss_itc,
            "loss_contrast": torch.tensor(0.0, device=loss_answer.device),
        }
