"""Three training losses for OptiRAG.

L_answer:   Cross-entropy on answer tokens (computed inside the model forward)
L_align:    Cosine similarity between pooled visual tokens and highlighted evidence embeddings
L_contrast: InfoNCE contrastive loss between visual tokens and positive/negative text pairs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AlignmentLoss(nn.Module):
    """Visual-text alignment loss.

    Computes 1 - cosine_similarity between pooled visual tokens
    and pooled highlighted evidence token embeddings.

    The visual tokens come from the Perceiver Resampler output (projected),
    and the text embeddings come from the LLM's frozen embedding layer applied
    to the highlighted evidence token IDs.
    """

    def forward(
        self,
        visual_tokens: torch.Tensor,
        text_embeddings: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            visual_tokens: [B, num_latents, D] from perceiver + projection
            text_embeddings: [B, seq_len, D] from LLM embedding layer
            text_mask: [B, seq_len] mask for valid text tokens
        Returns:
            scalar loss
        """
        visual_tokens = visual_tokens.float()
        text_embeddings = text_embeddings.float()

        visual_pooled = visual_tokens.mean(dim=1)

        if text_mask is not None:
            mask_expanded = text_mask.unsqueeze(-1).float()
            text_sum = (text_embeddings * mask_expanded).sum(dim=1)
            text_count = mask_expanded.sum(dim=1).clamp(min=1.0)
            text_pooled = text_sum / text_count
        else:
            text_pooled = text_embeddings.mean(dim=1)

        visual_pooled = F.normalize(visual_pooled, dim=-1)
        text_pooled = F.normalize(text_pooled, dim=-1)

        cosine_sim = (visual_pooled * text_pooled).sum(dim=-1)
        loss = (1.0 - cosine_sim).mean()

        return loss


class ContrastiveLoss(nn.Module):
    """InfoNCE contrastive loss for visual-text alignment.

    Positive pairs: visual tokens from evidence sections
    Negative pairs: visual tokens from non-evidence sections (hard negatives)
                   + visual tokens from other papers' sections (easy negatives, from batch)
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        visual_tokens: torch.Tensor,
        neg_visual_tokens: torch.Tensor | None,
        text_embeddings: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        ev_counts: list[int] | None = None,
        neg_counts: list[int] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            visual_tokens: [N_pos, num_latents, D] positive visual features
            neg_visual_tokens: [N_neg, num_latents, D] negative visual features
            text_embeddings: [B, seq_len, D] highlighted evidence text embeddings
            text_mask: [B, seq_len] mask
            ev_counts: per-sample evidence image counts
            neg_counts: per-sample negative image counts
        Returns:
            scalar InfoNCE loss
        """
        if visual_tokens is None or text_embeddings is None:
            return torch.tensor(0.0, device=text_embeddings.device if text_embeddings is not None else "cpu")

        visual_tokens = visual_tokens.float()
        text_embeddings = text_embeddings.float()
        if neg_visual_tokens is not None:
            neg_visual_tokens = neg_visual_tokens.float()

        if text_mask is not None:
            mask_expanded = text_mask.unsqueeze(-1).float()
            text_sum = (text_embeddings * mask_expanded).sum(dim=1)
            text_count = mask_expanded.sum(dim=1).clamp(min=1.0)
            text_anchors = text_sum / text_count
        else:
            text_anchors = text_embeddings.mean(dim=1)

        text_anchors = F.normalize(text_anchors, dim=-1)

        pos_pooled = visual_tokens.mean(dim=1)
        pos_pooled = F.normalize(pos_pooled, dim=-1)

        B = text_anchors.shape[0]

        pos_per_sample = []
        offset = 0
        if ev_counts is not None:
            for cnt in ev_counts:
                if cnt > 0:
                    chunk = pos_pooled[offset:offset + cnt].mean(dim=0)
                    pos_per_sample.append(chunk)
                    offset += cnt
                else:
                    pos_per_sample.append(torch.zeros_like(text_anchors[0]))
        else:
            pos_per_sample = [pos_pooled[i] for i in range(min(B, pos_pooled.shape[0]))]

        if len(pos_per_sample) < B:
            for _ in range(B - len(pos_per_sample)):
                pos_per_sample.append(torch.zeros_like(text_anchors[0]))

        pos_features = torch.stack(pos_per_sample[:B], dim=0)
        pos_features = F.normalize(pos_features, dim=-1)

        neg_features_list = []
        if neg_visual_tokens is not None and neg_visual_tokens.numel() > 0:
            neg_pooled = neg_visual_tokens.mean(dim=1)
            neg_pooled = F.normalize(neg_pooled, dim=-1)
            neg_features_list.append(neg_pooled)

        in_batch_negs = []
        for i in range(B):
            for j in range(B):
                if i != j:
                    in_batch_negs.append(pos_features[j])
        if in_batch_negs:
            in_batch_neg_tensor = torch.stack(in_batch_negs, dim=0)
            neg_features_list.append(in_batch_neg_tensor)

        if not neg_features_list:
            return torch.tensor(0.0, device=text_anchors.device)

        all_negatives = torch.cat(neg_features_list, dim=0)

        loss = torch.tensor(0.0, device=text_anchors.device)
        for i in range(B):
            anchor = text_anchors[i]
            pos = pos_features[i]

            pos_sim = (anchor * pos).sum() / self.temperature
            neg_sims = torch.matmul(all_negatives, anchor) / self.temperature

            all_sims = torch.cat([pos_sim.unsqueeze(0), neg_sims], dim=0)
            target = torch.zeros(1, dtype=torch.long, device=anchor.device)
            loss = loss + F.cross_entropy(all_sims.unsqueeze(0), target)

        return loss / max(B, 1)


class OptiRAGLoss(nn.Module):
    """Combined loss: L_total = L_answer + alpha * L_align + beta * L_contrast."""

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.3,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.align_loss = AlignmentLoss()
        self.contrast_loss = ContrastiveLoss(temperature=temperature)

    def forward(
        self,
        model_output: dict,
        model: nn.Module,
        highlighted_ids: torch.Tensor | None = None,
        highlighted_mask: torch.Tensor | None = None,
    ) -> dict:
        """Compute combined loss from model output.

        Args:
            model_output: dict from OptiRAGModel.forward()
            model: the OptiRAGModel (needed for text embedding lookup)
            highlighted_ids: [B, seq_len] tokenized highlighted evidence
            highlighted_mask: [B, seq_len] attention mask
        Returns:
            dict with total_loss, loss_answer, loss_align, loss_contrast
        """
        loss_answer = model_output.get("loss_answer")
        if loss_answer is None:
            loss_answer = torch.tensor(0.0, device=next(model.parameters()).device)

        loss_align = torch.tensor(0.0, device=loss_answer.device)
        loss_contrast = torch.tensor(0.0, device=loss_answer.device)

        visual_tokens = model_output.get("visual_tokens")
        batched_visual = model_output.get("batched_visual")

        if highlighted_ids is not None and batched_visual is not None:
            with torch.no_grad():
                text_embeds = model.get_text_embeddings(highlighted_ids)
            text_embeds = text_embeds.detach()

            loss_align = self.align_loss(
                batched_visual,
                text_embeds,
                highlighted_mask,
            )

            loss_contrast = self.contrast_loss(
                visual_tokens=visual_tokens,
                neg_visual_tokens=model_output.get("neg_visual_tokens"),
                text_embeddings=text_embeds,
                text_mask=highlighted_mask,
                ev_counts=model_output.get("ev_counts"),
                neg_counts=model_output.get("neg_counts"),
            )

        total_loss = loss_answer + self.alpha * loss_align + self.beta * loss_contrast

        return {
            "total_loss": total_loss,
            "loss_answer": loss_answer,
            "loss_align": loss_align,
            "loss_contrast": loss_contrast,
        }
