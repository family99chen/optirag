"""Data collator for batching OptiRAG samples with variable-length sequences."""

import torch
from torch.nn.utils.rnn import pad_sequence


class OptiRAGCollator:
    """Collate samples into padded batches.

    Handles variable-length text sequences and variable numbers of images.
    """

    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        input_ids = [b["input_ids"] for b in batch if b["input_ids"] is not None]
        attention_mask = [b["attention_mask"] for b in batch if b["attention_mask"] is not None]
        answer_ids = [b["answer_ids"] for b in batch if b["answer_ids"] is not None]

        highlighted_ids = []
        has_highlighted = []
        for b in batch:
            if b["highlighted_ids"] is not None:
                highlighted_ids.append(b["highlighted_ids"])
                has_highlighted.append(True)
            else:
                has_highlighted.append(False)

        padded_input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id)
        padded_attention = pad_sequence(attention_mask, batch_first=True, padding_value=0)
        padded_answer_ids = pad_sequence(answer_ids, batch_first=True, padding_value=self.pad_token_id)

        padded_hl_ids = None
        padded_hl_mask = None
        if highlighted_ids:
            padded_hl_ids = pad_sequence(highlighted_ids, batch_first=True, padding_value=self.pad_token_id)
            padded_hl_mask = (padded_hl_ids != self.pad_token_id).long()

        all_ev_pixels = []
        all_neg_pixels = []
        ev_counts = []
        neg_counts = []

        for b in batch:
            if b["evidence_pixels"] is not None:
                all_ev_pixels.append(b["evidence_pixels"])
                ev_counts.append(b["evidence_pixels"].shape[0])
            else:
                ev_counts.append(0)

            if b["neg_pixels"] is not None:
                all_neg_pixels.append(b["neg_pixels"])
                neg_counts.append(b["neg_pixels"].shape[0])
            else:
                neg_counts.append(0)

        evidence_pixels = torch.cat(all_ev_pixels, dim=0) if all_ev_pixels else None
        neg_pixels = torch.cat(all_neg_pixels, dim=0) if all_neg_pixels else None

        full_input_ids = []
        full_labels = []
        for i in range(len(batch)):
            combined = torch.cat([padded_input_ids[i], padded_answer_ids[i]], dim=0)
            labels = torch.cat([
                torch.full_like(padded_input_ids[i], -100),
                padded_answer_ids[i].clone(),
            ], dim=0)
            labels[labels == self.pad_token_id] = -100
            full_input_ids.append(combined)
            full_labels.append(labels)

        max_len = max(t.size(0) for t in full_input_ids)
        padded_full_ids = torch.full((len(batch), max_len), self.pad_token_id, dtype=torch.long)
        padded_full_labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        padded_full_attn = torch.zeros((len(batch), max_len), dtype=torch.long)

        for i, (ids, lab) in enumerate(zip(full_input_ids, full_labels)):
            padded_full_ids[i, :ids.size(0)] = ids
            padded_full_labels[i, :lab.size(0)] = lab
            padded_full_attn[i, :ids.size(0)] = 1

        return {
            "input_ids": padded_full_ids,
            "attention_mask": padded_full_attn,
            "labels": padded_full_labels,
            "highlighted_ids": padded_hl_ids,
            "highlighted_mask": padded_hl_mask,
            "has_highlighted": has_highlighted,
            "evidence_pixels": evidence_pixels,
            "neg_pixels": neg_pixels,
            "ev_counts": ev_counts,
            "neg_counts": neg_counts,
        }
