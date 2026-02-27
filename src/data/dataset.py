"""PyTorch Dataset for OptiRAG training."""

import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class OptiRAGDataset(Dataset):
    """Dataset that yields (images, text, evidence, negatives) for three-loss training.

    Each sample contains:
    - evidence section images (positive visual input)
    - non-evidence section images from the same paper (hard negatives)
    - question + section texts for the LLM
    - highlighted evidence text for alignment loss
    - answer text for answer loss
    """

    def __init__(
        self,
        data_path: str,
        image_processor=None,
        tokenizer=None,
        max_text_len: int = 1024,
        max_sections: int = 8,
        num_hard_negatives: int = 2,
    ):
        self.samples = []
        with open(data_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.max_sections = max_sections
        self.num_hard_negatives = num_hard_negatives

        self._all_section_paths = self._collect_all_section_paths()

    def _collect_all_section_paths(self) -> list[str]:
        """Collect all unique section image paths for easy negative sampling."""
        paths = set()
        for s in self.samples:
            for p in s["all_section_image_paths"]:
                paths.add(p)
        return list(paths)

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path: str) -> Image.Image:
        try:
            img = Image.open(path).convert("RGB")
        except (FileNotFoundError, OSError):
            img = Image.new("RGB", (384, 384), (255, 255, 255))
        return img

    def _format_prompt(self, sample: dict) -> str:
        """Build prompt using Qwen3 chat template."""
        question = sample["question"]
        section_texts = sample["section_texts"]
        evidence_indices = sample["evidence_section_indices"]

        selected = evidence_indices[:self.max_sections]
        remaining_budget = self.max_sections - len(selected)
        if remaining_budget > 0:
            non_ev = [i for i in range(sample["num_sections"]) if i not in evidence_indices]
            selected += non_ev[:remaining_budget]
        selected = sorted(set(selected))

        context_parts = []
        for idx in selected:
            if idx < len(section_texts):
                context_parts.append(section_texts[idx])
        context = "\n\n".join(context_parts)

        prompt = (
            f"<|im_start|>system\nYou are a helpful assistant that answers questions about scientific papers. "
            f"Answer concisely based on the provided content.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Question: {question}\n\n"
            f"Paper content:\n{context}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n</think>\n"
        )
        return prompt

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        evidence_indices = sample["evidence_section_indices"]
        all_paths = sample["all_section_image_paths"]
        num_sections = sample["num_sections"]

        evidence_imgs = []
        for ei in evidence_indices:
            if ei < len(all_paths):
                evidence_imgs.append(self._load_image(all_paths[ei]))
        if not evidence_imgs:
            evidence_imgs.append(Image.new("RGB", (384, 384), (255, 255, 255)))

        non_ev_indices = [i for i in range(num_sections) if i not in evidence_indices]
        hard_neg_imgs = []
        chosen_hard = random.sample(
            non_ev_indices, min(self.num_hard_negatives, len(non_ev_indices))
        ) if non_ev_indices else []
        for hi in chosen_hard:
            if hi < len(all_paths):
                hard_neg_imgs.append(self._load_image(all_paths[hi]))

        while len(hard_neg_imgs) < self.num_hard_negatives:
            rnd_path = random.choice(self._all_section_paths)
            hard_neg_imgs.append(self._load_image(rnd_path))

        prompt = self._format_prompt(sample)
        answer = sample["answer"]
        highlighted = " ".join(sample.get("highlighted_evidence", []))

        evidence_pixels = None
        neg_pixels = None
        if self.image_processor is not None:
            ev_processed = self.image_processor(
                images=evidence_imgs, return_tensors="pt"
            )
            evidence_pixels = ev_processed["pixel_values"]

            neg_processed = self.image_processor(
                images=hard_neg_imgs, return_tensors="pt"
            )
            neg_pixels = neg_processed["pixel_values"]

        input_ids = None
        attention_mask = None
        answer_ids = None
        highlighted_ids = None
        if self.tokenizer is not None:
            prompt_enc = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_text_len,
                return_tensors="pt",
            )
            input_ids = prompt_enc["input_ids"].squeeze(0)
            attention_mask = prompt_enc["attention_mask"].squeeze(0)

            answer_enc = self.tokenizer(
                answer,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            answer_ids = answer_enc["input_ids"].squeeze(0)

            if highlighted:
                hl_enc = self.tokenizer(
                    highlighted,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                highlighted_ids = hl_enc["input_ids"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "answer_ids": answer_ids,
            "highlighted_ids": highlighted_ids,
            "evidence_pixels": evidence_pixels,
            "neg_pixels": neg_pixels,
            "question": sample["question"],
            "answer_text": answer,
            "answer_type": sample["answer_type"],
        }
