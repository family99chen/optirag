"""Evaluate a specific checkpoint on validation set without further training."""

import os
import sys
import argparse
from pathlib import Path

import yaml
import torch
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.model.optirag_model import OptiRAGModel
from src.data.dataset import OptiRAGDataset
from src.data.collator import OptiRAGCollator
from src.train.trainer import OptiRAGTrainer


def resolve_paths(config: dict, project_root: Path) -> dict:
    path_keys = ["llm_path", "siglip_path", "train_data", "val_data", "log_dir", "checkpoint_dir"]
    for key in path_keys:
        if key in config and not os.path.isabs(config[key]):
            config[key] = str(project_root / config[key])
    return config


def main():
    parser = argparse.ArgumentParser(description="Evaluate OptiRAG checkpoint")
    parser.add_argument(
        "--config",
        type=str,
        default=str(project_root / "configs" / "train_config.yaml"),
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Checkpoint path, e.g. checkpoints/checkpoint_epoch_3.pt",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override eval batch size",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    config = resolve_paths(config, project_root)

    if not os.path.isabs(args.checkpoint):
        checkpoint_path = str(project_root / args.checkpoint)
    else:
        checkpoint_path = args.checkpoint

    print("=" * 60)
    print("OptiRAG Evaluation")
    print("=" * 60)
    print(f"Config:      {args.config}")
    print(f"Checkpoint:  {checkpoint_path}")

    model = OptiRAGModel(config)
    vision_proc = model.vision_encoder.get_processor()
    tokenizer = model.tokenizer

    if not os.path.exists(config.get("val_data", "")):
        raise FileNotFoundError(f"Validation file not found: {config.get('val_data')}")

    val_dataset = OptiRAGDataset(
        data_path=config["val_data"],
        image_processor=vision_proc,
        tokenizer=tokenizer,
        max_text_len=config.get("max_text_len", 1024),
        max_sections=config.get("max_sections", 8),
        num_hard_negatives=config.get("num_hard_negatives", 2),
    )

    eval_bs = args.batch_size or config.get("batch_size", 8)
    collator = OptiRAGCollator(pad_token_id=tokenizer.pad_token_id)
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        collate_fn=collator,
        pin_memory=True,
    )

    # Reuse trainer.validate() to keep evaluation behavior consistent with training.
    trainer = OptiRAGTrainer(
        model=model,
        train_loader=val_loader,
        val_loader=val_loader,
        config=config,
    )
    trainer.load_checkpoint(checkpoint_path)

    val_losses = trainer.validate()
    print("\nValidation losses:")
    for k, v in val_losses.items():
        print(f"  {k}: {v:.6f}")

    if "loss_answer" in val_losses:
        try:
            ppl = float(torch.exp(torch.tensor(val_losses["loss_answer"])))
            print(f"  answer_perplexity: {ppl:.4f}")
        except Exception:
            pass


if __name__ == "__main__":
    main()

