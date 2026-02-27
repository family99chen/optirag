"""Training entry point for OptiRAG."""

import os
import sys
import random
import argparse
from pathlib import Path

import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.model.optirag_model import OptiRAGModel
from src.model.vision_encoder import FrozenSigLIPEncoder
from src.data.dataset import OptiRAGDataset
from src.data.collator import OptiRAGCollator
from src.train.trainer import OptiRAGTrainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_paths(config: dict, project_root: Path) -> dict:
    """Resolve relative paths in config to absolute paths."""
    path_keys = [
        "llm_path", "siglip_path", "train_data", "val_data",
        "log_dir", "checkpoint_dir",
    ]
    for key in path_keys:
        if key in config and not os.path.isabs(config[key]):
            config[key] = str(project_root / config[key])
    return config


def main():
    parser = argparse.ArgumentParser(description="Train OptiRAG model")
    parser.add_argument(
        "--config", type=str,
        default=str(project_root / "configs" / "train_config.yaml"),
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    config = resolve_paths(config, project_root)

    set_seed(config.get("seed", 42))

    print("=" * 60)
    print("OptiRAG Training")
    print("=" * 60)
    print(f"Config: {args.config}")
    for k, v in sorted(config.items()):
        print(f"  {k}: {v}")
    print("=" * 60)

    print("\nInitializing model...")
    model = OptiRAGModel(config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total_params:>15,}")
    print(f"Trainable parameters: {trainable_params:>15,}")
    print(f"Trainable ratio:      {trainable_params / total_params:.2%}")

    vision_proc = model.vision_encoder.get_processor()
    tokenizer = model.tokenizer

    print("\nLoading training data...")
    train_dataset = OptiRAGDataset(
        data_path=config["train_data"],
        image_processor=vision_proc,
        tokenizer=tokenizer,
        max_text_len=config.get("max_text_len", 1024),
        max_sections=config.get("max_sections", 8),
        num_hard_negatives=config.get("num_hard_negatives", 2),
    )

    val_dataset = None
    if os.path.exists(config.get("val_data", "")):
        print("Loading validation data...")
        val_dataset = OptiRAGDataset(
            data_path=config["val_data"],
            image_processor=vision_proc,
            tokenizer=tokenizer,
            max_text_len=config.get("max_text_len", 1024),
            max_sections=config.get("max_sections", 8),
            num_hard_negatives=config.get("num_hard_negatives", 2),
        )

    collator = OptiRAGCollator(pad_token_id=tokenizer.pad_token_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", 2),
        shuffle=True,
        num_workers=config.get("num_workers", 4),
        collate_fn=collator,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.get("batch_size", 2),
            shuffle=False,
            num_workers=config.get("num_workers", 4),
            collate_fn=collator,
            pin_memory=True,
        )

    print(f"\nTrain samples: {len(train_dataset)}")
    if val_dataset:
        print(f"Val samples:   {len(val_dataset)}")
    print(f"Batch size:    {config.get('batch_size', 2)}")
    print(f"Grad accum:    {config.get('gradient_accumulation_steps', 16)}")
    print(f"Eff batch:     {config.get('batch_size', 2) * config.get('gradient_accumulation_steps', 16)}")

    trainer = OptiRAGTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    if torch.cuda.is_available():
        mem_alloc = torch.cuda.memory_allocated() / 1e9
        mem_reserved = torch.cuda.memory_reserved() / 1e9
        print(f"\nGPU memory allocated: {mem_alloc:.2f} GB")
        print(f"GPU memory reserved:  {mem_reserved:.2f} GB")

    trainer.train()


if __name__ == "__main__":
    main()
