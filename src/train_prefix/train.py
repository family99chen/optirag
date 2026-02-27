"""Training entry point for PrefixOptiRAG (Method B: frozen LLM + visual prefix)."""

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

from src.model_prefix.prefix_model import PrefixOptiRAGModel
from src.data.dataset import OptiRAGDataset
from src.data.collator import OptiRAGCollator
from src.train_prefix.trainer import PrefixTrainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_paths(config: dict, root: Path) -> dict:
    for key in ["llm_path", "siglip_path", "train_data", "val_data", "log_dir", "checkpoint_dir"]:
        if key in config and not os.path.isabs(config[key]):
            config[key] = str(root / config[key])
    return config


def main():
    parser = argparse.ArgumentParser(description="Train PrefixOptiRAG (Method B)")
    parser.add_argument("--config", type=str,
                        default=str(project_root / "configs" / "train_prefix_config.yaml"))
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    config = resolve_paths(config, project_root)
    set_seed(config.get("seed", 42))

    print("=" * 60)
    print("PrefixOptiRAG Training (Method B: frozen LLM + visual prefix)")
    print("=" * 60)
    for k, v in sorted(config.items()):
        print(f"  {k}: {v}")
    print("=" * 60)

    print("\nInitializing model...")
    model = PrefixOptiRAGModel(config)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:>15,}")
    print(f"Trainable parameters: {trainable:>15,}")
    print(f"Trainable ratio:      {trainable / total:.2%}")

    vision_proc = model.vision_encoder.get_processor()
    tokenizer = model.tokenizer
    collator = OptiRAGCollator(pad_token_id=tokenizer.pad_token_id)

    print("\nLoading data...")
    train_ds = OptiRAGDataset(
        data_path=config["train_data"],
        image_processor=vision_proc,
        tokenizer=tokenizer,
        max_text_len=config.get("max_text_len", 1024),
        max_sections=config.get("max_sections", 8),
        num_hard_negatives=config.get("num_hard_negatives", 2),
    )
    train_loader = DataLoader(
        train_ds, batch_size=config.get("batch_size", 8),
        shuffle=True, num_workers=config.get("num_workers", 4),
        collate_fn=collator, pin_memory=True, drop_last=True,
    )

    val_loader = None
    if os.path.exists(config.get("val_data", "")):
        val_ds = OptiRAGDataset(
            data_path=config["val_data"],
            image_processor=vision_proc,
            tokenizer=tokenizer,
            max_text_len=config.get("max_text_len", 1024),
            max_sections=config.get("max_sections", 8),
            num_hard_negatives=config.get("num_hard_negatives", 2),
        )
        val_loader = DataLoader(
            val_ds, batch_size=config.get("batch_size", 8),
            shuffle=False, num_workers=config.get("num_workers", 4),
            collate_fn=collator, pin_memory=True,
        )

    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds) if val_loader else 0}")

    trainer = PrefixTrainer(model=model, train_loader=train_loader,
                            val_loader=val_loader, config=config)
    if args.resume:
        trainer.load_checkpoint(args.resume)

    if torch.cuda.is_available():
        print(f"GPU memory: {torch.cuda.memory_allocated()/1e9:.2f} GB allocated")

    trainer.train()


if __name__ == "__main__":
    main()
