"""Custom trainer for OptiRAG with three-loss training and TensorBoard logging."""

import os
import time
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler
from tqdm import tqdm
from safetensors.torch import load_file
from peft import set_peft_model_state_dict

from src.model.optirag_model import OptiRAGModel
from src.model.losses import OptiRAGLoss


class OptiRAGTrainer:
    """Training loop for OptiRAG with gradient accumulation, mixed precision, and logging."""

    def __init__(
        self,
        model: OptiRAGModel,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        config: dict,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.grad_accum_steps = config.get("gradient_accumulation_steps", 16)
        self.max_grad_norm = config.get("max_grad_norm", 1.0)
        self.num_epochs = config.get("num_epochs", 10)

        self.loss_fn = OptiRAGLoss(
            alpha=config.get("loss_alpha", 0.5),
            beta=config.get("loss_beta", 0.3),
            temperature=config.get("contrastive_temperature", 0.07),
        )

        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()

        log_dir = config.get("log_dir", "logs")
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.ckpt_dir = config.get("checkpoint_dir", "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.save_every_steps = config.get("save_every_steps", 500)
        self.eval_every_steps = config.get("eval_every_steps", 250)

        self.global_step = 0
        self.best_val_loss = float("inf")

    def _create_optimizer(self):
        """Create 8-bit AdamW optimizer."""
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
        except ImportError:
            optimizer_cls = torch.optim.AdamW

        param_groups = self.model.get_param_groups(
            lr=self.config.get("learning_rate", 2e-4),
            weight_decay=self.config.get("weight_decay", 0.01),
        )
        return optimizer_cls(param_groups, lr=self.config.get("learning_rate", 2e-4))

    def _create_scheduler(self):
        """Create cosine scheduler with warmup."""
        total_steps = (
            len(self.train_loader)
            * self.num_epochs
            // self.grad_accum_steps
        )
        warmup_steps = self.config.get("warmup_steps", 100)

        return torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.config.get("learning_rate", 2e-4),
            total_steps=max(total_steps, 1),
            pct_start=min(warmup_steps / max(total_steps, 1), 0.1),
            anneal_strategy="cos",
        )

    def _move_batch_to_device(self, batch: dict) -> dict:
        """Move relevant tensors to GPU."""
        device_batch = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                device_batch[k] = v.to(self.device)
            else:
                device_batch[k] = v
        return device_batch

    def train_step(self, batch: dict) -> dict:
        """Execute one training step (forward + loss, without optimizer step)."""
        batch = self._move_batch_to_device(batch)

        model_output = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch.get("labels"),
            evidence_pixels=batch.get("evidence_pixels"),
            neg_pixels=batch.get("neg_pixels"),
            highlighted_ids=batch.get("highlighted_ids"),
            highlighted_mask=batch.get("highlighted_mask"),
            ev_counts=batch.get("ev_counts"),
            neg_counts=batch.get("neg_counts"),
        )

        losses = self.loss_fn(
            model_output=model_output,
            model=self.model,
            highlighted_ids=batch.get("highlighted_ids"),
            highlighted_mask=batch.get("highlighted_mask"),
        )

        total_loss = losses["total_loss"] / self.grad_accum_steps
        total_loss.backward()

        return {k: v.detach().item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()}

    @torch.no_grad()
    def eval_step(self, batch: dict) -> dict:
        """Execute one validation step."""
        batch = self._move_batch_to_device(batch)

        model_output = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch.get("labels"),
            evidence_pixels=batch.get("evidence_pixels"),
            neg_pixels=batch.get("neg_pixels"),
            highlighted_ids=batch.get("highlighted_ids"),
            highlighted_mask=batch.get("highlighted_mask"),
            ev_counts=batch.get("ev_counts"),
            neg_counts=batch.get("neg_counts"),
        )

        losses = self.loss_fn(
            model_output=model_output,
            model=self.model,
            highlighted_ids=batch.get("highlighted_ids"),
            highlighted_mask=batch.get("highlighted_mask"),
        )

        return {k: v.detach().item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()}

    def validate(self) -> dict:
        """Run full validation pass."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        val_losses = {"total_loss": 0, "loss_answer": 0, "loss_align": 0, "loss_contrast": 0}
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Validating", leave=False):
            losses = self.eval_step(batch)
            for k in val_losses:
                val_losses[k] += losses.get(k, 0.0)
            num_batches += 1

        for k in val_losses:
            val_losses[k] /= max(num_batches, 1)

        self.model.train()
        return val_losses

    def save_checkpoint(self, tag: str = "latest"):
        """Save trainable parameters only."""
        save_dict = {
            "perceiver": self.model.perceiver.state_dict(),
            "visual_projection": self.model.visual_projection.state_dict(),
            "xattn_blocks": self.model.xattn_blocks.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }

        path = os.path.join(self.ckpt_dir, f"checkpoint_{tag}.pt")
        torch.save(save_dict, path)

        lora_dir = os.path.join(self.ckpt_dir, f"lora_{tag}")
        self.model.llm.save_pretrained(lora_dir)

        print(f"Saved checkpoint to {path} and LoRA to {lora_dir}")

    def load_checkpoint(self, path: str):
        """Load a previously saved checkpoint."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.perceiver.load_state_dict(ckpt["perceiver"])
        self.model.visual_projection.load_state_dict(ckpt["visual_projection"])
        self.model.xattn_blocks.load_state_dict(ckpt["xattn_blocks"])

        ckpt_tag = Path(path).stem.replace("checkpoint_", "")
        lora_dir = os.path.join(self.ckpt_dir, f"lora_{ckpt_tag}")
        lora_weights_path = os.path.join(lora_dir, "adapter_model.safetensors")
        if os.path.exists(lora_weights_path):
            lora_state = load_file(lora_weights_path)
            set_peft_model_state_dict(self.model.llm, lora_state, adapter_name="default")
            print(f"Loaded LoRA weights from {lora_weights_path}")
        else:
            print(f"Warning: LoRA weights not found at {lora_weights_path}")

        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.global_step = ckpt["global_step"]
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Loaded checkpoint from {path} (step {self.global_step})")

    def train(self):
        """Main training loop."""
        self.model.train()
        self.model.vision_encoder.eval()

        print(f"Starting training for {self.num_epochs} epochs")
        print(f"  Batch size: {self.train_loader.batch_size}")
        print(f"  Gradient accumulation: {self.grad_accum_steps}")
        print(f"  Effective batch size: {self.train_loader.batch_size * self.grad_accum_steps}")
        print(f"  Training samples: {len(self.train_loader.dataset)}")
        print(f"  Steps per epoch: {len(self.train_loader)}")
        print(f"  Total optimization steps: {len(self.train_loader) * self.num_epochs // self.grad_accum_steps}")

        for epoch in range(self.num_epochs):
            epoch_losses = {"total_loss": 0, "loss_answer": 0, "loss_align": 0, "loss_contrast": 0}
            num_batches = 0
            epoch_start = time.time()

            pbar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{self.num_epochs}",
            )

            for batch_idx, batch in enumerate(pbar):
                losses = self.train_step(batch)

                for k in epoch_losses:
                    epoch_losses[k] += losses.get(k, 0.0)
                num_batches += 1

                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.get_trainable_params(),
                        self.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                    self.writer.add_scalar("train/total_loss", losses["total_loss"], self.global_step)
                    self.writer.add_scalar("train/loss_answer", losses["loss_answer"], self.global_step)
                    self.writer.add_scalar("train/loss_align", losses["loss_align"], self.global_step)
                    self.writer.add_scalar("train/loss_contrast", losses["loss_contrast"], self.global_step)
                    self.writer.add_scalar("train/lr", self.scheduler.get_last_lr()[0], self.global_step)

                    grad_norm = sum(
                        p.grad.norm().item() ** 2
                        for p in self.model.get_trainable_params()
                        if p.grad is not None
                    ) ** 0.5
                    self.writer.add_scalar("train/grad_norm", grad_norm, self.global_step)

                    gate_values = []
                    for block in self.model.xattn_blocks:
                        gate_values.append(block.attn_gate.tanh().item())
                    if gate_values:
                        self.writer.add_scalar("train/avg_xattn_gate", sum(gate_values) / len(gate_values), self.global_step)

                    if self.global_step % self.eval_every_steps == 0 and self.val_loader is not None:
                        val_losses = self.validate()
                        for k, v in val_losses.items():
                            self.writer.add_scalar(f"val/{k}", v, self.global_step)
                        print(f"\n  [Step {self.global_step}] Val: {val_losses}")

                        if val_losses.get("total_loss", float("inf")) < self.best_val_loss:
                            self.best_val_loss = val_losses["total_loss"]
                            self.save_checkpoint("best")

                    if self.global_step % self.save_every_steps == 0:
                        self.save_checkpoint("latest")

                avg_total = epoch_losses["total_loss"] / max(num_batches, 1)
                avg_answer = epoch_losses["loss_answer"] / max(num_batches, 1)
                avg_align = epoch_losses["loss_align"] / max(num_batches, 1)
                avg_contrast = epoch_losses["loss_contrast"] / max(num_batches, 1)

                pbar.set_postfix({
                    "loss": f"{avg_total:.4f}",
                    "ans": f"{avg_answer:.4f}",
                    "aln": f"{avg_align:.4f}",
                    "ctr": f"{avg_contrast:.4f}",
                    "step": self.global_step,
                })

            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1} completed in {epoch_time:.0f}s")
            print(f"  Avg total loss: {epoch_losses['total_loss'] / max(num_batches, 1):.4f}")

            self.save_checkpoint(f"epoch_{epoch + 1}")

            if self.val_loader is not None:
                val_losses = self.validate()
                for k, v in val_losses.items():
                    self.writer.add_scalar(f"val/{k}", v, self.global_step)
                print(f"  Val losses: {val_losses}")

        self.save_checkpoint("final")
        self.writer.close()
        print("Training complete!")
