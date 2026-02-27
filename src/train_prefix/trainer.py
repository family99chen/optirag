"""Trainer for PrefixOptiRAG (frozen LLM + visual prefix)."""

import os
import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.model_prefix.prefix_model import PrefixOptiRAGModel
from src.model_prefix.losses import PrefixOptiRAGLoss


class PrefixTrainer:
    """Simplified trainer for the prefix model — no LoRA, no cross-attention."""

    def __init__(
        self,
        model: PrefixOptiRAGModel,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        config: dict,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.grad_accum_steps = config.get("gradient_accumulation_steps", 4)
        self.max_grad_norm = config.get("max_grad_norm", 1.0)
        self.num_epochs = config.get("num_epochs", 20)

        self.loss_fn = PrefixOptiRAGLoss(
            alpha=config.get("loss_alpha", 1.0),
            temperature=config.get("contrastive_temperature", 0.07),
        )

        param_groups = model.get_param_groups(
            lr=config.get("learning_rate", 5e-4),
            weight_decay=config.get("weight_decay", 0.01),
        )
        param_groups.append({
            "params": list(self.loss_fn.parameters()),
            "lr": config.get("learning_rate", 5e-4),
            "weight_decay": 0.0,
        })
        self.optimizer = torch.optim.AdamW(param_groups, lr=config.get("learning_rate", 5e-4))

        total_steps = len(train_loader) * self.num_epochs // self.grad_accum_steps
        warmup = config.get("warmup_steps", 50)
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config.get("learning_rate", 5e-4),
            total_steps=max(total_steps, 1),
            pct_start=min(warmup / max(total_steps, 1), 0.1),
            anneal_strategy="cos",
        )

        log_dir = config.get("log_dir", "logs_prefix")
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)

        self.ckpt_dir = config.get("checkpoint_dir", "checkpoints_prefix")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.save_every_steps = config.get("save_every_steps", 500)
        self.eval_every_steps = config.get("eval_every_steps", 250)

        self.global_step = 0
        self.best_val_loss = float("inf")

    def _to_device(self, batch: dict) -> dict:
        out = {}
        for k, v in batch.items():
            out[k] = v.to(self.device) if isinstance(v, torch.Tensor) else v
        return out

    def train_step(self, batch: dict) -> dict:
        batch = self._to_device(batch)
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
        (losses["total_loss"] / self.grad_accum_steps).backward()
        return {k: v.detach().item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()}

    @torch.no_grad()
    def eval_step(self, batch: dict) -> dict:
        batch = self._to_device(batch)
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
        if self.val_loader is None:
            return {}
        self.model.eval()
        sums = {"total_loss": 0, "loss_answer": 0, "loss_align": 0, "loss_contrast": 0}
        n = 0
        for batch in tqdm(self.val_loader, desc="Validating", leave=False):
            losses = self.eval_step(batch)
            for k in sums:
                sums[k] += losses.get(k, 0.0)
            n += 1
        for k in sums:
            sums[k] /= max(n, 1)
        self.model.train()
        self.model.vision_encoder.eval()
        return sums

    def save_checkpoint(self, tag: str = "latest"):
        save_dict = {
            "perceiver": self.model.perceiver.state_dict(),
            "visual_projector": self.model.visual_projector.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }
        path = os.path.join(self.ckpt_dir, f"checkpoint_{tag}.pt")
        torch.save(save_dict, path)
        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.perceiver.load_state_dict(ckpt["perceiver"])
        self.model.visual_projector.load_state_dict(ckpt["visual_projector"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.global_step = ckpt["global_step"]
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Loaded checkpoint from {path} (step {self.global_step})")

    def train(self):
        self.model.train()
        self.model.vision_encoder.eval()

        trainable = sum(p.numel() for p in self.model.get_trainable_params())
        total = sum(p.numel() for p in self.model.parameters())
        print(f"Prefix training: {trainable:,} trainable / {total:,} total ({trainable/total:.2%})")
        print(f"Epochs: {self.num_epochs}  |  Batch: {self.train_loader.batch_size}  |  "
              f"Accum: {self.grad_accum_steps}  |  Eff batch: {self.train_loader.batch_size * self.grad_accum_steps}")

        for epoch in range(self.num_epochs):
            epoch_losses = {"total_loss": 0, "loss_answer": 0, "loss_align": 0, "loss_contrast": 0}
            n = 0
            t0 = time.time()

            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
            for batch_idx, batch in enumerate(pbar):
                losses = self.train_step(batch)
                for k in epoch_losses:
                    epoch_losses[k] += losses.get(k, 0.0)
                n += 1

                if (batch_idx + 1) % self.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.get_trainable_params(), self.max_grad_norm)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                    self.writer.add_scalar("train/total_loss", losses["total_loss"], self.global_step)
                    self.writer.add_scalar("train/loss_answer", losses["loss_answer"], self.global_step)
                    self.writer.add_scalar("train/loss_align", losses["loss_align"], self.global_step)
                    self.writer.add_scalar("train/loss_contrast", losses["loss_contrast"], self.global_step)
                    self.writer.add_scalar("train/lr", self.scheduler.get_last_lr()[0], self.global_step)

                    if self.global_step % self.eval_every_steps == 0 and self.val_loader is not None:
                        val = self.validate()
                        for k, v in val.items():
                            self.writer.add_scalar(f"val/{k}", v, self.global_step)
                        print(f"\n  [Step {self.global_step}] Val: {val}")
                        if val.get("total_loss", float("inf")) < self.best_val_loss:
                            self.best_val_loss = val["total_loss"]
                            self.save_checkpoint("best")

                    if self.global_step % self.save_every_steps == 0:
                        self.save_checkpoint("latest")

                pbar.set_postfix({
                    "loss": f"{epoch_losses['total_loss']/max(n,1):.4f}",
                    "ans": f"{epoch_losses['loss_answer']/max(n,1):.4f}",
                    "aln": f"{epoch_losses['loss_align']/max(n,1):.4f}",
                    "step": self.global_step,
                })

            dt = time.time() - t0
            print(f"\nEpoch {epoch+1} done in {dt:.0f}s  |  "
                  f"avg loss: {epoch_losses['total_loss']/max(n,1):.4f}")
            self.save_checkpoint(f"epoch_{epoch+1}")

            if self.val_loader is not None:
                val = self.validate()
                for k, v in val.items():
                    self.writer.add_scalar(f"val/{k}", v, self.global_step)
                print(f"  Val: {val}")

        self.save_checkpoint("final")
        self.writer.close()
        print("Training complete!")
