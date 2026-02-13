#!/usr/bin/env python3
"""
Training entry point for Streaming RWKV7.

Uses PyTorch Lightning for:
  - bf16 mixed precision
  - Gradient checkpointing
  - W&B logging
  - Cosine annealing LR schedule
  - Differential weight decay (RWKV convention)
"""

import argparse
import math
import os

import torch
import torch.nn.functional as F
import yaml
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger

from src.model import RWKV, _ensure_cuda
from src.dataset import create_dataloader
from src.streaming import streaming_loss


class StreamingRWKVModule(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config

        mc = config['model']
        tc = config['training']

        self.model = RWKV(
            n_layer=mc['n_layer'],
            n_embd=mc['n_embd'],
            vocab_size=mc['vocab_size'],
            head_size=mc.get('head_size', 64),
            ctx_len=mc.get('ctx_len', 4096),
        )

        self.lr = float(tc['lr'])
        self.lr_min = float(tc.get('lr_min', 1e-5))
        self.weight_decay = tc.get('weight_decay', 0.1)
        self.max_steps = tc['max_steps']
        self.warmup_steps = tc.get('warmup_steps', 0)
        self.grad_clip = tc.get('grad_clip', 1.0)

        if tc.get('gradient_checkpointing', False):
            self._enable_gradient_checkpointing()

    def _enable_gradient_checkpointing(self):
        """Enable gradient checkpointing on all blocks."""
        for block in self.model.blocks:
            block.att = torch.utils.checkpoint.checkpoint_wrapper(block.att) if hasattr(torch.utils.checkpoint, 'checkpoint_wrapper') else block.att

    def forward(self, input_ids):
        return self.model(input_ids)

    def training_step(self, batch, batch_idx):
        input_ids, targets, loss_mask = batch
        logits = self.model(input_ids)
        loss = streaming_loss(logits, targets, loss_mask)
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/lr', self.trainer.optimizers[0].param_groups[0]['lr'], prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        input_ids, targets, loss_mask = batch
        logits = self.model(input_ids)
        loss = streaming_loss(logits, targets, loss_mask)
        self.log('val/loss', loss, prog_bar=True, sync_dist=True)

        # Also compute accuracy on output positions
        preds = logits.argmax(dim=-1)
        correct = ((preds == targets).float() * loss_mask).sum()
        total = loss_mask.sum().clamp(min=1)
        self.log('val/acc', correct / total, prog_bar=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        # RWKV convention: different weight decay for different param types
        decay_params = []
        no_decay_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if ('.weight' in name or 'emb' in name) and ('ln' not in name):
                decay_params.append(param)
            else:
                no_decay_params.append(param)

        optimizer = torch.optim.AdamW([
            {"params": decay_params, "weight_decay": self.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ], lr=self.lr, betas=(self.config['training'].get('beta1', 0.9), self.config['training'].get('beta2', 0.99)))

        # Cosine annealing with warmup
        def lr_lambda(step):
            if step < self.warmup_steps:
                return step / max(self.warmup_steps, 1)
            progress = (step - self.warmup_steps) / max(self.max_steps - self.warmup_steps, 1)
            return max(self.lr_min / self.lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }


def main():
    parser = argparse.ArgumentParser(description="Train Streaming RWKV7")
    parser.add_argument("--config", type=str, default="configs/proto_0.1B.yaml", help="Config YAML path")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    tc = config['training']
    dc = config['data']
    lc = config['logging']

    torch.set_float32_matmul_precision('high')

    # Compile CUDA kernels
    print("Compiling CUDA kernels...")
    _ensure_cuda()
    print("Done.")

    # Create model
    module = StreamingRWKVModule(config)
    n_params = sum(p.numel() for p in module.parameters())
    print(f"Model parameters: {n_params / 1e6:.1f}M")

    # Create data loaders
    train_loader = create_dataloader(
        prefix=dc['train_data'],
        ctx_len=dc['ctx_len'],
        batch_size=tc.get('micro_batch_size', tc['batch_size']),
        num_workers=4,
        shuffle=True,
    )
    val_loader = None
    if dc.get('val_data'):
        val_loader = create_dataloader(
            prefix=dc['val_data'],
            ctx_len=dc['ctx_len'],
            batch_size=tc.get('micro_batch_size', tc['batch_size']),
            num_workers=2,
            shuffle=False,
        )

    # Logger
    logger = None
    if not args.no_wandb:
        logger = WandbLogger(project=lc.get('project', 'streaming-rwkv'), config=config)

    # Callbacks
    callbacks = [
        LearningRateMonitor(logging_interval='step'),
        ModelCheckpoint(
            dirpath=lc.get('save_dir', 'checkpoints'),
            every_n_epochs=1,
            save_top_k=-1,
        ),
    ]

    # Gradient accumulation
    accumulate = tc['batch_size'] // tc.get('micro_batch_size', tc['batch_size'])

    # Trainer
    trainer = pl.Trainer(
        max_steps=tc['max_steps'],
        precision=tc.get('precision', 'bf16-mixed'),
        gradient_clip_val=tc.get('grad_clip', 1.0),
        accumulate_grad_batches=accumulate,
        log_every_n_steps=lc.get('log_every_n_steps', 10),
        val_check_interval=lc.get('val_every_n_steps', 500),
        logger=logger,
        callbacks=callbacks,
        accelerator='gpu',
        devices=1,
    )

    trainer.fit(module, train_loader, val_loader, ckpt_path=args.resume)


if __name__ == "__main__":
    main()
