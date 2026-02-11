"""
Training utilities for HistoTx.

Provides a Trainer class with support for:
- Apple MPS acceleration
- Mixed precision training
- Checkpointing and early stopping
- Learning rate scheduling
- Logging and metrics tracking
"""

import os
import time
import json
from pathlib import Path
from typing import Dict, Optional, List, Callable, Union
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

from histotx.models.histotx_model import HistoTxModel
from histotx.training.losses import CombinedLoss, ExpressionLoss


@dataclass
class TrainingConfig:
    """Configuration for training."""
    
    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    batch_size: int = 64
    epochs: int = 100
    warmup_epochs: int = 5
    
    # Scheduler
    scheduler: str = "cosine"  # "cosine" or "onecycle"
    min_lr: float = 1e-6
    
    # Mixed precision
    use_amp: bool = True
    
    # Regularization
    gradient_clip: float = 1.0
    label_smoothing: float = 0.0
    
    # Checkpointing
    save_dir: str = "checkpoints"
    save_every: int = 10
    save_best: bool = True
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 20
    min_delta: float = 1e-4
    
    # Logging
    log_every: int = 10
    
    # Device
    device: str = "auto"  # "auto", "mps", "cuda", or "cpu"


class Trainer:
    """
    Trainer for HistoTx models.
    
    Handles the training loop with support for MPS acceleration,
    mixed precision, checkpointing, and more.
    
    Args:
        model: HistoTx model to train
        train_loader: Training data loader
        val_loader: Optional validation data loader
        config: Training configuration
        loss_fn: Loss function (default: CombinedLoss)
    """
    
    def __init__(
        self,
        model: HistoTxModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        config: Optional[TrainingConfig] = None,
        loss_fn: Optional[nn.Module] = None,
    ):
        self.config = config or TrainingConfig()
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Setup device
        self.device = self._setup_device()
        self.model = model.to(self.device)
        
        # Loss function
        self.loss_fn = loss_fn or ExpressionLoss()
        self.loss_fn = self.loss_fn.to(self.device)
        
        # Optimizer
        self.optimizer = self._setup_optimizer()
        
        # Scheduler
        self.scheduler = self._setup_scheduler()
        
        # Mixed precision
        self.scaler = None
        if self.config.use_amp and self.device.type == "cuda":
            self.scaler = torch.cuda.amp.GradScaler()
        
        # Tracking
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
        }
        
        # Create save directory
        self.save_dir = Path(self.config.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def _setup_device(self) -> torch.device:
        """Setup compute device."""
        if self.config.device == "auto":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            elif torch.cuda.is_available():
                return torch.device("cuda")
            else:
                return torch.device("cpu")
        return torch.device(self.config.device)
    
    def _setup_optimizer(self) -> torch.optim.Optimizer:
        """Setup optimizer with weight decay."""
        # Separate parameters for weight decay
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "norm" in name or "bn" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        param_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        
        return AdamW(
            param_groups,
            lr=self.config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
    
    def _setup_scheduler(self) -> torch.optim.lr_scheduler._LRScheduler:
        """Setup learning rate scheduler."""
        total_steps = len(self.train_loader) * self.config.epochs
        warmup_steps = len(self.train_loader) * self.config.warmup_epochs
        
        if self.config.scheduler == "cosine":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps - warmup_steps,
                eta_min=self.config.min_lr,
            )
        elif self.config.scheduler == "onecycle":
            return OneCycleLR(
                self.optimizer,
                max_lr=self.config.learning_rate,
                total_steps=total_steps,
                pct_start=warmup_steps / total_steps,
                anneal_strategy='cos',
                final_div_factor=self.config.learning_rate / self.config.min_lr,
            )
        else:
            raise ValueError(f"Unknown scheduler: {self.config.scheduler}")
    
    def train(self, epochs: Optional[int] = None) -> Dict[str, List[float]]:
        """
        Run training loop.
        
        Args:
            epochs: Number of epochs (overrides config)
            
        Returns:
            Training history dictionary
        """
        epochs = epochs or self.config.epochs
        
        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            
            # Training epoch
            train_loss = self._train_epoch()
            self.history["train_loss"].append(train_loss)
            
            # Validation
            val_loss = None
            if self.val_loader is not None:
                val_loss = self._validate()
                self.history["val_loss"].append(val_loss)
            
            # Learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.history["learning_rate"].append(current_lr)
            
            # Logging
            log_msg = f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}"
            if val_loss is not None:
                log_msg += f" | Val Loss: {val_loss:.4f}"
            log_msg += f" | LR: {current_lr:.2e}"
            print(log_msg)
            
            # Checkpointing
            if (epoch + 1) % self.config.save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")
            
            # Save best model
            if self.config.save_best and val_loss is not None:
                if val_loss < self.best_val_loss - self.config.min_delta:
                    self.best_val_loss = val_loss
                    self.patience_counter = 0
                    self.save_checkpoint("best_model.pt")
                else:
                    self.patience_counter += 1
            
            # Early stopping
            if self.config.early_stopping:
                if self.patience_counter >= self.config.patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Save final model
        self.save_checkpoint("final_model.pt")
        
        return self.history
    
    def _train_epoch(self) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        
        iterator = self.train_loader
        if TQDM_AVAILABLE:
            iterator = tqdm(iterator, desc=f"Epoch {self.current_epoch+1}")
        
        for batch in iterator:
            loss = self._train_step(batch)
            total_loss += loss
            n_batches += 1
            self.global_step += 1
            
            # Update progress bar
            if TQDM_AVAILABLE and n_batches % self.config.log_every == 0:
                iterator.set_postfix({"loss": loss})
        
        return total_loss / n_batches
    
    def _train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """Run one training step."""
        # Move data to device
        patches = batch["patches"].to(self.device)
        expression = batch["expression"].to(self.device)
        coordinates = batch["coordinates"].to(self.device)
        mask = batch.get("mask")
        if mask is not None:
            mask = mask.to(self.device)
        
        # Handle single sample (squeeze batch dim if needed)
        if patches.dim() == 4:  # (N, C, H, W)
            patches = patches.unsqueeze(0)
            expression = expression.unsqueeze(0)
            coordinates = coordinates.unsqueeze(0)
        
        self.optimizer.zero_grad()
        
        # Forward pass with optional mixed precision
        if self.scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = self.model(patches, coordinates)
                loss_dict = self.loss_fn(
                    outputs["expression"],
                    expression,
                    mask=mask,
                )
                loss = loss_dict["total"]
            
            # Backward pass with scaling
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            if self.config.gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip,
                )
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Standard forward/backward
            outputs = self.model(patches, coordinates)
            loss_dict = self.loss_fn(
                outputs["expression"],
                expression,
                mask=mask,
            )
            loss = loss_dict["total"]
            
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip,
                )
            
            self.optimizer.step()
        
        # Update scheduler
        if self.config.scheduler == "onecycle":
            self.scheduler.step()
        
        return loss.item()
    
    @torch.no_grad()
    def _validate(self) -> float:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        
        for batch in self.val_loader:
            # Move data to device
            patches = batch["patches"].to(self.device)
            expression = batch["expression"].to(self.device)
            coordinates = batch["coordinates"].to(self.device)
            mask = batch.get("mask")
            if mask is not None:
                mask = mask.to(self.device)
            
            # Handle single sample
            if patches.dim() == 4:
                patches = patches.unsqueeze(0)
                expression = expression.unsqueeze(0)
                coordinates = coordinates.unsqueeze(0)
            
            # Forward pass
            outputs = self.model(patches, coordinates)
            loss_dict = self.loss_fn(
                outputs["expression"],
                expression,
                mask=mask,
            )
            
            total_loss += loss_dict["total"].item()
            n_batches += 1
        
        # Step cosine scheduler after validation
        if self.config.scheduler == "cosine":
            self.scheduler.step()
        
        return total_loss / n_batches
    
    def save_checkpoint(self, filename: str):
        """Save training checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "history": self.history,
            "config": self.config.__dict__,
            "model_config": self.model.config,
        }
        
        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()
        
        path = self.save_dir / filename
        torch.save(checkpoint, path)
        print(f"Saved checkpoint: {path}")
    
    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.current_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.history = checkpoint["history"]
        
        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']+1}")


def train_model(
    model: HistoTxModel,
    train_dataset,
    val_dataset=None,
    batch_size: int = 64,
    epochs: int = 100,
    learning_rate: float = 1e-4,
    save_dir: str = "checkpoints",
    **kwargs,
) -> Dict[str, List[float]]:
    """
    Convenience function to train a model.
    
    Args:
        model: HistoTx model
        train_dataset: Training dataset
        val_dataset: Optional validation dataset
        batch_size: Batch size
        epochs: Number of epochs
        learning_rate: Learning rate
        save_dir: Directory to save checkpoints
        **kwargs: Additional training config options
        
    Returns:
        Training history
    """
    from histotx.data.dataset import create_dataloader
    
    # Create data loaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=1,  # Samples have variable spots
        shuffle=True,
    )
    
    val_loader = None
    if val_dataset is not None:
        val_loader = create_dataloader(
            val_dataset,
            batch_size=1,
            shuffle=False,
        )
    
    # Create config
    config = TrainingConfig(
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        save_dir=save_dir,
        **kwargs,
    )
    
    # Create trainer and train
    trainer = Trainer(model, train_loader, val_loader, config)
    history = trainer.train()
    
    return history
