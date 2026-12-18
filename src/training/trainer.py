"""Reproducible GPU/CPU trainer for custom 6-dot Braille CNN."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dsbi.cell_dataset import DSBICellDataset
from src.models.braille_cnn import BrailleCNNConfig, BrailleCellCNN
from src.training.metrics import compute_braille_metrics


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters and reproducibility settings."""

    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # 'adamw', 'adam', or 'sgd'
    use_pos_weight: bool = True
    early_stopping_patience: int = 7
    seed: int = 42
    device: str = "auto"
    num_workers: int = 0
    checkpoint_dir: str = "checkpoints/baseline_cnn"
    history_path: str = "logs/baseline_cnn/history.json"

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.optimizer.lower() not in ("adamw", "adam", "sgd"):
            raise ValueError("optimizer must be 'adamw', 'adam', or 'sgd'.")
        if self.early_stopping_patience <= 0:
            raise ValueError("early_stopping_patience must be positive.")


def set_global_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def _cell_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "target": torch.stack([b["target"] for b in batch], dim=0),
        "metadata": [b["metadata"] for b in batch],
    }


def _build_optimizer(
    model: nn.Module,
    config: TrainConfig,
) -> torch.optim.Optimizer:
    opt_name = config.optimizer.lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if opt_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    return torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=0.9,
        weight_decay=config.weight_decay,
    )


def evaluate_model(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Run inference over a split loader and return loss + detailed metrics."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_meta: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=(device.type == "cuda"))
            targets = batch["target"].to(device, non_blocking=(device.type == "cuda"))
            logits = model(imgs)
            loss = criterion(logits, targets)
            bs = imgs.size(0)
            total_loss += float(loss.item()) * bs
            total_items += bs
            all_logits.append(logits.cpu())
            all_targets.append(targets.cpu())
            all_meta.extend(batch["metadata"])

    cat_logits = torch.cat(all_logits, dim=0)
    cat_targets = torch.cat(all_targets, dim=0)
    metrics = compute_braille_metrics(
        cat_logits,
        cat_targets,
        from_logits=True,
        metadata=all_meta,
    )
    metrics["loss"] = total_loss / max(1, total_items)
    return metrics


def train_baseline_cnn(
    train_dataset: DSBICellDataset,
    val_dataset: DSBICellDataset,
    *,
    model_config: BrailleCNNConfig | None = None,
    train_config: TrainConfig | None = None,
) -> dict[str, Any]:
    """Train BrailleCellCNN strictly on train_dataset and select best on val_dataset."""
    m_cfg = model_config or BrailleCNNConfig()
    t_cfg = train_config or TrainConfig()

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("train_dataset and val_dataset must both be non-empty.")

    set_global_seed(t_cfg.seed)
    device = resolve_device(t_cfg.device)

    g = torch.Generator()
    g.manual_seed(t_cfg.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=t_cfg.batch_size,
        shuffle=True,
        num_workers=t_cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=_cell_collate_fn,
        generator=g,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=t_cfg.batch_size,
        shuffle=False,
        num_workers=t_cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=_cell_collate_fn,
    )

    model = BrailleCellCNN(m_cfg).to(device)
    train_summary = train_dataset.summary()
    pos_weight_tensor: torch.Tensor | None = None
    if t_cfg.use_pos_weight:
        pos_weight_tensor = torch.tensor(
            train_summary["recommended_pos_weight"],
            dtype=torch.float32,
            device=device,
        )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = _build_optimizer(model, t_cfg)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ckpt_dir = Path(t_cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "best_model.pt"
    last_ckpt_path = ckpt_dir / "last_model.pt"

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    start_time = time.perf_counter()

    for epoch in range(1, t_cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=(device.type == "cuda"))
            targets = batch["target"].to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            optimizer.step()

            bs = imgs.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_count += bs

        train_loss = train_loss_sum / max(1, train_count)
        val_metrics = evaluate_model(model, val_loader, criterion, device)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_dot_precision": val_metrics["dot_precision"],
            "val_dot_recall": val_metrics["dot_recall"],
            "val_dot_f1": val_metrics["dot_f1"],
            "val_exact_cell_accuracy": val_metrics["exact_cell_accuracy"],
        }
        history.append(epoch_record)

        # Select checkpoint by validation dot F1 (plus tiny tie-breaker on exact cell acc)
        score = val_metrics["dot_f1"] + 1e-4 * val_metrics["exact_cell_accuracy"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": asdict(m_cfg),
                    "train_config": asdict(t_cfg),
                    "val_metrics": {
                        k: v
                        for k, v in val_metrics.items()
                        if k not in ("false_positive_examples", "false_negative_examples")
                    },
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improve += 1

        if epochs_without_improve >= t_cfg.early_stopping_patience:
            break

    elapsed_sec = time.perf_counter() - start_time
    torch.save(
        {
            "epoch": history[-1]["epoch"],
            "model_state_dict": model.state_dict(),
            "model_config": asdict(m_cfg),
            "train_config": asdict(t_cfg),
        },
        last_ckpt_path,
    )

    # Restore best validation checkpoint for final evaluation
    best_payload = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_payload["model_state_dict"])
    final_val_metrics = evaluate_model(model, val_loader, criterion, device)

    peak_mem_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    gpu_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    )

    hist_path = Path(t_cfg.history_path)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    full_summary = {
        "device": str(device),
        "gpu_name": gpu_name,
        "peak_gpu_memory_bytes": peak_mem_bytes,
        "peak_gpu_memory_mib": round(peak_mem_bytes / (1024.0 * 1024.0), 2),
        "elapsed_seconds": round(elapsed_sec, 2),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "model_config": asdict(m_cfg),
        "train_config": asdict(t_cfg),
        "train_dataset_summary": train_summary,
        "val_dataset_summary": val_dataset.summary(),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history": history,
        "final_val_metrics": final_val_metrics,
    }
    hist_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    return full_summary
