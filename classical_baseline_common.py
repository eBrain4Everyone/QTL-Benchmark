"""Shared training and evaluation utilities for the QTL classical baselines.

The module implements the two classical heads used in the controlled study:

1. Linear: frozen ImageNet-pretrained ResNet18 -> Linear(512, classes)
2. MLP:    frozen ImageNet-pretrained ResNet18 -> 512 -> 128 -> ReLU -> classes

Only the classifier head is optimized.  Every run saves its best validation-loss
checkpoint, complete test predictions, per-class metrics, learning history, and
resource/timing statistics.  It also aggregates the requested three seeds using
mean, sample standard deviation, and sample variance.
"""

from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18


@dataclass(frozen=True)
class ExperimentConfig:
    """All settings that must be recorded to reproduce one experiment family."""

    dataset: str
    regime: str
    num_classes: int
    class_names: tuple[str, ...]
    output_dir: Path
    epochs: int = 80
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    num_workers: int = 4
    device: str = "cuda"
    seeds: tuple[int, ...] = (42, 123, 600)
    heads: tuple[str, ...] = ("linear", "mlp")
    mlp_hidden_dim: int = 128


class FrozenResNet18Classifier(nn.Module):
    """Frozen ResNet18 feature extractor followed by a trainable classical head."""

    def __init__(self, num_classes: int, head: str, mlp_hidden_dim: int = 128):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        backbone.fc = nn.Identity()
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        self.backbone = backbone

        if head == "linear":
            self.head = nn.Linear(512, num_classes)
        elif head == "mlp":
            self.head = nn.Sequential(
                nn.Linear(512, mlp_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(mlp_hidden_dim, num_classes),
            )
        else:
            raise ValueError(f"Unknown head '{head}'. Choose 'linear' or 'mlp'.")

    def train(self, mode: bool = True):
        """Keep the frozen backbone in evaluation mode while training the head."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract the shared 512-D representation and return class logits."""
        with torch.no_grad():
            features = self.backbone(images)
        return self.head(features)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch while requesting deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:  # Compatibility with older PyTorch releases.
        torch.use_deterministic_algorithms(True)


def _seed_worker(worker_id: int) -> None:
    """Give every data-loader worker a deterministic, run-specific RNG state."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    """Construct a reproducible loader; only the training loader is shuffled."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return total and trainable parameters, keeping frozen-backbone cost visible."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return total, trainable


def _epoch_pass(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float]:
    """Run one training or validation epoch and return mean loss and accuracy."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    seen = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        if training:
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += batch_size

    return total_loss / seen, correct / seen


@torch.inference_mode()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return labels, predictions, probabilities, and synchronized inference time."""
    model.eval()
    labels_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        probabilities = torch.softmax(model(images), dim=1)
        labels_all.append(labels.numpy())
        probabilities_all.append(probabilities.cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    y_true = np.concatenate(labels_all)
    probabilities = np.concatenate(probabilities_all)
    y_pred = probabilities.argmax(axis=1)
    return y_true, y_pred, probabilities, elapsed


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
) -> tuple[dict[str, float], list[dict[str, float]], list[list[int]]]:
    """Compute paper-level aggregate metrics plus per-class error information."""
    labels = np.arange(len(class_names))
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_cls, r_cls, f_cls, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    if len(class_names) == 2:
        auc = roc_auc_score(y_true, probabilities[:, 1])
        auc_macro = auc
    else:
        auc = roc_auc_score(
            y_true, probabilities, labels=labels, multi_class="ovr", average="weighted"
        )
        auc_macro = roc_auc_score(
            y_true, probabilities, labels=labels, multi_class="ovr", average="macro"
        )

    aggregate = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_w),
        "recall_weighted": float(recall_w),
        "f1_weighted": float(f1_w),
        "precision_macro": float(precision_m),
        "recall_macro": float(recall_m),
        "f1_macro": float(f1_m),
        "roc_auc_weighted_ovr": float(auc),
        "roc_auc_macro_ovr": float(auc_macro),
        "cross_entropy": float(log_loss(y_true, probabilities, labels=labels)),
    }
    per_class = [
        {
            "class_index": int(index),
            "class_name": class_names[index],
            "precision": float(p_cls[index]),
            "recall": float(r_cls[index]),
            "f1": float(f_cls[index]),
            "support": int(support[index]),
        }
        for index in labels
    ]
    matrix = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return aggregate, per_class, matrix


def _write_csv(path: Path, rows: Iterable[dict]) -> None:
    """Write a list of flat dictionaries with stable column names."""
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _json_ready_config(config: ExperimentConfig) -> dict:
    """Convert the immutable config into values accepted by JSON."""
    result = asdict(config)
    result["output_dir"] = str(config.output_dir)
    return result


def run_one(
    config: ExperimentConfig,
    head: str,
    seed: int,
    datasets_factory: Callable[[int], tuple[Dataset, Dataset, Dataset]],
) -> dict[str, float | int | str]:
    """Train one head/seed and evaluate only its best validation checkpoint."""
    seed_everything(seed)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    run_dir = config.output_dir / config.regime / head / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Split construction uses a fixed split seed inside each dataset script.  The
    # run seed therefore changes training randomness but never test membership.
    train_dataset, val_dataset, test_dataset = datasets_factory(seed)
    pin_memory = device.type == "cuda"
    train_loader = make_loader(
        train_dataset, config.batch_size, True, config.num_workers, seed, pin_memory
    )
    val_loader = make_loader(
        val_dataset, config.batch_size, False, config.num_workers, seed, pin_memory
    )
    test_loader = make_loader(
        test_dataset, config.batch_size, False, config.num_workers, seed, pin_memory
    )

    model = FrozenResNet18Classifier(
        config.num_classes, head=head, mlp_hidden_dim=config.mlp_hidden_dim
    ).to(device)
    total_params, trainable_params = count_parameters(model)
    optimizer = torch.optim.Adam(
        model.head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    checkpoint_path = run_dir / "best_checkpoint.pt"
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    train_started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        train_loss, train_accuracy = _epoch_pass(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_accuracy = _epoch_pass(model, val_loader, criterion, device, None)
        epoch_seconds = time.perf_counter() - epoch_started
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "epoch_seconds": epoch_seconds,
            }
        )
        print(
            f"[{config.dataset}/{config.regime}/{head}/seed={seed}] "
            f"epoch {epoch:03d}/{config.epochs} train_loss={train_loss:.5f} "
            f"train_acc={train_accuracy:.4f} val_loss={val_loss:.5f} "
            f"val_acc={val_accuracy:.4f} time={epoch_seconds:.1f}s",
            flush=True,
        )

        # Validation loss, never test accuracy, determines the selected model.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "head": head,
                    "seed": seed,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "config": _json_ready_config(config),
                },
                checkpoint_path,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - train_started
    peak_gpu_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    # The checkpoint is produced by this same trusted script.  Omitting the newer
    # ``weights_only`` argument preserves compatibility with older HPC PyTorch builds.
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    y_true, y_pred, probabilities, inference_seconds = predict(model, test_loader, device)
    metrics, per_class, matrix = classification_metrics(
        y_true, y_pred, probabilities, config.class_names
    )

    summary: dict[str, float | int | str] = {
        "dataset": config.dataset,
        "regime": config.regime,
        "head": head,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_completed": config.epochs,
        "train_samples": len(train_dataset),
        "validation_samples": len(val_dataset),
        "test_samples": len(test_dataset),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "quantum_parameters": 0,
        "training_seconds": training_seconds,
        "inference_seconds_total": inference_seconds,
        "inference_ms_per_sample": 1000.0 * inference_seconds / len(test_dataset),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "device": str(device),
        **metrics,
    }
    prediction_rows = []
    for sample_id, (truth, prediction, probs) in enumerate(
        zip(y_true, y_pred, probabilities)
    ):
        row = {
            "sample_id": sample_id,
            "true_label": int(truth),
            "predicted_label": int(prediction),
        }
        row.update({f"prob_class_{i}": float(value) for i, value in enumerate(probs)})
        prediction_rows.append(row)

    _write_csv(run_dir / "history.csv", history)
    _write_csv(run_dir / "predictions.csv", prediction_rows)
    _write_csv(run_dir / "per_class_metrics.csv", per_class)
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"config": _json_ready_config(config), "results": summary, "confusion_matrix": matrix},
            handle,
            indent=2,
        )
    return summary


def aggregate_results(config: ExperimentConfig, rows: Sequence[dict]) -> None:
    """Save raw runs and mean/std/variance summaries separately for each head."""
    aggregate_dir = config.output_dir / config.regime
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(aggregate_dir / "all_seed_results.csv", rows)

    identifiers = {
        "dataset",
        "regime",
        "head",
        "device",
        "seed",
        "best_epoch",
        "epochs_completed",
        "train_samples",
        "validation_samples",
        "test_samples",
        "total_parameters",
        "trainable_parameters",
        "quantum_parameters",
    }
    aggregate_rows: list[dict] = []
    for head in config.heads:
        head_rows = [row for row in rows if row["head"] == head]
        result: dict[str, float | int | str] = {
            "dataset": config.dataset,
            "regime": config.regime,
            "head": head,
            "num_seeds": len(head_rows),
            "seeds": ";".join(str(row["seed"]) for row in head_rows),
            "total_parameters": head_rows[0]["total_parameters"],
            "trainable_parameters": head_rows[0]["trainable_parameters"],
        }
        numeric_keys = [
            key
            for key, value in head_rows[0].items()
            if key not in identifiers and isinstance(value, (int, float))
        ]
        for key in numeric_keys:
            values = np.asarray([float(row[key]) for row in head_rows], dtype=np.float64)
            result[f"{key}_mean"] = float(values.mean())
            result[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            result[f"{key}_variance"] = float(values.var(ddof=1)) if len(values) > 1 else 0.0
        aggregate_rows.append(result)
    _write_csv(aggregate_dir / "aggregate_mean_std_variance.csv", aggregate_rows)


def run_experiment(
    config: ExperimentConfig,
    datasets_factory: Callable[[int], tuple[Dataset, Dataset, Dataset]],
) -> None:
    """Run every requested classical head and seed, then aggregate the results."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with (config.output_dir / f"config_{config.regime}.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_ready_config(config), handle, indent=2)
    rows = [
        run_one(config, head, seed, datasets_factory)
        for head in config.heads
        for seed in config.seeds
    ]
    aggregate_results(config, rows)
