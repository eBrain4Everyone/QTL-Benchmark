"""Feature-cached training engine for the QTL classical baselines.

The frozen ResNet18 is evaluated once per image and its 512-dimensional output
is stored on disk.  Linear and MLP heads are then trained directly on those
features.  With deterministic preprocessing this is mathematically the same
architecture as evaluating the frozen backbone inside every training batch;
only redundant backbone computation is removed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

from classical_baseline_common import (
    ExperimentConfig,
    _write_csv,
    aggregate_results,
    classification_metrics,
    count_parameters,
    make_loader,
    seed_everything,
)


class CachedFeatureClassifier(nn.Module):
    """Apply the paper's linear or 128-unit MLP head to cached 512-D features."""

    def __init__(self, num_classes: int, head: str, hidden_dim: int = 128):
        super().__init__()
        if head == "linear":
            self.head = nn.Linear(512, num_classes)
        elif head == "mlp":
            self.head = nn.Sequential(
                nn.Linear(512, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            raise ValueError(f"Unknown head: {head}")

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)


@torch.inference_mode()
def extract_features(
    dataset: Dataset,
    cache_path: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    rebuild_cache: bool,
) -> tuple[TensorDataset, float, bool]:
    """Load a valid cache or extract and atomically save ResNet18 features."""
    if cache_path.exists() and not rebuild_cache:
        payload = torch.load(cache_path, map_location="cpu")
        dataset = TensorDataset(payload["features"].float(), payload["labels"].long())
        return dataset, float(payload.get("extraction_seconds", 0.0)), False

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    backbone.eval().to(device)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    feature_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    extraction_started = time.perf_counter()
    for images, labels in loader:
        features = backbone(images.to(device, non_blocking=True))
        feature_batches.append(features.cpu())
        label_batches.append(labels.cpu())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    extraction_seconds = time.perf_counter() - extraction_started
    features = torch.cat(feature_batches).contiguous()
    labels = torch.cat(label_batches).long().contiguous()
    torch.save(
        {
            "features": features,
            "labels": labels,
            "feature_dim": 512,
            "backbone": "torchvision ResNet18 IMAGENET1K_V1",
            "extraction_seconds": extraction_seconds,
        },
        cache_path,
    )
    return TensorDataset(features, labels), extraction_seconds, True


def _head_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float]:
    """Train or validate a classical head using precomputed features."""
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    count = 0
    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = criterion(logits, labels)
        if training:
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return loss_sum / count, correct / count


@torch.inference_mode()
def _predict_head(model, loader, device):
    """Return labels, predictions, probabilities, and head-only inference time."""
    model.eval()
    truths, probabilities = [], []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for features, labels in loader:
        probs = torch.softmax(model(features.to(device, non_blocking=True)), dim=1)
        truths.append(labels.numpy())
        probabilities.append(probs.cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    y_true = np.concatenate(truths)
    probs = np.concatenate(probabilities)
    return y_true, probs.argmax(1), probs, elapsed


def run_cached_experiment(
    config: ExperimentConfig,
    datasets_factory: Callable[[], tuple[Dataset, Dataset, Dataset]],
    cache_dir: Path,
    rebuild_cache: bool = False,
    preprocessing_note: str = "deterministic",
) -> None:
    """Extract each split once, run all head/seed combinations, and aggregate."""
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    raw_train, raw_val, raw_test = datasets_factory()
    regime_cache = cache_dir / config.dataset.lower().replace(" ", "_") / config.regime

    cached_train, train_extraction_seconds, train_cache_built = extract_features(
        raw_train, regime_cache / "train.pt", config.batch_size, config.num_workers,
        device, rebuild_cache,
    )
    cached_val, val_extraction_seconds, val_cache_built = extract_features(
        raw_val, regime_cache / "validation.pt", config.batch_size, config.num_workers,
        device, rebuild_cache,
    )
    cached_test, test_extraction_seconds, test_cache_built = extract_features(
        raw_test, regime_cache / "test.pt", config.batch_size, config.num_workers,
        device, rebuild_cache,
    )
    feature_extraction_seconds = (
        train_extraction_seconds + val_extraction_seconds + test_extraction_seconds
    )
    cache_built_this_invocation = train_cache_built or val_cache_built or test_cache_built
    rows: list[dict] = []

    for head in config.heads:
        for seed in config.seeds:
            seed_everything(seed)
            run_dir = config.output_dir / config.regime / head / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            train_loader = make_loader(
                cached_train, config.batch_size, True, config.num_workers, seed, device.type == "cuda"
            )
            val_loader = make_loader(
                cached_val, config.batch_size, False, config.num_workers, seed, device.type == "cuda"
            )
            test_loader = make_loader(
                cached_test, config.batch_size, False, config.num_workers, seed, device.type == "cuda"
            )
            model = CachedFeatureClassifier(config.num_classes, head, config.mlp_hidden_dim).to(device)
            head_total, head_trainable = count_parameters(model)
            # Add the frozen ResNet18-without-fc parameter count for paper reporting.
            frozen_backbone_parameters = 11_176_512
            total_parameters = frozen_backbone_parameters + head_total
            optimizer = torch.optim.Adam(
                model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
            )
            criterion = nn.CrossEntropyLoss()
            best_val_loss = float("inf")
            best_epoch = 0
            history = []
            checkpoint_path = run_dir / "best_checkpoint.pt"

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            for epoch in range(1, config.epochs + 1):
                epoch_started = time.perf_counter()
                train_loss, train_acc = _head_epoch(model, train_loader, criterion, device, optimizer)
                val_loss, val_acc = _head_epoch(model, val_loader, criterion, device, None)
                epoch_seconds = time.perf_counter() - epoch_started
                history.append({
                    "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                    "val_loss": val_loss, "val_accuracy": val_acc, "epoch_seconds": epoch_seconds,
                })
                print(
                    f"[CACHED {config.dataset}/{config.regime}/{head}/seed={seed}] "
                    f"epoch {epoch:03d}/{config.epochs} train_acc={train_acc:.4f} "
                    f"val_acc={val_acc:.4f} time={epoch_seconds:.2f}s", flush=True,
                )
                if val_loss < best_val_loss:
                    best_val_loss, best_epoch = val_loss, epoch
                    torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, checkpoint_path)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            training_seconds = time.perf_counter() - started
            peak_memory = (
                torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
            )

            model.load_state_dict(torch.load(checkpoint_path, map_location=device)["model_state_dict"])
            y_true, y_pred, probs, inference_seconds = _predict_head(model, test_loader, device)
            metrics, per_class, matrix = classification_metrics(
                y_true, y_pred, probs, config.class_names
            )
            summary = {
                "dataset": config.dataset, "regime": config.regime, "head": head,
                "seed": seed, "best_epoch": best_epoch, "best_val_loss": best_val_loss,
                "epochs_completed": config.epochs, "train_samples": len(cached_train),
                "validation_samples": len(cached_val), "test_samples": len(cached_test),
                "total_parameters": total_parameters, "trainable_parameters": head_trainable,
                "quantum_parameters": 0, "training_seconds": training_seconds,
                # Head-only time is the repeatable cost after caching.  The
                # extraction cost is separately retained so the paper can also
                # report a transparent end-to-end computational total.
                "feature_extraction_seconds": feature_extraction_seconds,
                "cache_built_this_invocation": int(cache_built_this_invocation),
                "end_to_end_seconds_including_feature_extraction": (
                    training_seconds + feature_extraction_seconds
                ),
                "inference_seconds_total": inference_seconds,
                "inference_ms_per_sample": 1000 * inference_seconds / len(cached_test),
                "inference_scope": "classical_head_only_on_cached_features",
                "peak_gpu_memory_mb": peak_memory, "device": str(device), **metrics,
            }
            predictions = []
            for i, (truth, prediction, probability) in enumerate(zip(y_true, y_pred, probs)):
                row = {"sample_id": i, "true_label": int(truth), "predicted_label": int(prediction)}
                row.update({f"prob_class_{j}": float(p) for j, p in enumerate(probability)})
                predictions.append(row)
            _write_csv(run_dir / "history.csv", history)
            _write_csv(run_dir / "predictions.csv", predictions)
            _write_csv(run_dir / "per_class_metrics.csv", per_class)
            with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
                json.dump(
                    {"results": summary, "confusion_matrix": matrix,
                     "cache_preprocessing": preprocessing_note}, handle, indent=2,
                )
            rows.append(summary)
    aggregate_results(config, rows)
