#!/usr/bin/env python3
"""
train_simplified_qpie_ants_bees.py
===================================================================

This script trains and evaluates a supervised hybrid classical-quantum image
classifier on the binary Hymenoptera Ants vs Bees dataset.

Architecture:
    RGB image
        -> ImageNet-pretrained ResNet-18 feature extractor
        -> 512-dimensional visual feature vector
        -> classical reducer: 512 -> reducer_hidden_dim -> 3 * n_qubits
        -> tanh bounding and scaling to [-pi/2, pi/2]
        -> three encoding rotations (RX, RY, RZ) on every qubit
        -> repeated variational RX-RY-RZ layers
        -> ring-connected CNOT entanglement
        -> one Pauli-Z expectation value from every qubit
        -> classical post-net
        -> two logits representing Ant and Bee

The ResNet-18 feature extractor is frozen by default. Training therefore
updates the classical reducer, the variational quantum circuit, and the final
classification layer. The backbone can optionally be trained end-to-end.

The encoding is described as "simplified QPIE-inspired" because the classical
feature reducer produces three rotation angles per qubit. It is a multi-axis
angle-encoding approximation and not a literal implementation of QPIE
amplitude encoding.

Outputs:
    - epoch_log.csv: per-epoch training and validation metrics.
    - last_checkpoint.pt: resumable model, optimizer, and scheduler state.
    - final_metrics.json: final metrics and metadata for each run.
    - model.pt: final trained model when checkpoint saving is enabled.
    - per_run_metrics.csv: results from all repeated runs.
    - summary_metrics.json: means and standard deviations across runs.
    - config.json: complete experiment configuration.
"""

import argparse
import csv
import json
import random
import time
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.datasets import ImageFolder

# =============================================================================
# Reproducibility
# =============================================================================

# Seed Python, NumPy, PyTorch, CUDA, and cuDNN so runs with the same seed have
# reproducible initialization, subset selection, and data-shuffling behavior.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# Experiment configuration
# =============================================================================

# Store dataset, architecture, optimization, runtime, and checkpoint settings
# in a serializable object that is also included in saved checkpoints.
@dataclass
class Config:
    data_root: str = os.path.join("/scratch", os.environ["USER"], "data")
    output_dir: str = os.path.join("/scratch", os.environ["USER"], "simplified_qpie_qtl_antsbees_runs")
    num_classes: int = 2
    image_size: int = 224

    batch_size: int = 32
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_step: int = 20
    lr_gamma: float = 0.1

    # n_qubits determines both circuit width and quantum-output dimension.
    # n_layers controls the number of trainable rotation-entanglement blocks.
    # The reducer emits three encoding angles for every qubit.
    n_qubits: int = 4
    n_layers: int = 2
    reducer_hidden_dim: int = 128

    freeze_backbone: bool = True
    pretrained_backbone: bool = True

    # Optional limits support smaller debugging or sample-controlled runs.
    max_train_samples: Optional[int] = None
    max_test_samples: Optional[int] = None

    num_workers: int = 2
    repeats: int = 1
    seed: int = 42
    device: str = "cuda"

    save_checkpoint: bool = True
    resume: bool = False


# Parse command-line options and return the resolved experiment configuration.
def parse_args() -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default=os.path.join("/scratch", os.environ["USER"], "data"))
    p.add_argument("--output_dir", type=str, default=os.path.join("/scratch", os.environ["USER"], "simplified_qpie_qtl_antsbees_runs"))
    p.add_argument("--num_classes", type=int, default=2)

    p.add_argument("--image_size", type=int, default=224)

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lr_step", type=int, default=20)
    p.add_argument("--lr_gamma", type=float, default=0.1)

    p.add_argument("--n_qubits", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--reducer_hidden_dim", type=int, default=128)

    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)

    # These flags invert the default frozen, ImageNet-pretrained backbone setup.
    p.add_argument("--train_backbone", action="store_true")
    p.add_argument("--no_pretrained_backbone", action="store_true")

    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--no_save_checkpoint", action="store_true")
    p.add_argument("--resume", action="store_true")

    args = p.parse_args()

    return Config(
        data_root=args.data_root,
        output_dir=args.output_dir,
        image_size=args.image_size,
        num_classes=args.num_classes,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_step=args.lr_step,
        lr_gamma=args.lr_gamma,
        n_qubits=args.n_qubits,
        n_layers=args.n_layers,
        reducer_hidden_dim=args.reducer_hidden_dim,
        freeze_backbone=(not args.train_backbone),
        pretrained_backbone=(not args.no_pretrained_backbone),
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
        num_workers=args.num_workers,
        repeats=args.repeats,
        seed=args.seed,
        device=args.device,
        save_checkpoint=(not args.no_save_checkpoint),
        resume=args.resume,
    )


# =============================================================================
# Ants vs Bees data preparation
# =============================================================================

# Return the complete dataset or a reproducibly selected random subset.
def maybe_subset(dataset, max_samples: Optional[int], seed: int):
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=max_samples, replace=False).tolist()
    return Subset(dataset, idx)


# Construct training and validation DataLoaders for the ImageFolder dataset.
def build_dataloaders(cfg: Config, seed: int):
    # Moderate augmentation helps limit overfitting on this small dataset.
    train_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        # ImageNet normalization matches the pretrained ResNet-18 backbone.
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Validation images are not randomly augmented, keeping evaluation stable.
    test_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Expected structure: hymenoptera_data/{train,val}/{ants,bees}.
    # This implementation uses a fixed dataset location; cfg.data_root is not
    # currently used to construct this path.
    data_dir = "/scratch/sr7849/data/hymenoptera_data"

    train_ds = ImageFolder(os.path.join(data_dir, "train"), transform=train_tfm)
    test_ds = ImageFolder(os.path.join(data_dir, "val"), transform=test_tfm)

    train_ds = maybe_subset(train_ds, cfg.max_train_samples, seed)
    test_ds = maybe_subset(test_ds, cfg.max_test_samples, seed)

    # A dedicated generator makes the training shuffle reproducible.
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=g,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, test_loader

# =============================================================================
# Simplified QPIE-inspired quantum layer
# =============================================================================
class SimplifiedQPIEQuantumLayer(nn.Module):
    """
    Process a [batch, 3 * n_qubits] angle tensor with a differentiable VQC.

    Every qubit receives three data-dependent RX, RY, and RZ rotations. These
    are followed by configurable trainable rotation-entanglement blocks and
    Pauli-Z measurement. This is multi-axis angle encoding rather than literal
    amplitude encoding.
    """

    def __init__(self, n_qubits: int = 4, n_layers: int = 2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        # default.qubit is a local state-vector simulator, not quantum hardware.
        self.dev = qml.device("default.qubit", wires=n_qubits)

        # Each variational layer has three trainable angles per qubit.
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        # The Torch interface allows joint optimization of classical and
        # quantum parameters through simulator backpropagation.
        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            # Restore the semantic layout: one RX/RY/RZ triplet per qubit.
            inputs = qml.math.reshape(inputs, (n_qubits, 3))

            # Encode the reduced ResNet features as three rotations per qubit.
            for q in range(n_qubits):
                qml.RX(inputs[q, 0], wires=q)
                qml.RY(inputs[q, 1], wires=q)
                qml.RZ(inputs[q, 2], wires=q)

            for l in range(n_layers):
                # Trainable RX-RY-RZ rotations form the variational component.
                for q in range(n_qubits):
                    qml.RX(weights[l, q, 0], wires=q)
                    qml.RY(weights[l, q, 1], wires=q)
                    qml.RZ(weights[l, q, 2], wires=q)

                # Nearest-neighbor CNOTs plus the wraparound connection create
                # a ring topology in which every qubit is entangled.
                for q in range(n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                if n_qubits > 1:
                    qml.CNOT(wires=[n_qubits - 1, 0])

            # Return one continuous expectation value in [-1, 1] per qubit.
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

        self.layer = qml.qnn.TorchLayer(circuit, weight_shapes)

    # Evaluate the non-batched QNode once per sample and restore the outputs to
    # the original PyTorch device for downstream classification.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_device = x.device
        x_cpu = x.to("cpu")

        outs = []
        for i in range(x_cpu.size(0)):
            out = self.layer(x_cpu[i])
            outs.append(out)
        out = torch.stack(outs, dim=0)

        return out.to(original_device)


# =============================================================================
# Complete hybrid transfer-learning model
# =============================================================================

# Combine ResNet-18 feature extraction, classical feature reduction, the
# simplified QPIE-inspired circuit, and a binary classification post-net.
class SimplifiedQPIEQTL(nn.Module):
    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        num_classes: int = 10,
        reducer_hidden_dim: int = 128,
        freeze_backbone: bool = True,
        pretrained_backbone: bool = True,
    ):
        super().__init__()

        # Use ImageNet weights unless random backbone initialization is chosen.
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        backbone = resnet18(weights=weights)
        # Remove ResNet-18's original ImageNet classifier while retaining the
        # convolutional body and global pooling, which output 512 features.
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])

        # Freezing preserves transferred features and reduces training cost.
        if freeze_backbone:
            for p in self.feature_extractor.parameters():
                p.requires_grad = False

        self.n_qubits = n_qubits

        # Produce exactly three bounded encoding angles for each qubit.
        self.reducer = nn.Sequential(
            nn.Linear(512, reducer_hidden_dim),
            nn.ReLU(),
            nn.Linear(reducer_hidden_dim, 3 * n_qubits),
        )

        self.quantum = SimplifiedQPIEQuantumLayer(
            n_qubits=n_qubits,
            n_layers=n_layers,
        )
        # Convert quantum expectation values into Ant/Bee class logits.
        self.post_net = nn.Linear(n_qubits, num_classes)

    # Execute the complete classical-quantum-classical forward pipeline.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.feature_extractor(x)
        feats = feats.view(feats.size(0), -1)

        angles = self.reducer(feats)
        # Bound data-dependent rotations to a stable [-pi/2, pi/2] interval.
        angles = torch.tanh(angles) * (torch.pi / 2.0)

        q_out = self.quantum(angles)
        logits = self.post_net(q_out.float())
        return logits


# =============================================================================
# Metrics and parameter accounting
# =============================================================================

# Count all parameters that receive gradient-based updates.
def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# Count trainable parameters specifically inside the quantum layer.
def count_quantum_parameters(model: SimplifiedQPIEQTL) -> int:
    return count_trainable_parameters(model.quantum)


# Count trainable non-quantum parameters by subtraction.
def count_classical_trainable_parameters(model: SimplifiedQPIEQTL) -> int:
    return count_trainable_parameters(model) - count_quantum_parameters(model)


# Evaluate loss, accuracy, macro precision/recall/F1, and ROC-AUC without
# constructing gradient graphs.
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    y_true, y_pred, y_prob = [], [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        total_loss += loss.item() * x.size(0)
        y_true.extend(y.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    # Macro averaging gives Ants and Bees equal importance.
    out = {
        "loss": float(avg_loss),
        "accuracy": float(accuracy_score(y_true, y_pred) * 100.0),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    try:
        # Binary AUC uses the probability assigned to class index 1. The other
        # branch keeps the helper reusable for multiclass adaptations.
        if len(np.unique(y_true)) == 2:
            out["auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            out["auc"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
    except ValueError:
        out["auc"] = float("nan")

    return out


# =============================================================================
# Training, logging, and checkpointing
# =============================================================================

# Train, evaluate, log, and checkpoint one seeded experimental repetition.
def train_one_run(cfg: Config, run_idx: int, seed: int, resume: bool = False):
    set_seed(seed)

    device = torch.device(
        cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )

    train_loader, test_loader = build_dataloaders(cfg, seed)

    model = SimplifiedQPIEQTL(
        n_qubits=cfg.n_qubits,
        n_layers=cfg.n_layers,
        num_classes=cfg.num_classes,
        reducer_hidden_dim=cfg.reducer_hidden_dim,
        freeze_backbone=cfg.freeze_backbone,
        pretrained_backbone=cfg.pretrained_backbone,
    ).to(device)

    # Cross-entropy accepts the two raw Ant/Bee logits directly.
    criterion = nn.CrossEntropyLoss()
    # Only parameters with requires_grad=True are optimized, excluding the
    # frozen feature extractor under the default transfer strategy.
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_step, gamma=cfg.lr_gamma
    )

    # Encode seed, circuit width, and depth in each run directory name.
    run_dir = Path(cfg.output_dir) / f"run_{run_idx}_seed_{seed}_q{cfg.n_qubits}_d{cfg.n_layers}"
    run_dir.mkdir(parents=True, exist_ok=True)

    ckpt_last_path = run_dir / "last_checkpoint.pt"
    epoch_csv_path = run_dir / "epoch_log.csv"

    start_epoch = 0
    # Resume the model and complete optimization state from the most recently
    # completed epoch when requested.
    if resume and ckpt_last_path.exists():
        checkpoint = torch.load(ckpt_last_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming from checkpoint: {ckpt_last_path}")
        print(f"Starting from epoch {start_epoch + 1}")
    else:
        # A new run creates a fresh epoch-level metric history.
        with open(epoch_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "train_acc",
                "test_loss", "test_acc",
                "precision", "recall", "f1_score", "auc",
                "epoch_time_sec"
            ])

    start = time.perf_counter()

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Evaluate both splits after every epoch to expose convergence and
        # possible overfitting in the saved learning curve.
        train_metrics_epoch = evaluate(model, train_loader, criterion, device)
        test_metrics_epoch = evaluate(model, test_loader, criterion, device)
        elapsed = time.perf_counter() - start

        with open(epoch_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                train_metrics_epoch["loss"],
                train_metrics_epoch["accuracy"],
                test_metrics_epoch["loss"],
                test_metrics_epoch["accuracy"],
                test_metrics_epoch["precision"],
                test_metrics_epoch["recall"],
                test_metrics_epoch["f1"],
                test_metrics_epoch["auc"],
                elapsed,
            ])

        # Save a resumable checkpoint after every epoch. It includes classical
        # and quantum model weights, Adam state, scheduler state, the completed
        # epoch index, and the complete configuration. Reusing one path keeps
        # only the latest safe recovery point.
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "config": asdict(cfg),
            },
            ckpt_last_path,
        )

        print(
            f"Epoch {epoch + 1:03d}/{cfg.epochs} | "
            f"train_acc={train_metrics_epoch['accuracy']:.2f}% | "
            f"test_acc={test_metrics_epoch['accuracy']:.2f}% | "
            f"test_loss={test_metrics_epoch['loss']:.4f}"
        )

    training_time = time.perf_counter() - start

    train_metrics = evaluate(model, train_loader, criterion, device)
    test_metrics = evaluate(model, test_loader, criterion, device)

    # Combine final performance with architecture, optimization, runtime,
    # parameter-count, and dataset metadata.
    result = {
        "run_idx": run_idx,
        "seed": seed,
        "dataset": "Hymenoptera (Ants vs Bees)",
        "method": "Simplified QPIE-inspired QTL",
        "classical_backbone": "ResNet18",
        "transfer_strategy": "frozen_feature_extractor" if cfg.freeze_backbone else "end_to_end",
        "input_encoding": "multi_axis_angle_encoding_rx_ry_rz",
        "qubits": cfg.n_qubits,
        "circuit_depth": cfg.n_layers,
        "classes": cfg.num_classes,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "optimizer": "Adam",
        "learning_rate": cfg.lr,
        "lr_step": cfg.lr_step,
        "lr_gamma": cfg.lr_gamma,
        "weight_decay": cfg.weight_decay,
        "train_loss": train_metrics["loss"],
        "train_acc": train_metrics["accuracy"],
        "test_loss": test_metrics["loss"],
        "test_acc": test_metrics["accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1_score": test_metrics["f1"],
        "auc": test_metrics["auc"],
        "training_time_sec": training_time,
        "num_classical_parameters": count_classical_trainable_parameters(model),
        "num_quantum_parameters": count_quantum_parameters(model),
        "train_samples": len(train_loader.dataset),
        "test_samples": len(test_loader.dataset),
    }

    # Save readable final results independently of the binary checkpoint.
    with open(run_dir / "final_metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    if cfg.save_checkpoint:
        # model.pt is the final reuse/inference artifact. Unlike the resumable
        # checkpoint, it intentionally omits optimizer and scheduler state.
        ckpt_path = run_dir / "model.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": asdict(cfg),
                "result": result,
            },
            ckpt_path,
        )

    return result


# =============================================================================
# Repeated-run aggregation and output
# =============================================================================

# Calculate means and standard deviations for metrics that vary across seeds.
def summarize_results(results: List[Dict[str, float]]) -> Dict[str, float]:
    if not results:
        return {}

    numeric_keys = [
        "train_loss", "train_acc", "test_loss", "test_acc",
        "precision", "recall", "f1_score", "auc",
        "training_time_sec", "num_classical_parameters", "num_quantum_parameters",
    ]

    summary = {}
    for key in numeric_keys:
        vals = np.array([r[key] for r in results], dtype=float)
        summary[f"{key}_mean"] = float(np.nanmean(vals))
        summary[f"{key}_std"] = float(np.nanstd(vals))

    # Shared experimental metadata is copied rather than averaged.
    first = results[0]
    for key in [
        "dataset", "method", "classical_backbone", "transfer_strategy",
        "input_encoding", "qubits", "circuit_depth", "classes",
        "epochs", "batch_size", "optimizer", "learning_rate",
        "lr_step", "lr_gamma", "weight_decay", "train_samples", "test_samples",
    ]:
        summary[key] = first[key]

    return summary


# Save the complete configuration, per-run table, and aggregate summary.
def save_results(cfg: Config, per_run: List[Dict[str, float]], summary: Dict[str, float]):
    outdir = Path(cfg.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    with open(outdir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    if per_run:
        with open(outdir / "per_run_metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_run[0].keys()))
            writer.writeheader()
            writer.writerows(per_run)

    with open(outdir / "summary_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved outputs to: {outdir}")


# =============================================================================
# Main entry point
# =============================================================================

# Validate the binary experiment, execute every repetition, and save results.
def main():
    cfg = parse_args()

    # The current dataset and output metadata are explicitly binary.
    if cfg.num_classes != 2:
        raise ValueError("This script is intended for 2-class Ants vs Bees.")
    # Ring entanglement is intended for at least two qubits.
    if cfg.n_qubits < 2:
        raise ValueError("Use at least 2 qubits.")

    print(json.dumps(asdict(cfg), indent=2))

    per_run = []
    for run_idx in range(cfg.repeats):
        seed = cfg.seed + run_idx
        print(f"\n=== Run {run_idx + 1}/{cfg.repeats} | seed={seed} ===")
        result = train_one_run(cfg, run_idx, seed, resume=cfg.resume)
        per_run.append(result)
        print(json.dumps(result, indent=2))

    summary = summarize_results(per_run)
    save_results(cfg, per_run, summary)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


# Importing this file exposes its components without automatically training.
if __name__ == "__main__":
    main()
