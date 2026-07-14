#!/usr/bin/env python3
"""
train_dqn_qtl_fashionmnist.py
=================================================================

This script trains and evaluates a supervised hybrid classical-quantum image
classifier on the 10-class Fashion-MNIST dataset.

Architecture:
    Fashion-MNIST grayscale image
        -> conversion to three identical channels and resize to 224 x 224
        -> ImageNet-pretrained ResNet-18 feature extractor
        -> 512-dimensional visual feature vector
        -> classical pre-net: 512 -> pre_hidden_dim -> n_qubits
        -> tanh bounding and scaling to [-pi/2, pi/2]
        -> RY angle encoding
        -> variational quantum circuit with RX-RY-RZ rotations
        -> ring-connected CNOT entanglement
        -> Pauli-Z expectation value from every qubit
        -> classical post-net: n_qubits -> 10 class logits

The ResNet-18 feature extractor is frozen by default. Training therefore updates the classical pre-net, the dressed quantum network, and the final classification post-net. 
Here, DQN means Dressed Quantum Network, following the architecture adopted from the quantum-transfer-learning dementia paper.

Outputs:
    - epoch_log.csv: per-epoch training and test metrics.
    - last_checkpoint.pt: resumable model/optimizer/scheduler state.
    - final_metrics.json: final results and metadata for one run.
    - model.pt: final trained model when checkpoint saving is enabled.
    - per_run_metrics.csv: results from all repeated runs.
    - summary_metrics.json: means and standard deviations across runs.
    - config.json: complete experiment configuration.
"""

import argparse
import csv
import json
import os
import random
import time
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


# =============================================================================
# Reproducibility
# =============================================================================

# Seed Python, NumPy, PyTorch, CUDA, and cuDNN so repeated experiments can be
# reproduced when the same seed and software environment are used.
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
# in one object that can also be serialized into checkpoints and JSON files.
@dataclass
class Config:
    data_root: str = os.path.join("/scratch", os.environ["USER"], "data")
    output_dir: str = os.path.join(
        "/scratch", os.environ["USER"], "dqn_qtl_fashionmnist_runs"
    )

    # Images are resized for ResNet-18; Fashion-MNIST has 10 classes.
    image_size: int = 224
    num_classes: int = 10

    batch_size: int = 32
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_step: int = 20
    lr_gamma: float = 0.1

    # n_qubits is both the compressed feature dimension and circuit width.
    # n_layers controls the number of rotation-entanglement circuit blocks.
    n_qubits: int = 4
    n_layers: int = 2
    pre_hidden_dim: int = 128

    backbone_name: str = "resnet18"
    freeze_backbone: bool = True
    pretrained_backbone: bool = True

    # Optional limits are useful for debugging or sample-controlled studies.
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
    p.add_argument("--output_dir", type=str, default=os.path.join("/scratch", os.environ["USER"], "dqn_qtl_fashionmnist_runs"))

    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--num_classes", type=int, default=10)

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lr_step", type=int, default=20)
    p.add_argument("--lr_gamma", type=float, default=0.1)

    p.add_argument("--n_qubits", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--pre_hidden_dim", type=int, default=128)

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
        pre_hidden_dim=args.pre_hidden_dim,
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
# Fashion-MNIST data preparation
# =============================================================================

# Return the full dataset or a random subset selected without replacement.
def maybe_subset(dataset, max_samples: Optional[int], seed: int):
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=max_samples, replace=False).tolist()
    return Subset(dataset, idx)


# Build reproducibly shuffled training and deterministic test DataLoaders.
def build_dataloaders(cfg: Config, seed: int):
    tfm = transforms.Compose([
        # Fashion-MNIST contains one-channel 28 x 28 images. ResNet-18 expects
        # three input channels, so the grayscale channel is replicated three
        # times without changing the underlying image information.
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),

        # ImageNet normalization matches the pretrained ResNet-18 backbone.
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Load the official 60,000-image training and 10,000-image test splits.
    train_ds = datasets.FashionMNIST(
        root=cfg.data_root, train=True, download=True, transform=tfm
    )
    test_ds = datasets.FashionMNIST(
        root=cfg.data_root, train=False, download=True, transform=tfm
    )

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
# Dressed quantum layer
# =============================================================================

# Implement the Dressed Quantum Network circuit using angle encoding,
# trainable RX-RY-RZ rotations, CNOT ring entanglement, and Pauli-Z readout.
class DQNAngleQuantumLayer(nn.Module):
    def __init__(self, n_qubits: int = 4, n_layers: int = 2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # default.qubit is a local state-vector simulator, not quantum hardware.
        self.dev = qml.device("default.qubit", wires=n_qubits)

        # Each circuit layer has three trainable angles per qubit.
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        # The Torch interface enables joint differentiation of classical and
        # quantum parameters through the simulated circuit.
        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            # Encode one compressed classical feature on each qubit.
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)

            for l in range(n_layers):
                # General trainable single-qubit rotations form the variational
                # portion of each circuit block.
                for q in range(n_qubits):
                    qml.RX(weights[l, q, 0], wires=q)
                    qml.RY(weights[l, q, 1], wires=q)
                    qml.RZ(weights[l, q, 2], wires=q)

                # Adjacent CNOTs plus the final-to-first connection create a
                # ring topology in which all qubits participate in entanglement.
                for q in range(n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                if n_qubits > 1:
                    qml.CNOT(wires=[n_qubits - 1, 0])

            # Return one expectation value in [-1, 1] from every qubit.
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        # TorchLayer registers the circuit weights as PyTorch parameters.
        self.layer = qml.qnn.TorchLayer(circuit, weight_shapes)

    # Evaluate the non-batched QNode once per sample and stack its outputs.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(x.size(0)):
            outs.append(self.layer(x[i]))
        return torch.stack(outs, dim=0)


# =============================================================================
# Complete hybrid transfer-learning model
# =============================================================================

# Combine frozen ResNet-18 features, a classical pre-net, the dressed quantum
# layer, and a classical 10-class post-net.
class StandardizedDQNQTL(nn.Module):
    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        num_classes: int = 10,
        pre_hidden_dim: int = 128,
        freeze_backbone: bool = True,
        pretrained_backbone: bool = True,
    ):
        super().__init__()

        # Load ImageNet weights unless random backbone initialization is chosen.
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        backbone = resnet18(weights=weights)

        # Remove the original ImageNet classifier while keeping convolutional
        # layers and global pooling, which produce 512 features per image.
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])

        # Freezing the feature extractor reduces optimization cost and preserves
        # the transferable image representation learned from ImageNet.
        if freeze_backbone:
            for p in self.feature_extractor.parameters():
                p.requires_grad = False

        # The pre-net makes circuit width independent of the 512-dimensional
        # ResNet representation by compressing it to exactly n_qubits values.
        self.pre_net = nn.Sequential(
            nn.Linear(512, pre_hidden_dim),
            nn.ReLU(),
            nn.Linear(pre_hidden_dim, n_qubits),
        )

        self.quantum = DQNAngleQuantumLayer(
            n_qubits=n_qubits, n_layers=n_layers
        )

        # The post-net converts quantum measurements into 10 class logits.
        self.post_net = nn.Linear(n_qubits, num_classes)

    # Execute the full classical-quantum-classical forward pipeline.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.feature_extractor(x)
        feats = feats.view(feats.size(0), -1)
        latent = self.pre_net(feats)

        # Match the DQN angle-embedding design by bounding the pre-net outputs
        # and scaling them to a controlled rotation range.
        latent = torch.tanh(latent) * (torch.pi / 2.0)

        # The configured PennyLane simulator runs on CPU in this implementation.
        latent_cpu = latent.to("cpu")
        q_out = self.quantum(latent_cpu)
        q_out = q_out.to(latent.device)
        logits = self.post_net(q_out.float())
        return logits


# =============================================================================
# Parameter accounting and evaluation
# =============================================================================

# Count parameters that receive gradient-based updates.
def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# Count trainable parameters located specifically in the quantum layer.
def count_quantum_parameters(model: StandardizedDQNQTL) -> int:
    return count_trainable_parameters(model.quantum)


# Count the remaining trainable parameters as classical parameters.
def count_classical_trainable_parameters(model: StandardizedDQNQTL) -> int:
    return count_trainable_parameters(model) - count_quantum_parameters(model)


# Evaluate loss and multiclass metrics without constructing gradient graphs.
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

        # Weight batch-average loss by batch size for a sample-level average.
        total_loss += loss.item() * x.size(0)
        y_true.extend(y.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    # Macro averaging gives all 10 clothing classes equal importance.
    out = {
        "loss": float(avg_loss),
        "accuracy": float(accuracy_score(y_true, y_pred) * 100.0),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    try:
        # Macro one-vs-rest AUC summarizes ranking quality across all classes.
        out["auc"] = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        )
    except ValueError:
        # A restricted subset may omit classes and make multiclass AUC invalid.
        out["auc"] = float("nan")

    return out


# =============================================================================
# Training, logging, and checkpointing
# =============================================================================

# Train and evaluate one seeded repetition of the complete experiment.
def train_one_run(cfg: Config, run_idx: int, seed: int, resume: bool = False):
    set_seed(seed)

    # Fall back to CPU when CUDA is requested but unavailable.
    device = torch.device(
        cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )

    train_loader, test_loader = build_dataloaders(cfg, seed)

    model = StandardizedDQNQTL(
        n_qubits=cfg.n_qubits,
        n_layers=cfg.n_layers,
        num_classes=cfg.num_classes,
        pre_hidden_dim=cfg.pre_hidden_dim,
        freeze_backbone=cfg.freeze_backbone,
        pretrained_backbone=cfg.pretrained_backbone,
    ).to(device)

    # Cross-entropy operates directly on the 10 raw class logits.
    criterion = nn.CrossEntropyLoss()

    # Frozen backbone parameters are excluded because requires_grad is False.
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_step, gamma=cfg.lr_gamma
    )

    # Encode the seed and quantum architecture in the run directory name.
    run_dir = Path(cfg.output_dir) / f"run_{run_idx}_seed_{seed}_q{cfg.n_qubits}_d{cfg.n_layers}"
    run_dir.mkdir(parents=True, exist_ok=True)

    ckpt_last_path = run_dir / "last_checkpoint.pt"
    epoch_csv_path = run_dir / "epoch_log.csv"

    start_epoch = 0
    if resume and ckpt_last_path.exists():
        # Restore model weights and the full optimization state so training
        # continues from the next epoch rather than merely reusing weights.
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

        # This resumable checkpoint is written after every completed epoch and
        # contains model, optimizer, scheduler, epoch, and configuration state.
        # Reusing one path retains the newest safe recovery point without
        # accumulating a separate large checkpoint for every epoch.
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

    # Recompute final results from the completed model state.
    train_metrics = evaluate(model, train_loader, criterion, device)
    test_metrics = evaluate(model, test_loader, criterion, device)

    result = {
        "run_idx": run_idx,
        "seed": seed,
        "dataset": "Fashion-MNIST",
        "method": "Standardized Dressed Quantum Network QTL (adapted from dementia paper)",
        "classical_backbone": "ResNet18",
        "transfer_strategy": "frozen_feature_extractor" if cfg.freeze_backbone else "end_to_end",
        "input_encoding": "angle",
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

    # Save readable final metrics independently of the binary model checkpoint.
    with open(run_dir / "final_metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    if cfg.save_checkpoint:
        # model.pt is the final reuse/inference artifact; unlike the resumable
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

# Calculate mean and standard deviation for metrics that can vary across seeds.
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


# Save configuration, per-run results, and the aggregate summary.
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

# Validate the setup, run every repetition, and save aggregate results.
def main():
    cfg = parse_args()

    # The ring-entanglement design is intended for at least two qubits.
    if cfg.n_qubits < 2:
        raise ValueError("Use at least 2 qubits.")

    # Fashion-MNIST contains exactly 10 clothing categories.
    if cfg.num_classes != 10:
        raise ValueError(
            "This adapted benchmark script is intended for 10-class Fashion-MNIST."
        )

    print(json.dumps(asdict(cfg), indent=2))

    per_run = []
    for run_idx in range(cfg.repeats):
        # Incrementing the base seed gives distinct but reproducible repetitions.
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
