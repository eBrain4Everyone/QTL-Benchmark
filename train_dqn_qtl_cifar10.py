#!/usr/bin/env python3
"""
Hybrid Quantum Transfer Learning for CIFAR-10 Classification
=============================================================

This script trains and evaluates a hybrid classical–quantum image classifier
on the 10-class CIFAR-10 dataset.

Architecture:
    CIFAR-10 RGB image
        -> Resize to 224 x 224
        -> ResNet-18 feature extractor
        -> 512-dimensional image representation
        -> Classical compression network
        -> n_qubits bounded angle values
        -> Variational quantum circuit
        -> Pauli-Z expectation values
        -> Classical linear classifier
        -> 10 CIFAR-10 class logits

The ResNet-18 backbone uses ImageNet-pretrained weights and is frozen by
default. The trainable portion therefore consists of the classical feature
compressor, variational quantum circuit, and final classification layer.

The quantum circuit uses:
- RY angle encoding for compressed image features.
- Trainable RX, RY, and RZ rotations on every qubit.
- Ring-connected CNOT gates for entanglement.
- Pauli-Z expectation values as quantum output features.

Outputs:
- epoch_log.csv:
  Per-epoch training and test metrics.

- last_checkpoint.pt:
  Resumable checkpoint written after every epoch.

- final_metrics.json:
  Final metrics and experimental metadata for each run.

- model.pt:
  Final trained model, configuration, and result dictionary.

- per_run_metrics.csv:
  Combined results from all repeated runs.

- summary_metrics.json:
  Mean and standard deviation across repeated runs.

- config.json:
  Complete experiment configuration.

Here, DQN refers to the Dressed Quantum Network architecture adopted from the
original dementia-detection paper. The architecture combines a classical
pre-net, angle encoding, a variational quantum circuit, quantum measurements,
and a classical post-net within a quantum transfer-learning framework.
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
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18


# =============================================================================
# Reproducibility
# =============================================================================

# Seed Python, NumPy, PyTorch, CUDA, and cuDNN so that runs using the same seed
# follow the same initialization, subset selection, and data-shuffling behavior.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Seed all available CUDA devices.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Deterministic cuDNN behavior improves reproducibility. Disabling benchmark
    # mode may slightly reduce speed but avoids algorithm changes between runs.
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# Experiment configuration
# =============================================================================

# Store the dataset, architecture, training, execution, and checkpoint settings
# in a single serializable experiment configuration.
@dataclass
class Config:
    # CIFAR-10 is downloaded or loaded from this directory.
    data_root: str = os.path.join("/scratch", os.environ["USER"], "data")

    # All run-specific and aggregate results are written beneath this directory.
    output_dir: str = os.path.join(
        "/scratch",
        os.environ["USER"],
        "dqn_qtl_cifar10_runs"
    )

    # CIFAR-10 images are resized from 32 x 32 to 224 x 224 for ResNet-18.
    # The dataset contains 10 mutually exclusive object classes.
    image_size: int = 224
    num_classes: int = 10

    # Supervised-training hyperparameters.
    batch_size: int = 32
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4

    # StepLR multiplies the learning rate by lr_gamma every lr_step epochs.
    lr_step: int = 20
    lr_gamma: float = 0.1

    # Hybrid architecture settings:
    # - n_qubits controls the circuit width and compressed feature dimension.
    # - n_layers controls the variational circuit depth.
    # - pre_hidden_dim controls the classical compressor's hidden width.
    n_qubits: int = 4
    n_layers: int = 2
    pre_hidden_dim: int = 128

    # Transfer-learning settings. Freezing the pretrained backbone means only
    # the compressor, quantum circuit, and output layer are optimized.
    backbone_name: str = "resnet18"
    freeze_backbone: bool = True
    pretrained_backbone: bool = True

    # Optional dataset-size limits for debugging or controlled experiments.
    max_train_samples: Optional[int] = None
    max_test_samples: Optional[int] = None

    # Runtime and repeated-experiment settings.
    num_workers: int = 2
    repeats: int = 1
    seed: int = 42
    device: str = "cuda"

    # Checkpoint settings:
    # - save_checkpoint controls creation of the final model.pt artifact.
    # - resume controls loading from last_checkpoint.pt.
    save_checkpoint: bool = True
    resume: bool = False


# Parse command-line arguments and return the resolved experiment configuration.
def parse_args() -> Config:
    p = argparse.ArgumentParser()

    # Dataset and output locations.
    p.add_argument(
        "--data_root",
        type=str,
        default=os.path.join("/scratch", os.environ["USER"], "data")
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(
            "/scratch",
            os.environ["USER"],
            "dqn_qtl_cifar10_runs"
        )
    )

    # Image and class dimensions.
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--num_classes", type=int, default=10)

    # Optimization settings.
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lr_step", type=int, default=20)
    p.add_argument("--lr_gamma", type=float, default=0.1)

    # Hybrid classical–quantum architecture settings.
    p.add_argument("--n_qubits", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--pre_hidden_dim", type=int, default=128)

    # Optional sample restrictions.
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)

    # These flags invert the default transfer-learning behavior:
    # --train_backbone enables end-to-end ResNet-18 training.
    # --no_pretrained_backbone disables ImageNet initialization.
    p.add_argument("--train_backbone", action="store_true")
    p.add_argument("--no_pretrained_backbone", action="store_true")

    # Runtime and reproducibility settings.
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")

    # Checkpoint and resume controls.
    p.add_argument("--no_save_checkpoint", action="store_true")
    p.add_argument("--resume", action="store_true")

    args = p.parse_args()

    # Convert command-line values into the centralized configuration object.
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
# CIFAR-10 dataset preparation
# =============================================================================

# Return the complete dataset or a reproducibly selected random subset.
def maybe_subset(
    dataset,
    max_samples: Optional[int],
    seed: int
):
    # Preserve the complete dataset when no limit is provided or when the
    # requested maximum is not smaller than the dataset.
    if max_samples is None or max_samples >= len(dataset):
        return dataset

    # Sample without replacement so no image appears more than once.
    rng = np.random.default_rng(seed)
    idx = rng.choice(
        len(dataset),
        size=max_samples,
        replace=False
    ).tolist()

    return Subset(dataset, idx)


# Build the CIFAR-10 training and test DataLoaders.
def build_dataloaders(cfg: Config, seed: int):
    # CIFAR-10 images are originally 32 x 32. They are resized to the resolution
    # expected by the pretrained ResNet-18 pipeline.
    tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),

        # ImageNet normalization matches the distribution used to train the
        # pretrained ResNet-18 backbone.
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # Load the official 50,000-image CIFAR-10 training split. download=True
    # downloads it when it is not already available under cfg.data_root.
    train_ds = datasets.CIFAR10(
        root=cfg.data_root,
        train=True,
        download=True,
        transform=tfm
    )

    # Load the official 10,000-image CIFAR-10 test split.
    test_ds = datasets.CIFAR10(
        root=cfg.data_root,
        train=False,
        download=True,
        transform=tfm
    )

    # Apply optional reproducible sample limits for debugging or smaller runs.
    train_ds = maybe_subset(
        train_ds,
        cfg.max_train_samples,
        seed
    )
    test_ds = maybe_subset(
        test_ds,
        cfg.max_test_samples,
        seed
    )

    # Seed the DataLoader generator so training-set shuffling is reproducible.
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,

        # Pinned memory may accelerate CPU-to-GPU transfers during CUDA runs.
        pin_memory=torch.cuda.is_available(),
        generator=g,
    )

    # Test data is not shuffled because evaluation does not update parameters.
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, test_loader


# =============================================================================
# Variational quantum layer
# =============================================================================

# Implement a differentiable quantum circuit using angle encoding, trainable
# rotations, ring entanglement, and Pauli-Z measurements.
class DQNAngleQuantumLayer(nn.Module):

    # Construct the quantum simulator and expose its circuit as a PyTorch layer.
    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2
    ):
        super().__init__()

        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # default.qubit is PennyLane's local state-vector simulator. The circuit
        # is simulated rather than executed on physical quantum hardware.
        self.dev = qml.device(
            "default.qubit",
            wires=n_qubits
        )

        # Every variational layer provides three trainable rotation angles
        # (RX, RY, and RZ) for every qubit.
        weight_shapes = {
            "weights": (n_layers, n_qubits, 3)
        }

        # The Torch interface and backpropagation differentiation method allow
        # classical and quantum parameters to be optimized jointly.
        @qml.qnode(
            self.dev,
            interface="torch",
            diff_method="backprop"
        )
        def circuit(inputs, weights):
            # Encode one compressed classical feature per qubit using an RY
            # rotation.
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)

            # Repeat the variational rotation and entanglement block according
            # to the configured circuit depth.
            for l in range(n_layers):
                # RX-RY-RZ rotations provide general trainable single-qubit
                # transformations.
                for q in range(n_qubits):
                    qml.RX(weights[l, q, 0], wires=q)
                    qml.RY(weights[l, q, 1], wires=q)
                    qml.RZ(weights[l, q, 2], wires=q)

                # Entangle adjacent qubits using nearest-neighbor CNOT gates.
                for q in range(n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])

                # Connect the final qubit back to the first to form a ring
                # entanglement topology.
                if n_qubits > 1:
                    qml.CNOT(wires=[n_qubits - 1, 0])

            # Return one continuous Pauli-Z expectation value in [-1, 1] from
            # every qubit.
            return [
                qml.expval(qml.PauliZ(i))
                for i in range(n_qubits)
            ]

        # TorchLayer registers the quantum weights as PyTorch parameters.
        self.layer = qml.qnn.TorchLayer(
            circuit,
            weight_shapes
        )

    # Run each compressed image representation through the quantum circuit and
    # stack the individual outputs into one batch.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []

        # The QNode is evaluated one sample at a time because the circuit was
        # not explicitly implemented as a batched QNode.
        for i in range(x.size(0)):
            outs.append(self.layer(x[i]))

        return torch.stack(outs, dim=0)


# =============================================================================
# Complete hybrid model
# =============================================================================

# Combine ResNet-18 visual feature extraction, classical compression, a
# variational quantum circuit, and a 10-class output layer.
class StandardizedDQNQTL(nn.Module):

    # Construct all classical and quantum components.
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

        # Load ImageNet-pretrained ResNet-18 weights when requested.
        weights = (
            ResNet18_Weights.IMAGENET1K_V1
            if pretrained_backbone
            else None
        )
        backbone = resnet18(weights=weights)

        # Remove ResNet-18's original 1,000-class ImageNet classifier while
        # retaining its convolutional layers and global average pooling.
        # The resulting feature extractor returns 512 features per image.
        self.feature_extractor = nn.Sequential(
            *list(backbone.children())[:-1]
        )

        # Freezing the backbone preserves pretrained visual features and reduces
        # the number of trainable parameters and overall optimization cost.
        if freeze_backbone:
            for p in self.feature_extractor.parameters():
                p.requires_grad = False

        # Compress the 512 ResNet features into exactly n_qubits values so one
        # classical feature can be angle-encoded on each qubit.
        self.pre_net = nn.Sequential(
            nn.Linear(512, pre_hidden_dim),
            nn.ReLU(),
            nn.Linear(pre_hidden_dim, n_qubits),
        )

        # Process the compressed representation with the variational circuit.
        self.quantum = DQNAngleQuantumLayer(
            n_qubits=n_qubits,
            n_layers=n_layers
        )

        # Map the n_qubits quantum measurements to the 10 CIFAR-10 class logits.
        self.post_net = nn.Linear(
            n_qubits,
            num_classes
        )

    # Run one image batch through the complete hybrid architecture.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract high-level image features using ResNet-18.
        feats = self.feature_extractor(x)

        # Flatten [batch, 512, 1, 1] into [batch, 512].
        feats = feats.view(feats.size(0), -1)

        # Compress the features to match the number of circuit qubits.
        latent = self.pre_net(feats)

        # Bound the encoded values with tanh and scale them to [-pi/2, pi/2].
        # This prevents unbounded rotations and supplies a controlled range for
        # the RY feature-encoding gates.
        latent = torch.tanh(latent) * (torch.pi / 2.0)

        # default.qubit is evaluated on CPU in this implementation.
        latent_cpu = latent.to("cpu")
        q_out = self.quantum(latent_cpu)

        # Return the quantum measurements to the model's main device.
        q_out = q_out.to(latent.device)

        # Generate one raw output score for each CIFAR-10 class.
        logits = self.post_net(q_out.float())
        return logits


# =============================================================================
# Metrics and parameter accounting
# =============================================================================

# Count parameters in a module that receive gradient-based updates.
def count_trainable_parameters(module: nn.Module) -> int:
    return sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad
    )


# Count trainable parameters belonging specifically to the quantum layer.
def count_quantum_parameters(
    model: StandardizedDQNQTL
) -> int:
    return count_trainable_parameters(model.quantum)


# Calculate trainable classical parameters by subtracting quantum parameters
# from the total trainable parameter count.
def count_classical_trainable_parameters(
    model: StandardizedDQNQTL
) -> int:
    return (
        count_trainable_parameters(model)
        - count_quantum_parameters(model)
    )


# Evaluate loss, accuracy, macro precision, macro recall, macro F1, and
# one-vs-rest macro ROC-AUC without tracking gradients.
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
):
    # Evaluation mode disables training-specific updates.
    model.eval()

    total_loss = 0.0
    y_true, y_pred, y_prob = [], [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # Produce the 10 class logits and calculate cross-entropy loss.
        logits = model(x)
        loss = criterion(logits, y)

        # Convert logits to probabilities and select the highest-probability
        # CIFAR-10 class.
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        # Weight the batch loss by batch size so the final loss is a proper
        # sample-level average.
        total_loss += loss.item() * x.size(0)

        # Collect predictions and probabilities for dataset-level metrics.
        y_true.extend(y.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    # Macro averaging gives all 10 classes equal importance.
    out = {
        "loss": float(avg_loss),
        "accuracy": float(
            accuracy_score(y_true, y_pred) * 100.0
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
    }

    try:
        # Compute macro one-vs-rest ROC-AUC across the 10 CIFAR-10 classes.
        out["auc"] = float(
            roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro"
            )
        )
    except ValueError:
        # AUC may be undefined when a restricted subset is missing one or more
        # classes. Store NaN instead of terminating the experiment.
        out["auc"] = float("nan")

    return out


# =============================================================================
# Training and per-run output generation
# =============================================================================

# Train, evaluate, log, and checkpoint one complete experimental repetition.
def train_one_run(
    cfg: Config,
    run_idx: int,
    seed: int,
    resume: bool = False
):
    # Reset all controlled sources of randomness for this repetition.
    set_seed(seed)

    # Use the requested device when available, with a CPU fallback when CUDA was
    # requested but is unavailable.
    device = torch.device(
        cfg.device
        if (cfg.device == "cpu" or torch.cuda.is_available())
        else "cpu"
    )

    train_loader, test_loader = build_dataloaders(cfg, seed)

    # Construct the hybrid model using the selected circuit width and depth.
    model = StandardizedDQNQTL(
        n_qubits=cfg.n_qubits,
        n_layers=cfg.n_layers,
        num_classes=cfg.num_classes,
        pre_hidden_dim=cfg.pre_hidden_dim,
        freeze_backbone=cfg.freeze_backbone,
        pretrained_backbone=cfg.pretrained_backbone,
    ).to(device)

    # Cross-entropy is appropriate for the 10 mutually exclusive classes.
    criterion = nn.CrossEntropyLoss()

    # Only parameters with requires_grad=True are passed to Adam. A frozen
    # ResNet-18 backbone is therefore excluded automatically.
    optimizer = torch.optim.Adam(
        [
            p
            for p in model.parameters()
            if p.requires_grad
        ],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    # Reduce the learning rate after each configured interval.
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg.lr_step,
        gamma=cfg.lr_gamma
    )

    # Keep runs with different seeds and circuit configurations separate.
    run_dir = (
        Path(cfg.output_dir)
        / (
            f"run_{run_idx}_seed_{seed}_"
            f"q{cfg.n_qubits}_d{cfg.n_layers}"
        )
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    # last_checkpoint.pt supports recovery from interrupted HPC jobs.
    # epoch_log.csv preserves the full learning trajectory.
    ckpt_last_path = run_dir / "last_checkpoint.pt"
    epoch_csv_path = run_dir / "epoch_log.csv"

    start_epoch = 0

    # Restore a complete training state when resume is enabled and a checkpoint
    # exists for this run.
    if resume and ckpt_last_path.exists():
        checkpoint = torch.load(
            ckpt_last_path,
            map_location=device
        )

        # Restore both the classical and quantum model parameters.
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        # Restore Adam's moment estimates and other internal state.
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        # Restore the current learning-rate schedule position.
        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        # Continue with the epoch after the last completed epoch.
        start_epoch = checkpoint["epoch"] + 1

        print(f"Resuming from checkpoint: {ckpt_last_path}")
        print(f"Starting from epoch {start_epoch + 1}")

    else:
        # A new experiment creates a fresh epoch-level results file.
        with open(epoch_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "train_loss",
                "train_acc",
                "test_loss",
                "test_acc",
                "precision",
                "recall",
                "f1_score",
                "auc",
                "epoch_time_sec"
            ])

    # Start the high-resolution runtime measurement.
    start = time.perf_counter()

    for epoch in range(start_epoch, cfg.epochs):
        model.train()

        # Standard supervised minibatch optimization.
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # Clear gradients before processing the next batch.
            optimizer.zero_grad(set_to_none=True)

            # Forward pass through ResNet-18, the compressor, the quantum
            # circuit, and the final 10-class classifier.
            logits = model(x)

            # Calculate the supervised classification objective.
            loss = criterion(logits, y)

            # Backpropagate through the classical and quantum components.
            loss.backward()

            # Update all trainable parameters.
            optimizer.step()

        # Advance the learning-rate schedule after the completed epoch.
        scheduler.step()

        # Evaluate both splits after each epoch to record convergence and
        # potential overfitting.
        train_metrics_epoch = evaluate(
            model,
            train_loader,
            criterion,
            device
        )
        test_metrics_epoch = evaluate(
            model,
            test_loader,
            criterion,
            device
        )

        # This is cumulative runtime since this training invocation began.
        elapsed = time.perf_counter() - start

        # Append the epoch results immediately so completed metrics survive an
        # interruption in a later epoch.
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

        # Save a resumable checkpoint after every epoch.
        #
        # The checkpoint contains:
        # - the index of the completed epoch;
        # - all classical and quantum model parameters;
        # - Adam optimizer state;
        # - learning-rate scheduler state;
        # - the complete experiment configuration.
        #
        # The same file is overwritten each epoch, preserving the newest
        # complete state without creating one large checkpoint per epoch.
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

        # Print concise progress information for terminal and Slurm logs.
        print(
            f"Epoch {epoch + 1:03d}/{cfg.epochs} | "
            f"train_acc={train_metrics_epoch['accuracy']:.2f}% | "
            f"test_acc={test_metrics_epoch['accuracy']:.2f}% | "
            f"test_loss={test_metrics_epoch['loss']:.4f}"
        )

    training_time = time.perf_counter() - start

    # Recalculate final metrics using the fully trained model.
    train_metrics = evaluate(
        model,
        train_loader,
        criterion,
        device
    )
    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    # Combine results with architecture, optimization, parameter-count, runtime,
    # and dataset metadata.
    result = {
        "run_idx": run_idx,
        "seed": seed,
        "dataset": "CIFAR-10",
        "method": "Standardized DQN-QTL (adapted from dementia paper)",
        "classical_backbone": "ResNet18",
        "transfer_strategy": (
            "frozen_feature_extractor"
            if cfg.freeze_backbone
            else "end_to_end"
        ),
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
        "num_classical_parameters": (
            count_classical_trainable_parameters(model)
        ),
        "num_quantum_parameters": count_quantum_parameters(model),
        "train_samples": len(train_loader.dataset),
        "test_samples": len(test_loader.dataset),
    }

    # Save final metrics for this individual run in a readable JSON file.
    with open(run_dir / "final_metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    if cfg.save_checkpoint:
        # Save the final trained-model artifact.
        #
        # model.pt contains:
        # - final classical and quantum model parameters;
        # - the configuration required to reconstruct the model;
        # - final metrics and experimental metadata.
        #
        # Unlike last_checkpoint.pt, this artifact omits the optimizer and
        # scheduler because it is intended as the final model rather than a
        # full interruption-recovery state.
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
# Repeated-run result aggregation
# =============================================================================

# Calculate means and standard deviations across repeated training runs while
# retaining the configuration shared by all repetitions.
def summarize_results(
    results: List[Dict[str, float]]
) -> Dict[str, float]:
    if not results:
        return {}

    # These values may vary across seeds and are statistically summarized.
    numeric_keys = [
        "train_loss",
        "train_acc",
        "test_loss",
        "test_acc",
        "precision",
        "recall",
        "f1_score",
        "auc",
        "training_time_sec",
        "num_classical_parameters",
        "num_quantum_parameters",
    ]

    summary = {}

    for key in numeric_keys:
        vals = np.array(
            [r[key] for r in results],
            dtype=float
        )

        # NaN-aware aggregation prevents one undefined AUC from invalidating
        # the complete repeated-run summary.
        summary[f"{key}_mean"] = float(np.nanmean(vals))
        summary[f"{key}_std"] = float(np.nanstd(vals))

    # Architecture and training settings should be identical across repeated
    # runs, so they are copied from the first result.
    first = results[0]

    for key in [
        "dataset",
        "method",
        "classical_backbone",
        "transfer_strategy",
        "input_encoding",
        "qubits",
        "circuit_depth",
        "classes",
        "epochs",
        "batch_size",
        "optimizer",
        "learning_rate",
        "lr_step",
        "lr_gamma",
        "weight_decay",
        "train_samples",
        "test_samples",
    ]:
        summary[key] = first[key]

    return summary


# Save the complete configuration, per-run results, and aggregate summary.
def save_results(
    cfg: Config,
    per_run: List[Dict[str, float]],
    summary: Dict[str, float]
):
    outdir = Path(cfg.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Record the exact configuration used by the experiment.
    with open(outdir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    # Save each repetition as one CSV row for comparison and plotting.
    if per_run:
        with open(
            outdir / "per_run_metrics.csv",
            "w",
            newline=""
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(per_run[0].keys())
            )
            writer.writeheader()
            writer.writerows(per_run)

    # Store mean, standard deviation, and shared metadata across repetitions.
    with open(outdir / "summary_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved outputs to: {outdir}")


# =============================================================================
# Main experiment entry point
# =============================================================================

# Validate the configuration, run all repetitions, aggregate their results, and
# save the complete CIFAR-10 experiment outputs.
def main():
    cfg = parse_args()

    # The ring-entanglement circuit is intended for at least two qubits.
    if cfg.n_qubits < 2:
        raise ValueError("Use at least 2 qubits.")

    # This benchmark is specifically configured for the 10 CIFAR-10 classes.
    if cfg.num_classes != 10:
        raise ValueError(
            "This adapted benchmark script is intended for "
            "10-class CIFAR-10."
        )

    # Print the resolved configuration for terminal or Slurm logs.
    print(json.dumps(asdict(cfg), indent=2))

    per_run = []

    # Run the requested number of repetitions. Incrementing the base seed gives
    # each run a different but reproducible initialization and data order.
    for run_idx in range(cfg.repeats):
        seed = cfg.seed + run_idx

        print(
            f"\n=== Run {run_idx + 1}/{cfg.repeats} | "
            f"seed={seed} ==="
        )

        result = train_one_run(
            cfg,
            run_idx,
            seed,
            resume=cfg.resume
        )

        per_run.append(result)

        # Print the completed run's full metric record.
        print(json.dumps(result, indent=2))

    # Aggregate repeated-run metrics and save every experiment-level output.
    summary = summarize_results(per_run)
    save_results(cfg, per_run, summary)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


# Run training only when this file is executed directly. Importing it elsewhere
# exposes its classes and functions without automatically starting an experiment.
if __name__ == "__main__":
    main()
