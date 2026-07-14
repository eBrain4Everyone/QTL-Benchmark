#!/usr/bin/env python3
"""
train_dqn_qtl_ants_bees.py
================================================================

This script trains and evaluates a hybrid classical–quantum image classifier
on the Hymenoptera Ants vs Bees dataset.

Model architecture:
    RGB image
        -> ResNet-18 feature extractor
        -> 512-dimensional feature vector
        -> Classical compression network
        -> n_qubits bounded angle values
        -> Variational quantum circuit
        -> Pauli-Z expectation values
        -> Classical linear classifier
        -> Two output logits: Ant and Bee

The ResNet-18 feature extractor uses ImageNet-pretrained weights and is frozen
by default. This transfer-learning design allows the model to reuse general
visual features while training only the classical compression network, quantum
circuit, and final classification layer.

The quantum circuit uses:
- RY angle encoding for the compressed image features.
- Trainable RX, RY, and RZ rotations on every qubit.
- Ring-connected CNOT gates for entanglement.
- Pauli-Z expectation values as quantum output features.

The script produces:
- epoch_log.csv:
  Per-epoch training and validation metrics.

- last_checkpoint.pt:
  A resumable checkpoint saved after every epoch. It contains the model,
  optimizer, scheduler, configuration, and last completed epoch.

- final_metrics.json:
  Final metrics and experiment metadata for each run.

- model.pt:
  The final trained model, configuration, and result dictionary when final
  checkpoint saving is enabled.

- per_run_metrics.csv:
  A combined table containing results from all repeated runs.

- summary_metrics.json:
  Mean and standard deviation of the main metrics across repeated runs.

- config.json:
  The complete experiment configuration.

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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.datasets import ImageFolder


# =============================================================================
# Reproducibility
# =============================================================================

# Configure Python, NumPy, PyTorch, CUDA, and cuDNN random behavior so that an
# experiment can be reproduced using the same seed.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Seed every available CUDA device when GPU support is available.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Deterministic cuDNN behavior improves repeatability. Disabling benchmark
    # mode may reduce speed slightly but prevents cuDNN from selecting different
    # algorithms based on runtime measurements.
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
# Experiment configuration
# =============================================================================

# Store all dataset, architecture, optimization, execution, and checkpoint
# settings in one serializable configuration object.
@dataclass
@dataclass
class Config:
    # Default data and output locations on the HPC scratch filesystem.
    data_root: str = os.path.join("/scratch", os.environ["USER"], "data")
    output_dir: str = os.path.join("/scratch", os.environ["USER"], "dqn_qtl_antsbees_runs")

    # Images are resized to the standard resolution commonly used by ResNet-18.
    # The two output classes correspond to Ants and Bees.
    image_size: int = 224
    num_classes: int = 2

    # Standard supervised-training hyperparameters.
    batch_size: int = 32
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4

    # StepLR reduces the learning rate by lr_gamma every lr_step epochs.
    lr_step: int = 20
    lr_gamma: float = 0.1

    # Quantum and hybrid architecture settings:
    # - n_qubits controls the quantum-circuit width.
    # - n_layers controls the number of variational circuit blocks.
    # - pre_hidden_dim controls the hidden width of the classical compressor.
    n_qubits: int = 4
    n_layers: int = 2
    pre_hidden_dim: int = 128

    # Transfer-learning settings. Freezing the pretrained backbone reduces
    # training cost and helps limit overfitting on the relatively small dataset.
    backbone_name: str = "resnet18"
    freeze_backbone: bool = True
    pretrained_backbone: bool = True

    # Optional sample limits allow smaller debugging or controlled experiments.
    max_train_samples: Optional[int] = None
    max_test_samples: Optional[int] = None

    # Runtime, repetition, seed, and device settings.
    num_workers: int = 2
    repeats: int = 1
    seed: int = 42
    device: str = "cuda"

    # Checkpoint controls:
    # - save_checkpoint controls whether the final model.pt file is created.
    # - resume controls whether training resumes from last_checkpoint.pt.
    save_checkpoint: bool = True
    resume: bool = False


# Parse command-line arguments and return a complete Config object.
def parse_args() -> Config:
    p = argparse.ArgumentParser()

    # Dataset and result-output arguments.
    p.add_argument("--data_root", type=str, default=os.path.join("/scratch", os.environ["USER"], "data"))
    p.add_argument("--output_dir", type=str, default=os.path.join("/scratch", os.environ["USER"], "dqn_qtl_antsbees_runs"))
    p.add_argument("--num_classes", type=int, default=2)

    # Image preprocessing resolution.
    p.add_argument("--image_size", type=int, default=224)

    # Optimization and training-duration arguments.
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lr_step", type=int, default=20)
    p.add_argument("--lr_gamma", type=float, default=0.1)

    # Hybrid classical–quantum architecture arguments.
    p.add_argument("--n_qubits", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--pre_hidden_dim", type=int, default=128)

    # Optional limits on the number of training and validation examples.
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)

    # These flags invert the default transfer-learning behavior:
    # --train_backbone enables end-to-end ResNet-18 training.
    # --no_pretrained_backbone disables ImageNet initialization.
    p.add_argument("--train_backbone", action="store_true")
    p.add_argument("--no_pretrained_backbone", action="store_true")

    # Runtime and reproducibility arguments.
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")

    # Checkpoint and interruption-recovery arguments.
    p.add_argument("--no_save_checkpoint", action="store_true")
    p.add_argument("--resume", action="store_true")

    args = p.parse_args()

    # Convert parsed arguments into the centralized experiment configuration.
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
# Dataset preparation
# =============================================================================

# Return the complete dataset or a reproducibly selected random subset when a
# maximum sample count has been specified.
def maybe_subset(dataset, max_samples: Optional[int], seed: int):
    # Keep the complete dataset when no limit is supplied or the requested limit
    # is greater than the available number of samples.
    if max_samples is None or max_samples >= len(dataset):
        return dataset

    # Sampling without replacement ensures that no example appears more than
    # once in the reduced dataset.
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=max_samples, replace=False).tolist()
    return Subset(dataset, idx)


# Construct the training and validation datasets and their PyTorch DataLoaders.
def build_dataloaders(cfg: Config, seed: int):
    # Training augmentation adds moderate variation through horizontal flipping
    # and small rotations. These transformations help reduce overfitting without
    # substantially changing the semantic identity of an ant or bee.
    train_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),

        # ImageNet normalization is used because the default backbone is a
        # ResNet-18 pretrained on ImageNet.
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Validation images are resized and normalized but not randomly augmented.
    # This produces a stable evaluation set across epochs.
    test_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # The expected ImageFolder directory structure is:
    #
    # hymenoptera_data/
    # ├── train/
    # │   ├── ants/
    # │   └── bees/
    # └── val/
    #     ├── ants/
    #     └── bees/
    #
    # This path is hardcoded in the supplied implementation. Consequently,
    # cfg.data_root does not currently determine the loaded dataset location.
    data_dir = "/scratch/sr7849/data/hymenoptera_data"

    # ImageFolder automatically derives the class indices from the ants and bees
    # subdirectory names.
    train_ds = ImageFolder(
        os.path.join(data_dir, "train"),
        transform=train_tfm,
    )

    test_ds = ImageFolder(
        os.path.join(data_dir, "val"),
        transform=test_tfm,
    )

    # Apply optional sample limits for debugging or sample-controlled studies.
    train_ds = maybe_subset(train_ds, cfg.max_train_samples, seed)
    test_ds = maybe_subset(test_ds, cfg.max_test_samples, seed)

    # A separately seeded generator makes training-set shuffling reproducible.
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,

        # Pinned memory may accelerate host-to-GPU transfers during CUDA runs.
        pin_memory=torch.cuda.is_available(),
        generator=g,
    )

    # Validation examples do not need to be shuffled because model parameters
    # are not updated during evaluation.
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

# Implement the differentiable quantum component using RY angle encoding,
# trainable single-qubit rotations, ring entanglement, and Pauli-Z measurement.
class DQNAngleQuantumLayer(nn.Module):

    # Create the quantum simulator and expose the circuit as a PyTorch layer.
    def __init__(self, n_qubits: int = 4, n_layers: int = 2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # default.qubit is PennyLane's local state-vector simulator. Therefore,
        # this implementation simulates the quantum circuit rather than sending
        # it to physical quantum hardware.
        self.dev = qml.device("default.qubit", wires=n_qubits)

        # Every variational layer assigns three trainable angles—one each for
        # RX, RY, and RZ—to every qubit.
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        # The Torch interface allows PyTorch autograd to optimize the quantum
        # parameters together with the trainable classical parameters.
        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            # Angle encoding maps one compressed classical feature onto each
            # qubit through an RY rotation.
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)

            # Repeat the trainable rotation and entanglement block according to
            # the selected circuit depth.
            for l in range(n_layers):
                # RX-RY-RZ rotations provide three trainable rotational degrees
                # of freedom for each qubit in each circuit layer.
                for q in range(n_qubits):
                    qml.RX(weights[l, q, 0], wires=q)
                    qml.RY(weights[l, q, 1], wires=q)
                    qml.RZ(weights[l, q, 2], wires=q)

                # Nearest-neighbor CNOT gates create correlations between
                # adjacent qubits.
                for q in range(n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])

                # Connecting the final qubit back to the first forms a ring
                # topology so that every qubit participates in two neighboring
                # entangling relationships when more than one qubit is used.
                if n_qubits > 1:
                    qml.CNOT(wires=[n_qubits - 1, 0])

            # Measure one Pauli-Z expectation value per qubit. These continuous
            # outputs fall in [-1, 1] and become features for the final
            # classical classification layer.
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        # TorchLayer registers the variational circuit weights as trainable
        # PyTorch parameters.
        self.layer = qml.qnn.TorchLayer(circuit, weight_shapes)

    # Evaluate the quantum circuit for each example and combine the individual
    # quantum outputs into a batch tensor.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []

        # The QNode is evaluated one example at a time because this circuit has
        # not been explicitly constructed as a batched quantum circuit.
        for i in range(x.size(0)):
            outs.append(self.layer(x[i]))

        return torch.stack(outs, dim=0)


# =============================================================================
# Complete hybrid model
# =============================================================================

# Combine ResNet-18 transfer learning, classical feature compression, a
# variational quantum circuit, and a final binary classification layer.
class StandardizedDQNQTL(nn.Module):

    # Construct all classical and quantum components of the hybrid architecture.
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

        # Use ImageNet-pretrained parameters when requested. Otherwise, create
        # the same ResNet-18 architecture with randomly initialized weights.
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        backbone = resnet18(weights=weights)

        # Remove ResNet-18's original 1,000-class ImageNet classifier while
        # retaining the convolutional feature extractor and global pooling.
        # The resulting backbone produces 512 features for each image.
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])

        # Freezing the backbone is the default transfer-learning strategy. It
        # retains learned ImageNet representations, reduces the number of
        # optimized parameters, and helps limit overfitting on Ants vs Bees.
        if freeze_backbone:
            for p in self.feature_extractor.parameters():
                p.requires_grad = False

        # Compress the 512 ResNet features into exactly n_qubits values. This is
        # necessary because the circuit angle-encodes one feature per qubit.
        self.pre_net = nn.Sequential(
            nn.Linear(512, pre_hidden_dim),
            nn.ReLU(),
            nn.Linear(pre_hidden_dim, n_qubits),
        )

        # Process the compressed visual representation using the trainable
        # variational quantum circuit.
        self.quantum = DQNAngleQuantumLayer(
            n_qubits=n_qubits,
            n_layers=n_layers
        )

        # Convert the n_qubits quantum expectation values into class logits.
        # For this experiment, num_classes is validated as two.
        self.post_net = nn.Linear(n_qubits, num_classes)

    # Run one image batch through the complete hybrid network.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract high-level visual features with ResNet-18.
        feats = self.feature_extractor(x)

        # Flatten the pooled ResNet output from [batch, 512, 1, 1] to
        # [batch, 512].
        feats = feats.view(feats.size(0), -1)

        # Reduce the 512 classical features to one value per qubit.
        latent = self.pre_net(feats)

        # Bound the compressed features using tanh and scale them to
        # [-pi/2, pi/2]. This supplies a controlled range of rotation angles
        # for the circuit's RY feature-encoding gates.
        latent = torch.tanh(latent) * (torch.pi / 2.0)

        # PennyLane's default.qubit device operates here on the CPU, so the
        # encoded feature vectors are moved to CPU before circuit evaluation.
        latent_cpu = latent.to("cpu")
        q_out = self.quantum(latent_cpu)

        # Move the measured quantum features back to the model's main device so
        # that the final classifier and loss calculation remain compatible.
        q_out = q_out.to(latent.device)

        # Generate two raw class scores. CrossEntropyLoss later converts these
        # logits internally when calculating the classification objective.
        logits = self.post_net(q_out.float())
        return logits


# =============================================================================
# Parameter counting and evaluation metrics
# =============================================================================

# Count all parameters in a module that receive gradient-based updates.
def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# Count the trainable parameters specifically belonging to the quantum layer.
def count_quantum_parameters(model: StandardizedDQNQTL) -> int:
    return count_trainable_parameters(model.quantum)


# Count trainable classical parameters by subtracting the trainable quantum
# parameter count from the complete trainable parameter count.
def count_classical_trainable_parameters(model: StandardizedDQNQTL) -> int:
    return count_trainable_parameters(model) - count_quantum_parameters(model)


# Evaluate a model without computing gradients and return loss, accuracy,
# macro-averaged precision/recall/F1, and ROC-AUC.
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
):
    # Evaluation mode prevents training-specific updates or behavior.
    model.eval()

    total_loss = 0.0
    y_true, y_pred, y_prob = [], [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # Obtain the Ant/Bee logits and calculate classification loss.
        logits = model(x)
        loss = criterion(logits, y)

        # Convert logits to probabilities and select the most probable class.
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        # Weight each batch loss by its number of examples so that the final
        # loss is a true average over the complete dataset.
        total_loss += loss.item() * x.size(0)

        # Collect labels, predictions, and probabilities for dataset-level
        # metric calculation.
        y_true.extend(y.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    # Macro averaging gives Ants and Bees equal importance, regardless of small
    # differences in class frequency.
    out = {
        "loss": float(avg_loss),
        "accuracy": float(accuracy_score(y_true, y_pred) * 100.0),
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
        # For the Ants vs Bees binary task, calculate AUC from the probability
        # assigned to class index 1.
        if len(np.unique(y_true)) == 2:
            out["auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            # This alternative supports multiclass evaluation if the function
            # is reused elsewhere, although main() enforces two classes here.
            out["auc"] = float(
                roc_auc_score(
                    y_true,
                    y_prob,
                    multi_class="ovr",
                    average="macro"
                )
            )
    except ValueError:
        # AUC is undefined if an evaluation subset contains only one class.
        # Store NaN instead of stopping the complete experiment.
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
    # Reset all random behavior at the beginning of the run.
    set_seed(seed)

    # Use the requested device when possible. If CUDA is requested but is not
    # available, automatically fall back to CPU execution.
    device = torch.device(
        cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )

    train_loader, test_loader = build_dataloaders(cfg, seed)

    # Construct the hybrid architecture using this experiment's quantum width,
    # circuit depth, compressor size, and transfer-learning strategy.
    model = StandardizedDQNQTL(
        n_qubits=cfg.n_qubits,
        n_layers=cfg.n_layers,
        num_classes=cfg.num_classes,
        pre_hidden_dim=cfg.pre_hidden_dim,
        freeze_backbone=cfg.freeze_backbone,
        pretrained_backbone=cfg.pretrained_backbone,
    ).to(device)

    # Cross-entropy is appropriate for the mutually exclusive Ant/Bee classes
    # and accepts the model's raw output logits directly.
    criterion = nn.CrossEntropyLoss()

    # Optimize only parameters with requires_grad=True. When the backbone is
    # frozen, its parameters are therefore excluded automatically.
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    # Reduce the learning rate by lr_gamma after every lr_step epochs. This
    # supports larger early updates followed by smaller refinement updates.
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg.lr_step,
        gamma=cfg.lr_gamma
    )

    # Include the run index, seed, qubit count, and circuit depth in the
    # directory name so different experimental configurations remain separate.
    run_dir = (
        Path(cfg.output_dir)
        / f"run_{run_idx}_seed_{seed}_q{cfg.n_qubits}_d{cfg.n_layers}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    # last_checkpoint.pt supports interruption recovery.
    # epoch_log.csv records the complete training trajectory.
    ckpt_last_path = run_dir / "last_checkpoint.pt"
    epoch_csv_path = run_dir / "epoch_log.csv"

    start_epoch = 0

    # Resume training only when requested and a last checkpoint exists.
    if resume and ckpt_last_path.exists():
        checkpoint = torch.load(ckpt_last_path, map_location=device)

        # Restore model parameters, including the classical and quantum layers.
        model.load_state_dict(checkpoint["model_state_dict"])

        # Restore Adam's internal moment estimates so optimization continues
        # from the same state rather than restarting with only saved weights.
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Restore the learning-rate schedule to its correct epoch position.
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # Begin with the epoch following the last fully completed epoch.
        start_epoch = checkpoint["epoch"] + 1

        print(f"Resuming from checkpoint: {ckpt_last_path}")
        print(f"Starting from epoch {start_epoch + 1}")

    else:
        # A new run creates a fresh CSV file with explicit result columns.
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

    # Record training runtime using a high-resolution performance timer.
    start = time.perf_counter()

    for epoch in range(start_epoch, cfg.epochs):
        # Enable training behavior for all model components.
        model.train()

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # Clearing gradients with set_to_none=True can reduce unnecessary
            # memory operations compared with explicitly filling them with zero.
            optimizer.zero_grad(set_to_none=True)

            # Forward pass through ResNet, compressor, quantum circuit, and
            # final Ant/Bee classifier.
            logits = model(x)

            # Calculate supervised classification loss.
            loss = criterion(logits, y)

            # Backpropagate through both the classical and differentiable
            # quantum components.
            loss.backward()

            # Update every trainable model parameter.
            optimizer.step()

        # Advance the learning-rate schedule after the completed epoch.
        scheduler.step()

        # Evaluate both training and validation data after each epoch. Recording
        # both helps identify convergence and possible overfitting.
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

        # This value represents cumulative elapsed time since this invocation of
        # the training loop began.
        elapsed = time.perf_counter() - start

        # Append the epoch results immediately so completed progress remains
        # available if a later epoch or cluster job is interrupted.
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
        # It contains:
        # - epoch: the zero-based index of the completed epoch;
        # - model_state_dict: all classical and quantum parameters;
        # - optimizer_state_dict: Adam parameters and internal moment estimates;
        # - scheduler_state_dict: the current learning-rate schedule position;
        # - config: the complete experiment configuration.
        #
        # The same last_checkpoint.pt file is overwritten after each epoch,
        # limiting storage use while always retaining the newest complete state.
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

        # Print concise progress information for terminal or Slurm output logs.
        print(
            f"Epoch {epoch + 1:03d}/{cfg.epochs} | "
            f"train_acc={train_metrics_epoch['accuracy']:.2f}% | "
            f"test_acc={test_metrics_epoch['accuracy']:.2f}% | "
            f"test_loss={test_metrics_epoch['loss']:.4f}"
        )

    training_time = time.perf_counter() - start

    # Recalculate the final metrics using the completed model state.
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

    # Combine final performance, architecture details, optimization settings,
    # runtime, parameter counts, and dataset sizes into one result record.
    result = {
        "run_idx": run_idx,
        "seed": seed,
        "dataset": "Hymenoptera (Ants vs Bees)",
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
        "num_classical_parameters": count_classical_trainable_parameters(model),
        "num_quantum_parameters": count_quantum_parameters(model),
        "train_samples": len(train_loader.dataset),
        "test_samples": len(test_loader.dataset),
    }

    # Save a readable JSON record containing the final results for this run.
    with open(run_dir / "final_metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    if cfg.save_checkpoint:
        # model.pt is the final model artifact. It stores:
        # - the final trained classical and quantum parameters;
        # - the complete configuration required to reconstruct the model;
        # - the final metrics and experimental metadata.
        #
        # Unlike last_checkpoint.pt, it does not contain optimizer or scheduler
        # states because it is intended as the final trained-model artifact
        # rather than an interruption-recovery checkpoint.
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

# Calculate means and standard deviations across repeated experiments while
# retaining the architecture and configuration shared by those runs.
def summarize_results(
    results: List[Dict[str, float]]
) -> Dict[str, float]:
    # Return an empty summary if no experiments were completed.
    if not results:
        return {}

    # These quantities may vary with initialization and training-data order, so
    # they are summarized statistically across repeated runs.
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
        vals = np.array([r[key] for r in results], dtype=float)

        # NaN-aware calculations allow valid runs to remain usable if AUC was
        # undefined for one unusually restricted evaluation subset.
        summary[f"{key}_mean"] = float(np.nanmean(vals))
        summary[f"{key}_std"] = float(np.nanstd(vals))

    # These settings should remain identical across repeated runs, so they are
    # copied from the first run instead of being averaged.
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


# Save the complete configuration, individual-run metrics, and aggregate metrics
# in the top-level experiment output directory.
def save_results(
    cfg: Config,
    per_run: List[Dict[str, float]],
    summary: Dict[str, float]
):
    outdir = Path(cfg.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Record the complete experiment configuration for reproducibility.
    with open(outdir / "config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    # Store each repetition as one CSV row for comparison, plotting, or later
    # statistical analysis.
    if per_run:
        with open(outdir / "per_run_metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(per_run[0].keys())
            )
            writer.writeheader()
            writer.writerows(per_run)

    # Save means, standard deviations, and shared experiment metadata.
    with open(outdir / "summary_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved outputs to: {outdir}")


# =============================================================================
# Main experiment entry point
# =============================================================================

# Validate the experiment, execute all repeated training runs, aggregate their
# results, and save the complete set of outputs.
def main():
    cfg = parse_args()

    # The selected ring-entanglement design is intended for at least two qubits.
    if cfg.n_qubits < 2:
        raise ValueError("Use at least 2 qubits.")

    # This adapted benchmark is specifically configured for binary Ants vs Bees
    # classification and should therefore have exactly two output classes.
    if cfg.num_classes != 2:
        raise ValueError(
            "This adapted benchmark script is intended for "
            "2-class Ants vs Bees."
        )

    # Print the resolved configuration at startup so it appears in local or
    # Slurm execution logs.
    print(json.dumps(asdict(cfg), indent=2))

    per_run = []

    # Execute the requested number of repetitions. Each repetition uses a
    # different but deterministic seed to measure variability caused by model
    # initialization and training-data order.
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

        # Print the complete result for the finished repetition.
        print(json.dumps(result, indent=2))

    # Calculate statistics across repetitions and save all experiment outputs.
    summary = summarize_results(per_run)
    save_results(cfg, per_run, summary)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


# Run the experiment only when this file is executed directly. Importing the
# file elsewhere makes its classes and functions available without automatically
# starting model training.
if __name__ == "__main__":
    main()
