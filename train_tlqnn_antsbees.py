#!/usr/bin/env python3
"""
train_tlqnn_antsbees.py

AE-CQTL / TLQNN-style adaptation for Ants vs Bees with:
- Pretrained ResNet-18 backbone
- Frozen feature extractor
- 9-qubit amplitude encoding (512-dim ResNet feature -> 2^9 amplitudes)
- PQC with repeated ansatz blocks

Requested setup:
- Dataset: Hymenoptera (Ants vs Bees)
- Classes: 2
- Epochs: 80
- Batch size: 32
- Optimizer: Adam
- LR: 1e-3
- Loss: CrossEntropy
"""

import os
data_root = os.path.join("/scratch", os.environ["USER"], "data")
os.makedirs(data_root, exist_ok=True)

import csv
import json
import time
import random
import argparse
from dataclasses import dataclass, asdict

import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.datasets import ImageFolder
import pennylane as qml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@dataclass
class Config:
    seed: int
    depth: int
    qubits: int = 9
    num_classes: int = 2
    epochs: int = 80
    batch_size: int = 32
    lr: float = 1e-3
    num_workers: int = 4
    root_dir: str = os.path.join("/scratch", os.environ["USER"], "runs_tlqnn_antsbees")
    device: str = "cuda"
    @property
    def run_dir(self) -> str:
        return os.path.join(self.root_dir, f"seed_{self.seed}_depth_{self.depth}")

def build_dataloaders(cfg: Config):
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    data_dir = "/scratch/sr7849/data/hymenoptera_data"
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    train_ds = ImageFolder(train_dir, transform=train_transform)
    test_ds = ImageFolder(val_dir, transform=test_transform)

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        generator=g,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader

class FrozenResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1
        base = resnet18(weights=weights)
        self.features = nn.Sequential(*list(base.children())[:-1])

        for p in self.features.parameters():
            p.requires_grad = False
        self.features.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z = self.features(x)
            z = z.flatten(1)
        return z


class TLQNNQuantumLayer(nn.Module):
    """
    9-qubit TLQNN-style PQC:
    - amplitude embedding of 512 features
    - repeated 'depth' ansatz blocks
    - each block:
        H on each qubit
        trainable Rot on each qubit
        cyclic CNOT ring
    - extra final Rot layer
    - measure Z expectation on all qubits
    """
    def __init__(self, n_qubits: int, depth: int, q_device):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.dev = q_device

        weight_shapes = {
            "layer_weights": (depth, n_qubits, 3),
            "final_weights": (n_qubits, 3),
        }

        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def circuit(inputs, layer_weights, final_weights):
            qml.AmplitudeEmbedding(
                features=inputs,
                wires=range(n_qubits),
                normalize=True,
                pad_with=0.0,
            )

            for d in range(depth):
                for q in range(n_qubits):
                    qml.Hadamard(wires=q)
                    qml.Rot(
                        layer_weights[d, q, 0],
                        layer_weights[d, q, 1],
                        layer_weights[d, q, 2],
                        wires=q,
                    )

                for q in range(n_qubits):
                    qml.CNOT(wires=[q, (q + 1) % n_qubits])

            for q in range(n_qubits):
                qml.Rot(
                    final_weights[q, 0],
                    final_weights[q, 1],
                    final_weights[q, 2],
                    wires=q,
                )

            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.qlayer(x)


class TLQNNAntsBees(nn.Module):
    def __init__(self, n_qubits, depth, num_classes, q_device):
        super().__init__()
        self.backbone = FrozenResNet18()
        self.quantum = TLQNNQuantumLayer(n_qubits, depth, q_device)
        self.classifier = nn.Linear(n_qubits, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        q_out = self.quantum(feats)
        logits = self.classifier(q_out)
        return logits


def multiclass_auc(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> float:
    y_onehot = np.eye(num_classes)[y_true]
    try:
        return roc_auc_score(
            y_onehot,
            y_prob,
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        return float("nan")


def evaluate(model, loader, criterion, device, num_classes):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_targets = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for x, y in tqdm(loader, desc="Eval", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = criterion(logits, y)

            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            bs = y.size(0)
            total_loss += loss.item() * bs
            total_correct += (preds == y).sum().item()
            total_samples += bs

            all_targets.append(y.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    avg_loss = total_loss / total_samples
    acc = 100.0 * total_correct / total_samples
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    auc = multiclass_auc(y_true, y_prob, num_classes)

    return {
        "loss": avg_loss,
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
    }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_classifier_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.classifier.parameters() if p.requires_grad)


def expected_quantum_parameters(depth: int, n_qubits: int = 9) -> int:
    return 3 * n_qubits * (depth + 1)


def save_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def train_one_run(cfg: Config, resume: bool = False):
    os.makedirs(cfg.run_dir, exist_ok=True)
    save_json(os.path.join(cfg.run_dir, "config.json"), asdict(cfg))

    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.cuda.is_available() =", torch.cuda.is_available())
    print("Using device =", device)

    train_loader, test_loader = build_dataloaders(cfg)

    model = TLQNNAntsBees(
        n_qubits=cfg.qubits,
        depth=cfg.depth,
        num_classes=cfg.num_classes,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr,
    )

    trainable_total = count_trainable_parameters(model)
    trainable_classical = count_classifier_parameters(model)
    trainable_quantum_expected = expected_quantum_parameters(cfg.depth, cfg.qubits)

    print(f"\nRun directory: {cfg.run_dir}")
    print(f"Trainable total params: {trainable_total}")
    print(f"Trainable classical head params: {trainable_classical}")
    print(f"Expected quantum params: {trainable_quantum_expected}\n")

    epoch_csv = os.path.join(cfg.run_dir, "epoch_log.csv")
    ckpt_last_path = os.path.join(cfg.run_dir, "last_checkpoint.pt")

    start_epoch = 1
    if resume and os.path.exists(ckpt_last_path):
        checkpoint = torch.load(ckpt_last_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming from checkpoint: {ckpt_last_path}")
        print(f"Starting from epoch {start_epoch}")
    else:
        with open(epoch_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "train_loss",
                "train_acc",
                "test_loss",
                "test_acc",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "auc_ovr_macro",
                "epoch_time_sec",
            ])

    start_time = time.time()

    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()

        epoch_start = time.time()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            bs = y.size(0)

            running_loss += loss.item() * bs
            running_correct += (preds == y).sum().item()
            running_samples += bs

            pbar.set_postfix({
                "loss": f"{running_loss / running_samples:.4f}",
                "acc": f"{100.0 * running_correct / running_samples:.2f}",
            })

        train_loss = running_loss / running_samples
        train_acc = 100.0 * running_correct / running_samples

        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            num_classes=cfg.num_classes,
        )

        epoch_time = time.time() - epoch_start

        with open(epoch_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                train_loss,
                train_acc,
                test_metrics["loss"],
                test_metrics["acc"],
                test_metrics["precision"],
                test_metrics["recall"],
                test_metrics["f1"],
                test_metrics["auc"],
                epoch_time,
            ])

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
            f"test_loss={test_metrics['loss']:.4f} test_acc={test_metrics['acc']:.2f}% | "
            f"prec={test_metrics['precision']:.4f} rec={test_metrics['recall']:.4f} "
            f"f1={test_metrics['f1']:.4f} auc={test_metrics['auc']:.4f} | "
            f"time={epoch_time:.2f}s"
        )

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(cfg),
        }, ckpt_last_path)

    total_time = time.time() - start_time

    final_metrics = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        num_classes=cfg.num_classes,
    )

    with open(epoch_csv, "r") as f:
        rows = list(csv.DictReader(f))
        last = rows[-1]

    result = {
        "paper": "Amplitude-Encoding-Based CQTL framework / TLQNN-style adaptation",
        "dataset": "Hymenoptera (Ants vs Bees)",
        "method": "AE-CQTL TLQNN-style hybrid",
        "classical_backbone": "ResNet-18 (pretrained, frozen)",
        "transfer_strategy": "Classical-to-Quantum Transfer Learning (CQTL)",
        "qubits": cfg.qubits,
        "circuit_depth": cfg.depth,
        "classes": cfg.num_classes,
        "epochs": cfg.epochs,
        "training_mode": "Frozen feature extractor; train PQC + final FC head only",
        "optimizer": "Adam",
        "learning_rate": cfg.lr,
        "batch_size": cfg.batch_size,
        "input_encoding_mechanism": "Amplitude encoding of 512-d ResNet feature into 9 qubits",
        "train_acc_percent": float(last["train_acc"]),
        "train_loss": float(last["train_loss"]),
        "test_acc_percent": final_metrics["acc"],
        "test_loss": final_metrics["loss"],
        "precision_macro": final_metrics["precision"],
        "f1_macro": final_metrics["f1"],
        "recall_macro": final_metrics["recall"],
        "auc_macro_ovr": final_metrics["auc"],
        "training_time_sec": total_time,
        "num_classical_parameters": trainable_classical,
        "num_quantum_parameters": trainable_quantum_expected,
        "num_total_trainable_parameters": trainable_total,
        "seed": cfg.seed,
    }

    save_json(os.path.join(cfg.run_dir, "final_metrics.json"), result)

    ckpt_path = os.path.join(cfg.run_dir, "model.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": asdict(cfg),
        "final_metrics": result,
    }, ckpt_path)

    print(f"Saved model checkpoint to: {ckpt_path}")
    print(f"\nSaved final metrics to: {os.path.join(cfg.run_dir, 'final_metrics.json')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[42, 123, 600], required=True)
    parser.add_argument("--depth", type=int, choices=[2, 4, 6], required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--root_dir",
        type=str,
        default=os.path.join("/scratch", os.environ["USER"], "runs_tlqnn_antsbees"),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = Config(
        seed=args.seed,
        depth=args.depth,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        root_dir=args.root_dir,
    )
    train_one_run(cfg, resume=args.resume)


if __name__ == "__main__":
    main()