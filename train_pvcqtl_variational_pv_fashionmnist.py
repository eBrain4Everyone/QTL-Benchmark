#!/usr/bin/env python3
"""
PVCQTL - Variational + Post-Variational
Fashion-MNIST (10 classes), full dataset

Closest adaptation of the paper's Variational-PV approach:
- Frozen pretrained ResNet-18 backbone
- Classical pre-network maps ResNet features -> nq qubits
- Quantum feature map: angle encoding via RY + CZ
- One shallow parameterized ansatz block with RX/RY/RZ + linear CZ
- Rich Pauli-style observable measurements
- Classical post-network -> 10 classes

Runs:
- qubits: 4 or 6def train_one_run(cfg: Config):
    os.makedirs(cfg.run_dir, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)

    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.cuda.is_available() =", torch.cuda.is_available())
    print("Using device =", device)

    train_loader, test_loader = build_dataloaders(cfg)

    model = PVCQTLVariationalPVModel(
        n_qubits=cfg.qubits,
        locality=cfg.locality,
        num_classes=cfg.num_classes,
        hidden_dim=cfg.hidden_dim,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr,
    )

    save_json(os.path.join(cfg.run_dir, "config.json"), asdict(cfg))

    log_csv = os.path.join(cfg.run_dir, "epoch_log.csv")
    with open(log_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "train_acc",
            "test_loss", "test_acc",
            "precision_macro", "recall_macro", "f1_macro", "auc_macro",
            "epoch_time_sec"
        ])

    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()

        running_loss = 0.0
        running_correct = 0
        running_samples = 0
        epoch_start = time.time()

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

        test_metrics = evaluate(model, test_loader, criterion, device, cfg.num_classes)
        epoch_time = time.time() - epoch_start

        with open(log_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, train_loss, train_acc,
                test_metrics["loss"], test_metrics["acc"],
                test_metrics["precision"], test_metrics["recall"],
                test_metrics["f1"], test_metrics["auc"],
                epoch_time
            ])

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
            f"test_loss={test_metrics['loss']:.4f} test_acc={test_metrics['acc']:.2f}% | "
            f"prec={test_metrics['precision']:.4f} rec={test_metrics['recall']:.4f} "
            f"f1={test_metrics['f1']:.4f} auc={test_metrics['auc']:.4f} | "
            f"time={epoch_time:.2f}s"
        )

        ckpt_last_path = os.path.join(cfg.run_dir, "last_checkpoint.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(cfg),
        }, ckpt_last_path)

    total_time = time.time() - start_time

    final_metrics = evaluate(model, test_loader, criterion, device, cfg.num_classes)

    with open(log_csv, "r") as f:
        rows = list(csv.DictReader(f))
        last = rows[-1]

    result = {
        "variant": "PVCQTL Variational + Post-Variational",
        "qubits": cfg.qubits,
        "locality": cfg.locality,
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.lr,
        "train_acc_percent": float(last["train_acc"]),
        "train_loss": float(last["train_loss"]),
        "test_acc_percent": final_metrics["acc"],
        "test_loss": final_metrics["loss"],
        "precision_macro": final_metrics["precision"],
        "recall_macro": final_metrics["recall"],
        "f1_macro": final_metrics["f1"],
        "auc_macro_ovr": final_metrics["auc"],
        "training_time_sec": total_time,
        "num_measurements": model.q_layer.num_measurements,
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
- seeds: 42, 123, 600
- epochs: 80
- optimizer: Adam
- lr: 1e-3
- batch size: 32
"""

import os
data_root = os.path.join("/scratch", os.environ["USER"], "data")
import csv
import json
import time
import math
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

import pennylane as qml


# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def save_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# -----------------------------
# Config
# -----------------------------
@dataclass
class Config:
    qubits: int = 4
    locality: int = 2
    seed: int = 42
    epochs: int = 80
    batch_size: int = 32
    lr: float = 1e-3
    num_classes: int = 10
    hidden_dim: int = 128
    num_workers: int = 4
    root_dir: str = os.path.join("/scratch", os.environ["USER"], "runs_pvcqtl_variational_pv")
    device: str = "cuda"

    @property
    def run_dir(self) -> str:
        return os.path.join(
            self.root_dir,
            f"varpv_q{self.qubits}_L{self.locality}_seed{self.seed}"
        )


# -----------------------------
# Dataset
# -----------------------------
def build_dataloaders(cfg: Config):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_ds = datasets.FashionMNIST(
        root=data_root,
        train=True,
        download=True,
        transform=transform,
    )
    test_ds = datasets.FashionMNIST(
        root=data_root,
        train=False,
        download=True,
        transform=transform,
    )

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


# -----------------------------
# Frozen ResNet-18
# -----------------------------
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


# -----------------------------
# Observable construction
# -----------------------------
def generate_observables(n_qubits: int, locality: int):
    ops = []

    for i in range(n_qubits):
        for pauli in ["X", "Y", "Z"]:
            ops.append([(i, pauli)])

    if locality >= 2:
        valid_pairs = ["XY", "XZ", "YX", "YZ", "ZX", "ZY"]
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                for pair in valid_pairs:
                    ops.append([(i, pair[0]), (j, pair[1])])

    if locality >= 3:
        valid_triplets = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"]
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                for k in range(j + 1, n_qubits):
                    for tri in valid_triplets:
                        ops.append([(i, tri[0]), (j, tri[1]), (k, tri[2])])

    return ops


def build_pauli_operator(term, n_qubits: int):
    wire_to_pauli = {wire: p for wire, p in term}
    op = None
    for q in range(n_qubits):
        if q in wire_to_pauli:
            p = wire_to_pauli[q]
            if p == "X":
                cur = qml.PauliX(q)
            elif p == "Y":
                cur = qml.PauliY(q)
            elif p == "Z":
                cur = qml.PauliZ(q)
            else:
                raise ValueError(f"Unknown Pauli {p}")
        else:
            cur = qml.Identity(q)

        op = cur if op is None else op @ cur
    return op


# -----------------------------
# Quantum layer: Variational-PV
# -----------------------------
class VariationalPVQuantumLayer(nn.Module):
    def __init__(self, n_qubits: int, locality: int):
        super().__init__()
        self.n_qubits = n_qubits
        self.locality = locality
        self.dev = qml.device("default.qubit", wires=n_qubits)

        self.observable_terms = generate_observables(n_qubits, locality)
        self.num_measurements = len(self.observable_terms)

        weight_shapes = {
            "ansatz_weights": (n_qubits, 3),
        }

        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def circuit(inputs, ansatz_weights):
            # feature map: RY + CZ
            for q in range(n_qubits):
                qml.RY(inputs[q], wires=q)
            for q in range(n_qubits - 1):
                qml.CZ(wires=[q, q + 1])

            # shallow variational ansatz: RX/RY/RZ + linear CZ
            for q in range(n_qubits):
                qml.RX(ansatz_weights[q, 0], wires=q)
                qml.RY(ansatz_weights[q, 1], wires=q)
                qml.RZ(ansatz_weights[q, 2], wires=q)
            for q in range(n_qubits - 1):
                qml.CZ(wires=[q, q + 1])

            obs = [qml.expval(build_pauli_operator(term, n_qubits)) for term in self.observable_terms]
            return obs

        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for sample in x:
            out = self.qlayer(sample)
            outputs.append(out)
        return torch.stack(outputs, dim=0).to(x.dtype)


# -----------------------------
# Full model
# -----------------------------
class PVCQTLVariationalPVModel(nn.Module):
    def __init__(self, n_qubits: int, locality: int, num_classes: int, hidden_dim: int = 128):
        super().__init__()
        self.backbone = FrozenResNet18()

        self.pre_net = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, n_qubits),
        )

        self.q_layer = VariationalPVQuantumLayer(n_qubits, locality)
        q_out_dim = self.q_layer.num_measurements

        self.post_net = nn.Sequential(
            nn.Linear(q_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        q_inputs = self.pre_net(feats)
        q_inputs = torch.tanh(q_inputs) * math.pi
        q_feats = self.q_layer(q_inputs)
        logits = self.post_net(q_feats)
        return logits


# -----------------------------
# Eval
# -----------------------------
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


# -----------------------------
# Training
# -----------------------------
def train_one_run(cfg: Config, resume: bool = False):
    os.makedirs(cfg.run_dir, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)

    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.cuda.is_available() =", torch.cuda.is_available())
    print("Using device =", device)

    train_loader, test_loader = build_dataloaders(cfg)

    model = PVCQTLVariationalPVModel(
        n_qubits=cfg.qubits,
        locality=cfg.locality,
        num_classes=cfg.num_classes,
        hidden_dim=cfg.hidden_dim,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr,
    )

    save_json(os.path.join(cfg.run_dir, "config.json"), asdict(cfg))

    log_csv = os.path.join(cfg.run_dir, "epoch_log.csv")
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
        with open(log_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "train_acc",
                "test_loss", "test_acc",
                "precision_macro", "recall_macro", "f1_macro", "auc_macro",
                "epoch_time_sec"
            ])

    start_time = time.time()

    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()

        running_loss = 0.0
        running_correct = 0
        running_samples = 0
        epoch_start = time.time()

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

        test_metrics = evaluate(model, test_loader, criterion, device, cfg.num_classes)
        epoch_time = time.time() - epoch_start

        with open(log_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, train_loss, train_acc,
                test_metrics["loss"], test_metrics["acc"],
                test_metrics["precision"], test_metrics["recall"],
                test_metrics["f1"], test_metrics["auc"],
                epoch_time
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

    final_metrics = evaluate(model, test_loader, criterion, device, cfg.num_classes)

    with open(log_csv, "r") as f:
        rows = list(csv.DictReader(f))
        last = rows[-1]

    result = {
        "variant": "PVCQTL Variational + Post-Variational",
        "qubits": cfg.qubits,
        "locality": cfg.locality,
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.lr,
        "train_acc_percent": float(last["train_acc"]),
        "train_loss": float(last["train_loss"]),
        "test_acc_percent": final_metrics["acc"],
        "test_loss": final_metrics["loss"],
        "precision_macro": final_metrics["precision"],
        "recall_macro": final_metrics["recall"],
        "f1_macro": final_metrics["f1"],
        "auc_macro_ovr": final_metrics["auc"],
        "training_time_sec": total_time,
        "num_measurements": model.q_layer.num_measurements,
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
    parser.add_argument("--qubits", type=int, choices=[4, 6], required=True)
    parser.add_argument("--seed", type=int, choices=[42, 123, 600], required=True)
    parser.add_argument("--locality", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--root_dir", type=str, default="runs_pvcqtl_variational_pv")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = Config(
        qubits=args.qubits,
        seed=args.seed,
        locality=args.locality,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        root_dir=args.root_dir,
    )
    train_one_run(cfg, resume=args.resume)


if __name__ == "__main__":
    main()