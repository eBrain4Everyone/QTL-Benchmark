from pathlib import Path

"""
train_ensemble_distill_qnn_fashionmnist.py

Classical-to-Quantum Knowledge Distillation with an ensemble of classical teachers
adapted for FashionMNIST on HPC.

Setup:
- Dataset: FashionMNIST, 10 classes
- Split: deterministic 80/20 train/validation split from FashionMNIST train set
- Image preprocessing: resize 224x224, grayscale -> RGB, ImageNet normalization
- Teacher ensemble: ResNet18 + ResNet34 + DenseNet121
- Teacher backbones frozen; only classifier heads trained
- Quantum student: frozen ResNet18 backbone + FC reducer + amplitude-encoded PQC
- Student loss: CE + KL distillation from averaged teacher logits
- Optimizer: Adam
- Weight decay: 1e-3
- Epochs: 80
- Batch size: 32
- Seeds: 42, 123, 600
- Checkpoint/resume support via last_checkpoint.pt
"""

import argparse
import csv
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import transforms
from torchvision.datasets import FashionMNIST
from torchvision.models import (
    DenseNet121_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
    densenet121,
    resnet18,
    resnet34,
)\



@dataclass
class Config:
    dataset_name: str = "FashionMNIST (80/20 split)"
    data_dir: str = os.path.join("/scratch", os.environ.get("USER", "sr7849"), "data")
    output_dir: str = os.path.join(
        "/scratch",
        os.environ.get("USER", "sr7849"),
        "ensemble_distill_qnn_fashionmnist_80_20_runs",
    )

    seed: int = 42
    epochs: int = 80
    teacher_epochs: int = 20
    batch_size: int = 32
    lr: float = 1e-3
    teacher_lr: float = 1e-3
    weight_decay: float = 1e-3
    num_workers: int = 4
    image_size: int = 224
    num_classes: int = 10
    device: str = "cuda"

    alpha_ce: float = 0.4
    temperature: float = 2.0

    qubits: int = 4
    circuit_depth: int = 2
    reducer_hidden_dim: int = 128

    teacher_names: Tuple[str, ...] = ("resnet18", "resnet34", "densenet121")
    use_pretrained_teachers: bool = True
    use_pretrained_student_backbone: bool = True

    resume: bool = False

    @property
    def run_dir(self) -> str:
        return os.path.join(
            self.output_dir,
            f"ensembleKD_q{self.qubits}_d{self.circuit_depth}_seed{self.seed}",
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> float:
    try:
        if num_classes == 2:
            return float(roc_auc_score(y_true, y_prob[:, 1]))
        return float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def build_loaders(cfg: Config):
    transform = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    full_dataset = FashionMNIST(
        root=cfg.data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    # --- Step 1: 80/20 split ---
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    split_gen = torch.Generator().manual_seed(cfg.seed)

    train_ds, val_ds = random_split(
        full_dataset,
        [train_size, val_size],
        generator=split_gen,
    )

    # --- Step 2: SUBSET (10k / 2k) ---
    subset_gen = torch.Generator().manual_seed(cfg.seed)

    train_indices = torch.randperm(len(train_ds), generator=subset_gen)[:10000]
    val_indices = torch.randperm(len(val_ds), generator=subset_gen)[:2000]

    train_ds = Subset(train_ds, train_indices)
    val_ds = Subset(val_ds, val_indices)

    loader_gen = torch.Generator().manual_seed(cfg.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=loader_gen,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"FashionMNIST full train set size: {len(full_dataset)}")
    print(f"Original 80/20 split: train={train_size}, val={val_size}")
    print(f"FINAL subset sizes: train={len(train_ds)}, val={len(val_ds)}")

    return train_loader, val_loader

def safe_weights(model_name: str, use_pretrained: bool):
    if not use_pretrained:
        return None

    try:
        if model_name == "resnet18":
            return ResNet18_Weights.IMAGENET1K_V1
        if model_name == "resnet34":
            return ResNet34_Weights.IMAGENET1K_V1
        if model_name == "densenet121":
            return DenseNet121_Weights.IMAGENET1K_V1
    except Exception:
        return None

    return None


class FrozenFeatureTeacher(nn.Module):
    def __init__(self, name: str, num_classes: int, use_pretrained: bool = True):
        super().__init__()
        self.name = name

        weights = safe_weights(name, use_pretrained)

        try:
            if name == "resnet18":
                base = resnet18(weights=weights)
                in_features = base.fc.in_features
                base.fc = nn.Identity()
                self.features = base
                self.classifier = nn.Linear(in_features, num_classes)

            elif name == "resnet34":
                base = resnet34(weights=weights)
                in_features = base.fc.in_features
                base.fc = nn.Identity()
                self.features = base
                self.classifier = nn.Linear(in_features, num_classes)

            elif name == "densenet121":
                base = densenet121(weights=weights)
                in_features = base.classifier.in_features
                base.classifier = nn.Identity()
                self.features = base
                self.classifier = nn.Linear(in_features, num_classes)

            else:
                raise ValueError(f"Unknown teacher name: {name}")

        except Exception as e:
            print(f"[WARN] Failed to load pretrained {name}: {e}")
            print(f"[WARN] Falling back to randomly initialized {name}.")

            if name == "resnet18":
                base = resnet18(weights=None)
                in_features = base.fc.in_features
                base.fc = nn.Identity()
                self.features = base
                self.classifier = nn.Linear(in_features, num_classes)
            elif name == "resnet34":
                base = resnet34(weights=None)
                in_features = base.fc.in_features
                base.fc = nn.Identity()
                self.features = base
                self.classifier = nn.Linear(in_features, num_classes)
            elif name == "densenet121":
                base = densenet121(weights=None)
                in_features = base.classifier.in_features
                base.classifier = nn.Identity()
                self.features = base
                self.classifier = nn.Linear(in_features, num_classes)
            else:
                raise

        for p in self.features.parameters():
            p.requires_grad = False
        self.features.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.features(x)
        return self.classifier(feats)


@torch.no_grad()
def ensemble_logits(teachers: List[nn.Module], x: torch.Tensor) -> torch.Tensor:
    outs = [t(x) for t in teachers]
    return torch.stack(outs, dim=0).mean(dim=0)


def make_amplitude_qnode(n_qubits: int, depth: int):
    # shots is not set, so default.qubit uses analytic expectation values.
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AmplitudeEmbedding(
            features=inputs,
            wires=range(n_qubits),
            normalize=True,
            pad_with=0.0,
        )

        for d in range(depth):
            for q in range(n_qubits):
                qml.RX(weights[d, q, 0], wires=q)
                qml.RY(weights[d, q, 1], wires=q)
                qml.RZ(weights[d, q, 2], wires=q)

            for q in range(n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            if n_qubits > 1:
                qml.CNOT(wires=[n_qubits - 1, 0])

        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    weight_shapes = {"weights": (depth, n_qubits, 3)}
    return qml.qnn.TorchLayer(circuit, weight_shapes)


class FrozenResNet18Feature(nn.Module):
    def __init__(self, use_pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if use_pretrained else None

        try:
            base = resnet18(weights=weights)
        except Exception as e:
            print(f"[WARN] Failed to load pretrained student ResNet18: {e}")
            base = resnet18(weights=None)

        self.features = nn.Sequential(*list(base.children())[:-1])

        for p in self.features.parameters():
            p.requires_grad = False
        self.features.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z = self.features(x)
            return z.flatten(1)


class DistilledQNNStudent(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        amp_dim = 2 ** cfg.qubits

        self.backbone = FrozenResNet18Feature(cfg.use_pretrained_student_backbone)

        self.reducer = nn.Sequential(
            nn.Linear(512, cfg.reducer_hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.reducer_hidden_dim, amp_dim),
        )

        self.qlayer = make_amplitude_qnode(cfg.qubits, cfg.circuit_depth)
        self.head = nn.Linear(cfg.qubits, cfg.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        amp_features = self.reducer(feats)

        amp_cpu = amp_features.to("cpu")


        q_outs = []
        for sample in amp_cpu:
            q_outs.append(self.qlayer(sample))

        q_out = torch.stack(q_outs, dim=0).to(feats.device).float()
        return self.head(q_out)


def distillation_loss(student_logits, teacher_logits, y, alpha_ce: float, temperature: float):
    hard_ce = F.cross_entropy(student_logits, y)

    log_p_s = F.log_softmax(student_logits / temperature, dim=1)
    p_t = F.softmax(teacher_logits / temperature, dim=1)
    soft_kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature ** 2)

    return alpha_ce * hard_ce + (1.0 - alpha_ce) * soft_kl


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_y, all_pred, all_prob = [], [], []
    ce = nn.CrossEntropyLoss()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = ce(logits, y)
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        all_y.append(y.cpu().numpy())
        all_pred.append(preds.cpu().numpy())
        all_prob.append(probs.cpu().numpy())

    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)

    return {
        "loss": float(total_loss / max(1, total_samples)),
        "acc": float(accuracy_score(y_true, y_pred) * 100.0),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc": safe_auc(y_true, y_prob, num_classes),
    }


def train_teachers(cfg: Config, train_loader, val_loader, device: torch.device, run_dir: Path):
    teacher_dir = run_dir / "teachers"
    teacher_dir.mkdir(parents=True, exist_ok=True)

    teachers = []
    ce = nn.CrossEntropyLoss()

    for name in cfg.teacher_names:
        teacher_path = teacher_dir / f"{name}_teacher.pt"

        teacher = FrozenFeatureTeacher(
            name=name,
            num_classes=cfg.num_classes,
            use_pretrained=cfg.use_pretrained_teachers,
        ).to(device)

        if cfg.resume and teacher_path.exists():
            print(f"[Teacher {name}] loading saved teacher: {teacher_path}")
            teacher.load_state_dict(torch.load(teacher_path, map_location=device)["model_state_dict"])
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            teachers.append(teacher)
            continue

        opt = torch.optim.Adam(
            filter(lambda p: p.requires_grad, teacher.parameters()),
            lr=cfg.teacher_lr,
            weight_decay=cfg.weight_decay,
        )

        print(f"\nTraining teacher: {name}")
        for ep in range(1, cfg.teacher_epochs + 1):
            teacher.train()
            teacher.features.eval()

            running_loss = 0.0
            running_correct = 0
            running_samples = 0

            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                logits = teacher(x)
                loss = ce(logits, y)
                loss.backward()
                opt.step()

                preds = logits.argmax(dim=1)
                bs = y.size(0)
                running_loss += loss.item() * bs
                running_correct += (preds == y).sum().item()
                running_samples += bs

            val_metrics = evaluate(teacher, val_loader, device, cfg.num_classes)
            print(
                f"[Teacher {name}] epoch {ep:03d}/{cfg.teacher_epochs} | "
                f"train_loss={running_loss/running_samples:.4f} "
                f"train_acc={100.0*running_correct/running_samples:.2f}% | "
                f"val_acc={val_metrics['acc']:.2f}%"
            )

        torch.save(
            {
                "model_state_dict": teacher.state_dict(),
                "config": asdict(cfg),
            },
            teacher_path,
        )

        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        teachers.append(teacher)

    return teachers


def train_student(cfg: Config, teachers: List[nn.Module], train_loader, val_loader, device: torch.device):
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    save_json(str(run_dir / "config.json"), asdict(cfg))

    student = DistilledQNNStudent(cfg).to(device)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, student.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    epoch_csv = run_dir / "epoch_log.csv"
    last_ckpt = run_dir / "last_checkpoint.pt"

    start_epoch = 1
    if cfg.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device)
        student.load_state_dict(ckpt["student_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resuming student from: {last_ckpt}")
        print(f"Starting from epoch {start_epoch}")
    else:
        with open(epoch_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "auc_macro_ovr",
                "epoch_time_sec",
            ])

    start_time = time.time()

    for epoch in range(start_epoch, cfg.epochs + 1):
        student.train()
        epoch_start = time.time()

        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.no_grad():
                t_logits = ensemble_logits(teachers, x)

            s_logits = student(x)

            loss = distillation_loss(
                s_logits,
                t_logits,
                y,
                alpha_ce=cfg.alpha_ce,
                temperature=cfg.temperature,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            preds = s_logits.argmax(dim=1)
            bs = y.size(0)
            running_loss += loss.item() * bs
            running_correct += (preds == y).sum().item()
            running_samples += bs

        train_loss = running_loss / max(1, running_samples)
        train_acc = 100.0 * running_correct / max(1, running_samples)
        val_metrics = evaluate(student, val_loader, device, cfg.num_classes)
        epoch_time = time.time() - epoch_start

        with open(epoch_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                train_loss,
                train_acc,
                val_metrics["loss"],
                val_metrics["acc"],
                val_metrics["precision"],
                val_metrics["recall"],
                val_metrics["f1"],
                val_metrics["auc"],
                epoch_time,
            ])

        print(
            f"[Student] epoch {epoch:03d}/{cfg.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.2f}% | "
            f"prec={val_metrics['precision']:.4f} rec={val_metrics['recall']:.4f} "
            f"f1={val_metrics['f1']:.4f} auc={val_metrics['auc']:.4f} | "
            f"time={epoch_time:.2f}s"
        )

        torch.save(
            {
                "epoch": epoch,
                "student_state_dict": student.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": asdict(cfg),
            },
            last_ckpt,
        )

    training_time = time.time() - start_time
    final_metrics = evaluate(student, val_loader, device, cfg.num_classes)

    with open(epoch_csv, "r") as f:
        rows = list(csv.DictReader(f))
        last = rows[-1]

    quantum_params = count_trainable_parameters(student.qlayer)
    classical_params = count_trainable_parameters(student) - quantum_params

    result = {
        "Dataset": cfg.dataset_name,
        "Method": "Ensemble Classical-to-Quantum Knowledge Distillation",
        "Classical backbone": "Teacher ensemble: " + "+".join(cfg.teacher_names) + "; student reducer backbone: ResNet18",
        "Transfer Strategy": "Classical teacher ensemble logits distilled into trainable QNN student",
        "Seed": cfg.seed,
        "Qubits": cfg.qubits,
        "Circuit Depth": cfg.circuit_depth,
        "Classes": cfg.num_classes,
        "Epochs": cfg.epochs,
        "Training Mode": "Train teacher classifier heads, freeze teachers, train QNN student with CE+KL distillation",
        "Optimizer": "Adam",
        "Learning Rate": cfg.lr,
        "Weight Decay": cfg.weight_decay,
        "Batch size": cfg.batch_size,
        "Input Encoding Mechanism": "FC dimensionality reduction to 2^qubits followed by amplitude encoding",
        "Train acc(%)": float(last["train_acc"]),
        "Train loss": float(last["train_loss"]),
        "Test acc(%)": final_metrics["acc"],
        "Test Loss (%)": final_metrics["loss"],
        "Precision": final_metrics["precision"],
        "F1 Score": final_metrics["f1"],
        "Recall": final_metrics["recall"],
        "AUC": final_metrics["auc"],
        "Training Time (s)": training_time,
        "No. of Classical Paramters": classical_params,
        "No. of Quantum Paramters": quantum_params,
    }

    save_json(str(run_dir / "final_metrics.json"), result)

    torch.save(
        {
            "student_state_dict": student.state_dict(),
            "config": asdict(cfg),
            "final_metrics": result,
        },
        run_dir / "model.pt",
    )

    print(f"Saved final metrics to: {run_dir / 'final_metrics.json'}")
    print(f"Saved final model to: {run_dir / 'model.pt'}")

    return result


def parse_args() -> Config:
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=42, choices=[42, 123, 600])
    parser.add_argument("--qubits", type=int, default=4, choices=[4, 6])
    parser.add_argument("--circuit_depth", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--teacher_epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--teacher_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--alpha_ce", type=float, default=0.4)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--data_dir", type=str, default=os.path.join("/scratch", os.environ.get("USER", "sr7849"), "data"))
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(
            "/scratch",
            os.environ.get("USER", "sr7849"),
            "ensemble_distill_qnn_fashionmnist_80_20_runs",
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no_pretrained_teachers", action="store_true")
    parser.add_argument("--no_pretrained_student_backbone", action="store_true")

    args = parser.parse_args()

    return Config(
        seed=args.seed,
        qubits=args.qubits,
        circuit_depth=args.circuit_depth,
        epochs=args.epochs,
        teacher_epochs=args.teacher_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        teacher_lr=args.teacher_lr,
        weight_decay=args.weight_decay,
        alpha_ce=args.alpha_ce,
        temperature=args.temperature,
        num_workers=args.num_workers,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        resume=args.resume,
        use_pretrained_teachers=not args.no_pretrained_teachers,
        use_pretrained_student_backbone=not args.no_pretrained_student_backbone,
    )


def main():
    cfg = parse_args()
    set_seed(cfg.seed)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    print(json.dumps(asdict(cfg), indent=2))
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.cuda.is_available() =", torch.cuda.is_available())
    print("Using device =", device)

    train_loader, val_loader = build_loaders(cfg)

    teachers = train_teachers(cfg, train_loader, val_loader, device, Path(cfg.run_dir))
    result = train_student(cfg, teachers, train_loader, val_loader, device)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
