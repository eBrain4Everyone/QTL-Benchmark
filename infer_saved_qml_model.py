#!/usr/bin/env python3

import os
import argparse
import json
import time
import sys
from pathlib import Path

import torch
import pandas as pd
import numpy as np

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import pennylane as qml


def pick_best_heron_backend(service, min_qubits):
    backends = service.backends(
        simulator=False,
        operational=True,
        min_num_qubits=min_qubits,
    )

    candidates = []

    for b in backends:
        name = b.name.lower()

        score = 0
        if "heron" in name:
            score += 100
        if "r3" in name:
            score += 30
        if "r2" in name:
            score += 20

        try:
            pending = b.status().pending_jobs
        except Exception:
            pending = 999999

        candidates.append((score, -pending, b.name, b))

    candidates = sorted(candidates, reverse=True)

    for score, _, name, backend in candidates:
        if score > 0:
            print(f"[INFO] Selected Heron backend: {name}")
            return backend

    raise RuntimeError("No active Heron r2/r3 backend found.")


def make_q_device(n_qubits, backend_mode="default", backend_name=None, shots=1024):
    if backend_mode == "default":
        print("[INFO] Using PennyLane default.qubit")
        return qml.device("default.qubit", wires=n_qubits)

    if backend_mode == "fake":
        print("[INFO] Using FakeMarrakesh backend")
        from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
        backend = FakeMarrakesh()
        return qml.device("qiskit.remote", wires=n_qubits, backend=backend, shots=shots)

    if backend_mode == "real":
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService()

        if backend_name is None or backend_name.lower() == "auto":
            backend = pick_best_heron_backend(service, min_qubits=n_qubits)
        else:
            backend = service.backend(backend_name)

        print(f"[INFO] Using real IBM backend: {backend.name}")

        return qml.device(
            "qiskit.remote",
            wires=n_qubits,
            backend=backend,
            shots=shots,
        )

    raise ValueError(f"Unknown backend_mode: {backend_mode}")


def get_dataset(dataset_name, data_dir, batch_size, max_test_samples=None):
    name = dataset_name.lower()

    imagenet_norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    if name == "fashionmnist":
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            imagenet_norm,
        ])

        test_set = datasets.FashionMNIST(
            root=data_dir,
            train=False,
            download=True,
            transform=transform,
        )
        num_classes = 10

    elif name == "cifar10":
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            imagenet_norm,
        ])

        test_set = datasets.CIFAR10(
            root=data_dir,
            train=False,
            download=True,
            transform=transform,
        )
        num_classes = 10

    elif name in ["antsbees", "ants_bees", "ants&bees"]:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            imagenet_norm,
        ])

        possible_dirs = [
            Path(data_dir) / "hymenoptera_data" / "val",
            Path(data_dir) / "val",
            Path(data_dir) / "hymenoptera_data",
            Path(data_dir),
        ]

        test_root = None
        for d in possible_dirs:
            if d.exists() and (d / "ants").exists() and (d / "bees").exists():
                test_root = d
                break

        if test_root is None:
            raise FileNotFoundError(
                "Could not find Ants & Bees validation folder. Expected one of:\n"
                "  data_dir/hymenoptera_data/val/ants and bees\n"
                "  data_dir/val/ants and bees\n"
                "  data_dir/ants and bees\n"
                f"Your data_dir was: {data_dir}"
            )

        print(f"[INFO] Using Ants & Bees folder: {test_root}")

        test_set = datasets.ImageFolder(
            root=str(test_root),
            transform=transform,
        )
        num_classes = 2

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    if max_test_samples is not None:
        indices = list(range(min(max_test_samples, len(test_set))))
        test_set = Subset(test_set, indices)

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return test_loader, num_classes


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu")

    if isinstance(ckpt, dict):
        print("[INFO] Checkpoint keys:", ckpt.keys())
    else:
        print("[INFO] Loaded raw state_dict checkpoint")

    return ckpt


def maybe_load_config_json(checkpoint_path):
    ckpt_dir = Path(checkpoint_path).parent
    config_path = ckpt_dir / "config.json"

    if config_path.exists():
        print(f"[INFO] Found config.json: {config_path}")
        with open(config_path, "r") as f:
            return json.load(f)

    return {}


def extract_config(ckpt, args):
    cfg = {}

    cfg.update(maybe_load_config_json(args.checkpoint))

    if isinstance(ckpt, dict):
        for key in ["config", "cfg", "args", "hyperparams"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                cfg.update(ckpt[key])

    cfg["n_qubits"] = int(cfg.get("n_qubits", cfg.get("qubits", args.n_qubits)))
    cfg["n_layers"] = int(cfg.get("n_layers", cfg.get("circuit_depth", cfg.get("depth", args.n_layers))))
    cfg["num_classes"] = int(cfg.get("num_classes", cfg.get("classes", args.num_classes)))
    cfg["technique"] = args.technique.lower()

    return cfg


def get_state_dict(ckpt):
    if not isinstance(ckpt, dict):
        return ckpt

    for key in ["model_state_dict", "state_dict", "model", "net"]:
        if key in ckpt:
            return ckpt[key]

    return ckpt


def build_model(args, cfg, q_device):
    technique = cfg["technique"]
    n_qubits = cfg["n_qubits"]
    n_layers = cfg["n_layers"]
    num_classes = cfg["num_classes"]

    if args.model_code_dir is not None:
        sys.path.insert(0, args.model_code_dir)

    if technique == "dqn":
        from train_dqn_qtl_antsbees import StandardizedDQNQTL

        return StandardizedDQNQTL(
            n_qubits=n_qubits,
            n_layers=n_layers,
            num_classes=num_classes,
            pre_hidden_dim=cfg.get("pre_hidden_dim", 128),
            freeze_backbone=cfg.get("freeze_backbone", True),
            pretrained_backbone=cfg.get("pretrained_backbone", True),
            q_device=q_device,
        )

    if technique == "tlqnn":
        from train_tlqnn_antsbees import TLQNNAntsBees

        return TLQNNAntsBees(
            n_qubits=n_qubits,
            depth=n_layers,
            num_classes=num_classes,
            q_device=q_device,
        )

    raise ValueError(f"Unknown technique for this script: {technique}")


def run_inference(model, test_loader, device):
    model.to(device)
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    start = time.time()

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(test_loader):
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_labels.extend(y.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

            print(f"[INFO] Batch {batch_idx + 1}/{len(test_loader)} done")

    elapsed = time.time() - start

    return np.array(all_labels), np.array(all_preds), np.array(all_probs), elapsed


def compute_metrics(labels, preds, probs, num_classes):
    metrics = {}

    metrics["accuracy"] = accuracy_score(labels, preds)
    metrics["precision_macro"] = precision_score(labels, preds, average="macro", zero_division=0)
    metrics["recall_macro"] = recall_score(labels, preds, average="macro", zero_division=0)
    metrics["f1_macro"] = f1_score(labels, preds, average="macro", zero_division=0)

    try:
        if num_classes == 2:
            metrics["auc"] = roc_auc_score(labels, probs[:, 1])
        else:
            metrics["auc"] = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    except Exception:
        metrics["auc"] = None

    return metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--technique", type=str, required=True, choices=["dqn", "tlqnn"])
    parser.add_argument("--dataset", type=str, default="AntsBees", choices=["FashionMNIST", "CIFAR10", "AntsBees"])

    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--model_code_dir", type=str, default=None)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n_qubits", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--num_classes", type=int, default=2)

    parser.add_argument("--backend_mode", type=str, default="default", choices=["default", "fake", "real"])
    parser.add_argument("--ibm_backend", type=str, default=None)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--max_test_samples", type=int, default=None)

    parser.add_argument("--output_dir", type=str, default="./inference_outputs")
    parser.add_argument("--output_name", type=str, default=None)

    parser.add_argument("--cpu", action="store_true")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    print(f"[INFO] Torch device: {device}")
    print(f"[INFO] Loading checkpoint: {args.checkpoint}")

    ckpt = load_checkpoint(args.checkpoint)
    cfg = extract_config(ckpt, args)

    if args.dataset == "AntsBees":
        cfg["num_classes"] = 2

    print("[INFO] Final config:")
    print(json.dumps(cfg, indent=2))

    q_device = make_q_device(
        n_qubits=cfg["n_qubits"],
        backend_mode=args.backend_mode,
        backend_name=args.ibm_backend,
        shots=args.shots,
    )

    print("[INFO] Building model")
    model = build_model(args, cfg, q_device)

    state_dict = get_state_dict(ckpt)

    print("[INFO] Loading model weights")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    print("[INFO] Missing keys:", missing)
    print("[INFO] Unexpected keys:", unexpected)

    test_loader, num_classes = get_dataset(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        max_test_samples=args.max_test_samples,
    )

    print("[INFO] Starting inference")
    labels, preds, probs, elapsed = run_inference(model, test_loader, device)

    metrics = compute_metrics(labels, preds, probs, num_classes)
    metrics["checkpoint"] = args.checkpoint
    metrics["technique"] = args.technique
    metrics["dataset"] = args.dataset
    metrics["backend_mode"] = args.backend_mode
    metrics["ibm_backend"] = args.ibm_backend
    metrics["shots"] = args.shots
    metrics["n_qubits"] = cfg["n_qubits"]
    metrics["n_layers"] = cfg["n_layers"]
    metrics["num_samples"] = len(labels)
    metrics["inference_time_sec"] = elapsed

    print("\n========== METRICS ==========")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    if args.output_name is None:
        ckpt_name = Path(args.checkpoint).stem
        parent_name = Path(args.checkpoint).parent.name
        output_name = f"{args.technique}_{parent_name}_{ckpt_name}_{args.backend_mode}"
    else:
        output_name = args.output_name

    metrics_path = os.path.join(args.output_dir, f"{output_name}_metrics.csv")
    preds_path = os.path.join(args.output_dir, f"{output_name}_predictions.csv")

    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    pred_df = pd.DataFrame({
        "label": labels,
        "prediction": preds,
    })

    for c in range(probs.shape[1]):
        pred_df[f"prob_class_{c}"] = probs[:, c]

    pred_df.to_csv(preds_path, index=False)

    print(f"\n[INFO] Saved metrics to: {metrics_path}")
    print(f"[INFO] Saved predictions to: {preds_path}")


if __name__ == "__main__":
    main()