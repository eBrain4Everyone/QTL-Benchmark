"""Run frozen-ResNet18 linear and MLP classical baselines for CIFAR-10."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision import datasets, transforms

from classical_baseline_resumable_common import ExperimentConfig, run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/classical/cifar10"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 600])
    parser.add_argument("--heads", choices=("linear", "mlp"), nargs="+", default=["linear", "mlp"])
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # QTL uses the same 224x224 ImageNet input convention for the frozen backbone.
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    base_train = datasets.CIFAR10(args.data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(args.data_root, train=False, download=True, transform=transform)
    indices = np.arange(len(base_train))
    targets = np.asarray(base_train.targets)
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=args.validation_fraction,
        random_state=args.split_seed,
        stratify=targets,
    )

    def datasets_factory(_: int):
        return Subset(base_train, train_indices), Subset(base_train, validation_indices), test_dataset

    config = ExperimentConfig(
        dataset="CIFAR-10",
        regime="full",
        num_classes=10,
        class_names=tuple(base_train.classes),
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        device=args.device,
        seeds=tuple(args.seeds),
        heads=tuple(args.heads),
    )
    run_experiment(config, datasets_factory)


if __name__ == "__main__":
    main()

