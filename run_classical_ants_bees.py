"""Run frozen-ResNet18 classical baselines for Hymenoptera Ants vs Bees.

Expected layout:
    DATA_ROOT/train/ants, DATA_ROOT/train/bees
    DATA_ROOT/val/ants,   DATA_ROOT/val/bees

The original ``val`` folder is preserved as the untouched test set used in the
QTL paper.  A stratified portion of ``train`` is used only for checkpoint
selection, preventing test-set leakage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision import datasets, transforms

from classical_baseline_common import ExperimentConfig, run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/classical/ants_bees"))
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
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            normalize,
        ]
    )
    evaluation_transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor(), normalize]
    )

    train_augmented = datasets.ImageFolder(args.data_root / "train", transform=train_transform)
    # A second view of the same files removes random augmentation from validation.
    train_evaluation = datasets.ImageFolder(args.data_root / "train", transform=evaluation_transform)
    test_dataset = datasets.ImageFolder(args.data_root / "val", transform=evaluation_transform)
    if train_augmented.classes != test_dataset.classes:
        raise ValueError("Train and val folders do not contain identical class names.")

    indices = np.arange(len(train_augmented))
    targets = np.asarray(train_augmented.targets)
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=args.validation_fraction,
        random_state=args.split_seed,
        stratify=targets,
    )

    def datasets_factory(_: int):
        return (
            Subset(train_augmented, train_indices),
            Subset(train_evaluation, validation_indices),
            test_dataset,
        )

    config = ExperimentConfig(
        dataset="Hymenoptera Ants vs Bees",
        regime="predefined_test_split",
        num_classes=len(train_augmented.classes),
        class_names=tuple(train_augmented.classes),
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

