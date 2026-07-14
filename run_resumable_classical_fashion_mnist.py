"""Run frozen-ResNet18 classical baselines for Fashion-MNIST.

Two data regimes are supported because the QTL paper contains both full-data
and balanced 10,000-sample experiments.  A fixed split seed keeps dataset
membership identical across training seeds, while seeds 42/123/600 measure
initialization and optimization variation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision import datasets, transforms

from classical_baseline_resumable_common import ExperimentConfig, run_experiment


CLASS_NAMES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/classical/fashion_mnist"))
    parser.add_argument("--regime", choices=("full", "balanced_10k"), required=True)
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
    # This preprocessing exactly follows the paper: grayscale images become
    # three-channel 224x224 inputs normalized with ImageNet statistics.
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    base_train = datasets.FashionMNIST(args.data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(args.data_root, train=False, download=True, transform=transform)
    all_indices = np.arange(len(base_train))
    targets = np.asarray(base_train.targets)

    if args.regime == "balanced_10k":
        # Draw exactly 1,000 examples per class before the validation split.
        rng = np.random.default_rng(args.split_seed)
        selected = np.concatenate(
            [rng.choice(np.flatnonzero(targets == label), 1000, replace=False) for label in range(10)]
        )
        selected = rng.permutation(selected)
    else:
        selected = all_indices

    train_indices, validation_indices = train_test_split(
        selected,
        test_size=args.validation_fraction,
        random_state=args.split_seed,
        stratify=targets[selected],
    )

    def datasets_factory(_: int):
        # The split is deliberately independent of the model-training seed.
        return Subset(base_train, train_indices), Subset(base_train, validation_indices), test_dataset

    config = ExperimentConfig(
        dataset="Fashion-MNIST",
        regime=args.regime,
        num_classes=10,
        class_names=CLASS_NAMES,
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

