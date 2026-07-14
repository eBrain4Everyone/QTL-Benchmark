"""Fast cached-feature classical baselines for full or balanced-10K Fashion-MNIST."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision import datasets, transforms
from classical_baseline_common import ExperimentConfig
from classical_cached_common import run_cached_experiment

NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--regime", choices=("full", "balanced_10k"), required=True)
    p.add_argument("--data-root", type=Path, default=Path("data")); p.add_argument("--cache-dir", type=Path, default=Path("feature_cache"))
    p.add_argument("--output-dir", type=Path, default=Path("results/classical_cached/fashion_mnist")); p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32); p.add_argument("--num-workers", type=int, default=4); p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=[42,123,600]); p.add_argument("--heads", nargs="+", choices=("linear","mlp"), default=["linear","mlp"])
    p.add_argument("--split-seed", type=int, default=2026); p.add_argument("--validation-fraction", type=float, default=.15); p.add_argument("--rebuild-cache", action="store_true")
    a = p.parse_args()
    transform = transforms.Compose([transforms.Resize((224,224)), transforms.Grayscale(3), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    train = datasets.FashionMNIST(a.data_root, train=True, download=True, transform=transform); test = datasets.FashionMNIST(a.data_root, train=False, download=True, transform=transform)
    targets=np.asarray(train.targets); selected=np.arange(len(train))
    if a.regime == "balanced_10k":
        rng=np.random.default_rng(a.split_seed); selected=np.concatenate([rng.choice(np.flatnonzero(targets==c),1000,replace=False) for c in range(10)]); selected=rng.permutation(selected)
    tr, va=train_test_split(selected,test_size=a.validation_fraction,random_state=a.split_seed,stratify=targets[selected])
    factory=lambda: (Subset(train,tr),Subset(train,va),test)
    config=ExperimentConfig("Fashion-MNIST",a.regime,10,NAMES,a.output_dir,epochs=a.epochs,batch_size=a.batch_size,num_workers=a.num_workers,device=a.device,seeds=tuple(a.seeds),heads=tuple(a.heads))
    run_cached_experiment(config,factory,a.cache_dir,a.rebuild_cache,"Deterministic; cached and online-backbone models are equivalent.")
if __name__ == "__main__": main()

