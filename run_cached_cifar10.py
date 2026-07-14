"""Fast cached-feature classical baselines for CIFAR-10."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision import datasets, transforms
from classical_baseline_common import ExperimentConfig
from classical_cached_common import run_cached_experiment

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--data-root",type=Path,default=Path("data")); p.add_argument("--cache-dir",type=Path,default=Path("feature_cache")); p.add_argument("--output-dir",type=Path,default=Path("results/classical_cached/cifar10"))
    p.add_argument("--epochs",type=int,default=80); p.add_argument("--batch-size",type=int,default=32); p.add_argument("--num-workers",type=int,default=4); p.add_argument("--device",default="cuda"); p.add_argument("--seeds",type=int,nargs="+",default=[42,123,600]); p.add_argument("--heads",nargs="+",choices=("linear","mlp"),default=["linear","mlp"]); p.add_argument("--split-seed",type=int,default=2026); p.add_argument("--validation-fraction",type=float,default=.15); p.add_argument("--rebuild-cache",action="store_true"); a=p.parse_args()
    transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    train=datasets.CIFAR10(a.data_root,train=True,download=True,transform=transform); test=datasets.CIFAR10(a.data_root,train=False,download=True,transform=transform); targets=np.asarray(train.targets); indices=np.arange(len(train)); tr,va=train_test_split(indices,test_size=a.validation_fraction,random_state=a.split_seed,stratify=targets)
    config=ExperimentConfig("CIFAR-10","full",10,tuple(train.classes),a.output_dir,epochs=a.epochs,batch_size=a.batch_size,num_workers=a.num_workers,device=a.device,seeds=tuple(a.seeds),heads=tuple(a.heads))
    run_cached_experiment(config,lambda:(Subset(train,tr),Subset(train,va),test),a.cache_dir,a.rebuild_cache,"Deterministic; cached and online-backbone models are equivalent.")
if __name__ == "__main__": main()

