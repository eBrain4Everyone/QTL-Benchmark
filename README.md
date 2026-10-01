# QTL-Benchmark: Towards Fair Benchmarking of Quantum Transfer Learning for Visual Classification

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b.svg)](https://arxiv.org/abs/2605.19417)
[![Conference](https://img.shields.io/badge/Conference-QAI%202026-blue)](https://qai.ieee.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

This repository contains the code for the paper **"Towards Fair Benchmarking of Quantum Transfer Learning for Visual Classification,"** accepted at the **2026 IEEE International Conference on Quantum Artificial Intelligence (QAI 2026)**.

QTL-Benchmark provides a controlled framework for evaluating representative **Quantum Transfer Learning (QTL)** methods under shared datasets, pretrained classical feature extraction, training settings, and evaluation metrics. This repository contains the implementations of the evaluated QTL methods, classical baselines, HPC launchers, saved experimental runs, and result-processing utilities used in the study.

---

## Overview

Quantum Transfer Learning combines pretrained classical feature extractors with trainable quantum models. In this benchmark, a pretrained **ResNet-18** extracts image representations, which are then processed by method-specific feature reduction or encoding modules before entering a parameterized quantum circuit.

The benchmark compares five QTL families:

- **DQN-QTL** — Dressed Quantum Network transfer learning
- **QPIE-inspired QTL** — multi-axis quantum feature encoding
- **AE-CQTL / TLQNN** — amplitude-encoded classical-quantum transfer learning
- **PVCQTL** — post-variational quantum transfer learning
- **ED-QTL** — ensemble-distillation quantum transfer learning

The main datasets are:

- **Fashion-MNIST**
- **Hymenoptera Ants vs Bees**

Selected configurations are also evaluated on **CIFAR-10**.

The benchmark reports predictive performance alongside resource-related properties, including the number of trainable parameters, quantum parameters, qubits, circuit depth, circuit size, and training time.

---

## Benchmark Pipeline

The evaluated methods follow the same high-level transfer-learning pipeline whenever applicable:

```text
Input image
    ↓
Standardized resizing and normalization
    ↓
ImageNet-pretrained ResNet-18
    ↓
Frozen 512-dimensional feature representation
    ↓
Method-specific feature reduction or quantum encoding
    ↓
Parameterized quantum circuit
    ↓
Quantum measurements
    ↓
Classical classification layer
```

The pretrained ResNet-18 backbone is frozen in the main experiments so that the comparison focuses on differences between the QTL heads.

### Main Experimental Settings

| Setting | Value |
|---|---|
| Backbone | ImageNet-pretrained ResNet-18 |
| Backbone output | 512 features |
| Backbone training | Frozen |
| Input resolution | 224 × 224 |
| Optimizer | Adam |
| Learning rate | `1e-3` |
| Batch size | `32` |
| Maximum training budget | 80 epochs |
| Main qubit settings | 4 and 6 qubits |
| Main circuit depth | 2 |
| AE-CQTL depth study | 2, 4, and 6 |
| Repeated-run seeds | 42, 123, and 600 |
| Quantum framework | PennyLane with PyTorch |
| Default simulator | `default.qubit` |
| Main loss | Cross-entropy |

Some configurations stop before the full 80-epoch budget when additional training does not improve the measured performance or simulation cost becomes too high. The completed number of epochs is recorded in the corresponding run directory.

---

## QTL Methods

### DQN-QTL

In this repository, **DQN** refers to **Dressed Quantum Network**, not a Deep Q-Network.

DQN-QTL uses a classical pre-network to reduce the 512-dimensional ResNet feature representation to the number of qubits. The reduced features are encoded using `RY` rotations and processed by trainable rotation layers with cyclic CNOT entanglement.

Pauli-Z expectation values are measured and passed to a classical classification layer.

Relevant files follow the naming pattern:

```text
train_dqn_qtl_<dataset>.py
run_dqn_*.sbatch
```

---

### QPIE-Inspired QTL

The QPIE-inspired implementation studies richer input encoding for quantum transfer learning.

A classical reducer generates three values per qubit, which are encoded using: RX, RY, and RZ
rotations before the variational quantum circuit.

This implementation is a simplified QPIE-inspired adaptation used within the shared benchmarking framework.

Relevant files include:

```text
train_simplified_qpie_<dataset>.py
run_qpie_qtl_hpc.sbatch
simplified_qpie_qtl_*/
```

---

### AE-CQTL / TLQNN

AE-CQTL uses amplitude encoding to map the full **512-dimensional** ResNet representation into a quantum state.

Since: 512 = 2^9, this method uses **9 qubits**.

The TLQNN-style circuit applies repeated blocks containing Hadamard gates, trainable rotations, and cyclic CNOT entanglement.

Circuit depths of: 2, 4, and 6 are evaluated to study sensitivity to circuit depth.

Relevant files include:

```text
train_tlqnn_<dataset>.py
run_tlqnn_array.sbatch
runs_tlqnn*/
summarize_tlqnn_results.py
```

---

### PVCQTL

PVCQTL studies post-variational quantum feature extraction using structured quantum measurements.

Two configurations are included:

- **Modified PVCQTL**, using structured multi-qubit Pauli observables
- **Variational PVCQTL**, adding a shallow trainable ansatz before structured measurement

These experiments examine how observable construction and post-variational processing affect the learned representation compared with standard single-qubit Pauli-Z measurements.

Relevant files include:

```text
train_pvcqtl_modified_*.py
train_pvcqtl_variational_*.py
run_variational_array.sbatch
runs_pvcqtl_*/
```

---

### ED-QTL

ED-QTL trains a quantum student model using both ground-truth labels and soft predictions from an ensemble of classical teacher models.

The teacher ensemble consists of:

- ResNet-18
- ResNet-34
- DenseNet-121

Teacher logits are averaged before computing the distillation objective.

The main distillation settings are:

| Setting | Value |
|---|---:|
| Temperature | `2.0` |
| Distillation weight | `0.4` |

Relevant files include:

```text
train_ensemble_distill_qnn_<dataset>.py
run_ensemble_distill_qnn_*.sbatch
ensemble_distill_qnn_*/
```

---

## Datasets

### Fashion-MNIST

Fashion-MNIST contains 10 clothing classes.

For the QTL pipeline:

- Original images are 28 × 28 grayscale
- Images are converted to three channels
- Images are resized to 224 × 224
- The official train/test split is used
- Selected 4-qubit experiments use a balanced 10,000-sample training subset to reduce simulation cost

---

### Hymenoptera Ants vs Bees

The Hymenoptera dataset provides a binary natural-image classification task.

The benchmark uses the standard:

```text
hymenoptera_data/
├── train/
│   ├── ants/
│   └── bees/
└── val/
    ├── ants/
    └── bees/
```

split.

Training augmentation includes horizontal flipping and small random rotations.

Some scripts contain the original HPC dataset path:

```text
/scratch/sr7849/data/hymenoptera_data
```

Update this path before running the code on another system.

---

### CIFAR-10

CIFAR-10 contains 10 natural-image classes.

The benchmark uses:

- The official train/test split
- Images resized to 224 × 224
- Selected DQN-QTL and AE-CQTL configurations

CIFAR-10 experiments cover selected configurations only and do not include every QTL family.

---

## Preprocessing

All datasets use ImageNet normalization to match the pretrained ResNet-18 backbone:

```python
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
```

---

## Repository Structure

The repository contains training scripts, Slurm launchers, baseline implementations, run directories, and analysis utilities.

```text
QTL-Benchmark/
├── train_dqn_qtl_*.py
├── train_simplified_qpie_*.py
├── train_tlqnn_*.py
├── train_pvcqtl_*.py
├── train_ensemble_distill_qnn_*.py
│
├── classical_baseline_common.py
├── classical_cached_common.py
│
├── run_dqn_*.sbatch
├── run_qpie_*.sbatch
├── run_tlqnn_*.sbatch
├── run_variational_*.sbatch
├── run_ensemble_*.sbatch
│
├── results/
│
├── dqn_qtl_*_runs/
├── simplified_qpie_qtl_*/
├── runs_tlqnn*/
├── runs_pvcqtl_*/
└── ensemble_distill_qnn_*/
```

### Training Scripts

Training files generally follow:

```text
train_dqn_qtl_*.py
train_simplified_qpie_*.py
train_tlqnn_*.py
train_pvcqtl_*.py
train_ensemble_distill_qnn_*.py
```

These files contain the corresponding model architecture, preprocessing pipeline, optimization settings, and checkpoint logic.

### HPC Launchers

Slurm launchers use the `.sbatch` extension.

Common naming patterns include:

```text
run_dqn_*.sbatch
run_qpie_*.sbatch
run_tlqnn_*.sbatch
run_variational_*.sbatch
run_ensemble_*.sbatch
sbatch_cached_*.sbatch
sbatch_noncache_resumable_*.sbatch
```

Array launchers may map array indices to seeds, qubit counts, circuit depths, or model variants.

### Results

Processed results are collected under:

```text
results/
```

Additional scripts are provided for:

- aggregating experiment outputs;
- computing mean and standard deviation;
- summarizing TLQNN experiments;
- plotting method- and dataset-specific results;
- loading saved QML models for inference.

---

## Classical Baselines

The repository includes classical transfer-learning baselines that use the same frozen ResNet-18 representation.

These baselines provide a reference for comparing the QTL heads against classical classifiers trained on the same pretrained features.

Relevant files include:

```text
classical_baseline_common.py
classical_cached_common.py
run_classical_<dataset>.py
run_cached_<dataset>.py
```

### Cached Mode

In cached mode, the frozen ResNet features are computed once and reused during classifier training.

This mode:

- reduces repeated backbone computation;
- supports repeated runs and hyperparameter studies;
- measures classifier-head training cost.

### Non-Cached Mode

In non-cached mode, images pass through preprocessing and ResNet-18 during every epoch.

This mode:

- includes repeated backbone inference;
- measures a larger portion of the transfer-learning pipeline;
- requires more training time.

Cached and non-cached training times measure different workloads and should be interpreted separately.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/eBrain4Everyone/QTL-Benchmark.git
cd QTL-Benchmark
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Upgrade `pip`:

```bash
python -m pip install --upgrade pip
```

Install the main dependencies:

```bash
pip install torch torchvision pennylane numpy scikit-learn pandas matplotlib tqdm
```

Some inference and noisy-backend experiments additionally require:

```bash
pip install qiskit qiskit-aer
```

For strict reproduction, match the PyTorch, PennyLane, CUDA, and simulator versions used in the original experiments, since version changes can affect runtime and differentiation behavior.

---

## Running the Code

Check the available arguments before launching a training script:

```bash
python train_dqn_qtl_fashionmnist.py --help
```

### DQN-QTL Example

```bash
python train_dqn_qtl_fashionmnist.py \
  --n_qubits 4 \
  --n_layers 2 \
  --epochs 80 \
  --batch_size 32 \
  --seed 42 \
  --device cuda
```

### AE-CQTL / TLQNN Example

```bash
python train_tlqnn_fashionmnist.py \
  --seed 42 \
  --depth 2 \
  --epochs 80 \
  --batch_size 32
```

Argument names may differ between model families. Use the `--help` option for the selected script before launching a run.

---

## Running on Slurm

Submit a launcher using:

```bash
sbatch <launcher>.sbatch
```

Examples:

```bash
sbatch run_dqn_qtl.sbatch
sbatch run_tlqnn_array.sbatch
sbatch run_variational_array.sbatch
```

Monitor jobs using:

```bash
squeue -u "$USER"
```

or:

```bash
sacct -j <JOB_ID> --format=JobID,State,Elapsed,ExitCode
```

The original experiments were executed in an HPC environment with NVIDIA A100 GPUs.

Quantum simulation may remain CPU-intensive even when classical backbone operations run on a GPU.

---

## Checkpoints and Resume Support

Long-running experiments store recovery checkpoints after completed epochs.

The main checkpoint file is:

```text
last_checkpoint.pt
```

Depending on the method, the checkpoint may contain:

- current epoch;
- classical model weights;
- quantum model weights;
- optimizer state;
- scheduler state;
- experiment configuration.

Interrupted runs can be resumed using the same configuration and run directory:

```bash
python <training_script>.py <same arguments> --resume
```

The seed, qubit count, circuit depth, and output directory must match the original run.

The final:

```text
model.pt
```

file stores the trained model and may not contain the full optimizer state required to continue training.

---

## Output Structure

A representative run directory contains:

```text
run_<index>_seed_<seed>_q<qubits>_d<depth>/
├── config.json
├── epoch_log.csv
├── last_checkpoint.pt
├── final_metrics.json
└── model.pt
```

| Output | Description |
|---|---|
| `config.json` | Experiment configuration |
| `epoch_log.csv` | Per-epoch loss, metrics, and runtime |
| `last_checkpoint.pt` | Latest resumable training state |
| `final_metrics.json` | Final metrics and run metadata |
| `model.pt` | Final trained model |
| `per_run_metrics.csv` | Metrics from individual seeds or repetitions |
| `summary_metrics.json` | Mean and standard deviation across available runs |

Use the raw JSON and CSV files when aggregating results.

---

## Evaluation Metrics

### Predictive Metrics

The benchmark reports:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- ROC-AUC

### Resource Metrics

The benchmark also records:

- Total trainable parameters
- Classical trainable parameters
- Quantum trainable parameters
- Qubit count
- Circuit depth
- Circuit size, where available
- Training time

Results are reported as mean ± standard deviation across seeds when repeated runs are available.

A standard deviation of zero can indicate that only one completed run was available and does not necessarily indicate zero variation across repeated experiments.

---

## Reproducing the Results

For controlled reproduction:

1. Confirm the dataset path and split.
2. Use the same image preprocessing and ImageNet normalization.
3. Keep the pretrained ResNet-18 backbone frozen.
4. Match the method-specific qubit count and circuit depth.
5. Match the optimizer, learning rate, weight decay, scheduler, batch size, and loss.
6. Preserve any balanced-subset restriction used by the selected configuration.
7. Use seeds `42`, `123`, and `600` when computational resources permit.
8. Record the actual number of completed epochs.
9. Aggregate the full-precision JSON and CSV outputs.
10. Report predictive metrics alongside computational and quantum-resource metrics.

---

## Notes

- AE-CQTL uses 9 qubits because the 512-dimensional feature representation is amplitude encoded.
- CIFAR-10 experiments cover selected configurations only.
- Some runs finish before the 80-epoch training budget.
- Cached and non-cached classical runtimes measure different workloads.
- Quantum simulation cost depends strongly on circuit width, circuit depth, simulator implementation, batching strategy, and available hardware.

For gate sequences, observables, argument definitions, and experiment-specific settings, refer to the corresponding training script and the paper.

---

## Citation

If you use this repository or benchmark in your research, please cite:

```bibtex
@article{innan2026towards,
  title={Towards Fair Benchmarking of Quantum Transfer Learning for Visual Classification},
  author={Innan, Nouhaila and Rehman, Saim and Shafique, Muhammad},
  journal={arXiv preprint arXiv:2605.19417},
  year={2026}
}
```

The IEEE QAI 2026 publication information can replace the arXiv entry once the final proceedings metadata and DOI are available.

---

## License

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.
