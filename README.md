# Towards Fair Benchmarking of Quantum Transfer Learning

A controlled benchmark for evaluating representative **Quantum Transfer Learning (QTL)** methods under shared datasets, classical feature extraction, training settings, and reporting metrics.

This repository accompanies the paper **“Towards Fair Benchmarking of Quantum Transfer Learning.”** It contains the implementations, HPC launchers, classical baselines, saved experimental runs, and result-processing utilities used to compare multiple QTL families.

The benchmark focuses on a simple question:

> When the classical backbone and experimental protocol are controlled, how do different quantum transfer strategies compare in predictive performance, circuit design, parameter cost, and training time?

---

## Overview

Quantum transfer learning uses a pretrained classical model to extract useful representations before passing a compressed version of those representations through a trainable quantum circuit. This is a practical near-term QML setting because the quantum component operates on compact features rather than raw high-dimensional images.

The benchmark compares five QTL families:

- **DQN-QTL** — Dressed Quantum Network transfer learning
- **QPIE-inspired QTL** — multi-axis quantum feature encoding
- **AE-CQTL / TLQNN** — amplitude-encoded classical-quantum transfer learning
- **PVCQTL** — post-variational transfer with structured quantum measurements
- **ED-QTL** — ensemble-distillation quantum transfer learning

The two main datasets are:

- **Fashion-MNIST**, representing structured grayscale multiclass classification
- **Hymenoptera Ants vs Bees**, representing low-data natural-image transfer learning

**CIFAR-10** is included as an additional evaluation setting for selected configurations. Because every QTL family was not evaluated on CIFAR-10, those results should be treated as configuration-level evidence rather than a complete cross-family leaderboard.

---

## Shared Benchmark Pipeline

All methods follow the same high-level transfer-learning structure whenever possible:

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

The pretrained ResNet-18 feature extractor is frozen in the main experiments. This helps isolate the effect of the QTL head instead of mixing quantum-head behavior with full end-to-end retraining of the classical backbone.

### Shared experimental constants

| Setting | Main benchmark choice |
|---|---|
| Backbone | ImageNet-pretrained ResNet-18 |
| Backbone output | 512 features |
| Backbone training | Frozen by default |
| Input resolution | 224 × 224 |
| Optimizer | Adam |
| Learning rate | `1e-3` |
| Batch size | `32` |
| Maximum training budget | Up to `80` epochs |
| Main qubit settings | 4 and 6 qubits |
| Main circuit depth | 2 |
| Depth study | `{2, 4, 6}` for AE-CQTL |
| Repeated-run seeds | `{42, 123, 600}` when feasible |
| Quantum framework | PennyLane with PyTorch |
| Default simulator | `default.qubit` |
| Main loss | Cross-entropy |

Some configurations stopped before the full 80-epoch budget because further training produced no measurable improvement or simulation cost became prohibitive. The actual number of completed epochs is recorded in each run directory.

---

## Compared QTL Methods

### DQN-QTL

In this repository, **DQN means Dressed Quantum Network**, not a reinforcement-learning Deep Q-Network.

DQN-QTL uses a classical pre-network to reduce the 512 ResNet features to the number of qubits. The reduced values are angle-encoded using `RY` rotations and processed by trainable rotation layers with cyclic CNOT entanglement. Pauli-Z expectation values are measured and passed to a final classical classifier.

This serves as the compact baseline QTL strategy in the benchmark.

Relevant scripts follow the naming pattern:

```text
train_dqn_qtl_<dataset>.py
run_dqn_*.sbatch
```

### QPIE-Inspired QTL

The QPIE-inspired implementation evaluates whether richer input encoding improves transfer from pretrained features. A classical reducer produces three values per qubit, which are encoded through `RX`, `RY`, and `RZ` rotations before the variational circuit.

This is a **simplified QPIE-inspired adaptation**, not a complete reproduction of the original QPIE architecture.

Look for:

```text
train_simplified_qpie_<dataset>.py
run_qpie_qtl_hpc.sbatch
simplified_qpie_qtl_*/
```

### AE-CQTL / TLQNN

AE-CQTL uses amplitude encoding to place the complete 512-dimensional ResNet feature vector into a quantum state. Since `512 = 2^9`, this family uses **9 qubits**.

The TLQNN-style circuit applies repeated blocks of Hadamard gates, trainable rotations, and cyclic CNOT entanglement. It is evaluated at depths 2, 4, and 6 to study circuit-depth sensitivity.

Look for:

```text
train_tlqnn_<dataset>.py
run_tlqnn_array.sbatch
runs_tlqnn*/
summarize_tlqnn_results.py
```

### PVCQTL

PVCQTL focuses on post-variational quantum feature extraction and structured observable measurements. Two versions are included:

- **Modified PVCQTL**, which emphasizes structured multi-qubit Pauli observables
- **Variational PVCQTL**, which adds a shallow trainable ansatz before structured measurement

These experiments test whether observable construction and post-variational processing provide useful information beyond standard single-qubit Pauli-Z readout.

Look for:

```text
train_pvcqtl_modified_*.py
train_pvcqtl_variational_*.py
run_variational_array.sbatch
runs_pvcqtl_*/
```

### ED-QTL

ED-QTL trains a quantum student using both ground-truth labels and soft predictions from an ensemble of classical teachers. The teacher ensemble uses ResNet-18, ResNet-34, and DenseNet-121, with their logits averaged before computing the distillation objective.

The main distillation constants are:

| Constant | Value |
|---|---:|
| Temperature | `2.0` |
| Distillation weight | `0.4` |

Look for:

```text
train_ensemble_distill_qnn_<dataset>.py
run_ensemble_distill_qnn_*.sbatch
ensemble_distill_qnn_*/
```

---

## Datasets and Preprocessing

### Fashion-MNIST

- 10 clothing classes
- Original 28 × 28 grayscale images
- Converted to three channels for ResNet-18
- Resized to 224 × 224
- Official train/test split
- Selected 4-qubit experiments use a class-balanced 10,000-sample training subset to manage simulation cost

### Ants vs Bees

- Binary natural-image classification
- Uses the standard Hymenoptera `train/` and `val/` split
- Training augmentation includes horizontal flipping and small random rotations
- Represents the low-data transfer-learning setting

Expected structure:

```text
hymenoptera_data/
├── train/
│   ├── ants/
│   └── bees/
└── val/
    ├── ants/
    └── bees/
```

Some scripts contain the original HPC dataset path:

```text
/scratch/sr7849/data/hymenoptera_data
```

Update that path before running on a different machine.

### CIFAR-10

- 10 natural-image classes
- Official train/test split
- Resized to 224 × 224
- Used only for selected DQN-QTL and AE-CQTL configurations in the paper

### Normalization

All datasets use ImageNet normalization for compatibility with the pretrained ResNet-18:

```python
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
```

---

## Repository Guide

The repository includes both source files and generated run folders at the top level. The following overview is intended to help with navigation without documenting every individual file.

### Training code

Training scripts generally begin with `train_` and identify both the method and dataset:

```text
train_dqn_qtl_*.py
train_simplified_qpie_*.py
train_tlqnn_*.py
train_pvcqtl_*.py
train_ensemble_distill_qnn_*.py
```

Start here when inspecting a model’s architecture, preprocessing, configurable arguments, loss, optimizer, or checkpoint behavior.

### HPC launchers

Files ending in `.sbatch` contain the Slurm resource requests and commands used to launch experiments on the HPC cluster.

Common patterns include:

```text
run_dqn_*.sbatch
run_qpie_*.sbatch
run_tlqnn_*.sbatch
run_variational_*.sbatch
run_ensemble_*.sbatch
sbatch_cached_*.sbatch
sbatch_noncache_resumable_*.sbatch
```

Array launchers usually map array indices to seeds, qubit counts, depths, or method variants. Inspect the mapping inside the launcher before submitting it.

### Saved run directories

Folders containing terms such as `runs`, a method name, seed, qubit count, or depth usually contain generated experiment outputs:

```text
dqn_qtl_*_runs/
simplified_qpie_qtl_*/
runs_tlqnn*/
runs_pvcqtl_*/
ensemble_distill_qnn_*/
run_0_seed_42_q4_d2/
```

These directories are useful for inspecting completed configurations, epoch logs, final metrics, and saved models. They are not separate model implementations.

### Results and analysis

The main processed outputs are collected under:

```text
results/
```

Supporting utilities include scripts for:

- Combining run outputs into CSV files
- Calculating mean, standard deviation, and variance
- Summarizing TLQNN experiments
- Plotting method- or dataset-specific results
- Loading saved QML models for inference

Look for filenames containing:

```text
aggregate
summarize
results_csv
plot
infer
```

---

## Classical Baselines

The repository also includes classical transfer-learning baselines that use the same frozen ResNet-18 representation. These baselines help determine how much performance comes from the pretrained classical backbone and whether a QTL head offers useful behavior beyond a simpler classical readout.

Relevant files include:

```text
classical_baseline_common.py
classical_cached_common.py
run_classical_<dataset>.py
run_cached_<dataset>.py
```

### Cached baseline mode

The frozen ResNet features are computed once and reused while training the classical head.

- Faster for repeated runs and hyperparameter sweeps
- Measures head-training cost
- Does not include repeated backbone inference in the reported runtime

### Non-cached baseline mode

Images pass through preprocessing and ResNet-18 during every epoch.

- Provides a more complete end-to-end runtime
- Better timing reference for comparison with the full transfer pipeline
- Slower even though backbone gradients remain disabled

Cached and non-cached runs should produce comparable predictive behavior, but their training times measure different workloads and should not be compared as if they were identical.

---

## Installation

```bash
git clone https://github.com/eBrain4Everyone/QTL-Benchmark.git
cd QTL-Benchmark

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision pennylane numpy scikit-learn pandas matplotlib tqdm
```

Some inference or noisy-backend experiments may additionally require:

```bash
pip install qiskit qiskit-aer
```

For strict reproduction, use the same PyTorch, PennyLane, CUDA, and simulator versions as the original environment because version changes can affect runtime and differentiation behavior.

---

## Running an Experiment

Inspect the available options before launching a script:

```bash
python train_dqn_qtl_fashionmnist.py --help
```

A typical DQN-QTL command follows this form:

```bash
python train_dqn_qtl_fashionmnist.py \
  --n_qubits 4 \
  --n_layers 2 \
  --epochs 80 \
  --batch_size 32 \
  --seed 42 \
  --device cuda
```

The TLQNN/AE-CQTL depth study follows this form:

```bash
python train_tlqnn_fashionmnist.py \
  --seed 42 \
  --depth 2 \
  --epochs 80 \
  --batch_size 32
```

Argument names can differ slightly across method families. Use each script’s `--help` output instead of assuming every command-line interface is identical.

---

## Running on Slurm

Submit a launcher with:

```bash
sbatch <launcher>.sbatch
```

For example:

```bash
sbatch run_dqn_qtl.sbatch
sbatch run_tlqnn_array.sbatch
sbatch run_variational_array.sbatch
```

Monitor jobs with:

```bash
squeue -u "$USER"
sacct -j <JOB_ID> --format=JobID,State,Elapsed,ExitCode
```

The original experiments were run in an HPC environment with NVIDIA A100 GPUs. Hybrid simulation can still be CPU-heavy because the quantum simulator may evaluate circuits on CPU while ResNet operations run on GPU. Low GPU utilization does not necessarily indicate that the job has stalled.

---

## Checkpoints and Resume Support

Long-running experiments save a recovery checkpoint after completed epochs:

```text
last_checkpoint.pt
```

Depending on the method, it contains:

- Current epoch
- Classical and quantum model weights
- Optimizer state
- Scheduler state when used
- Experiment configuration

Resume an interrupted run using the same configuration and output directory:

```bash
python <training_script>.py <same arguments> --resume
```

The seed, qubit count, depth, and output location must identify the same run directory. Otherwise, the script may search for a different checkpoint.

The final `model.pt` file is intended for reuse or inference and may not contain the complete optimizer state required to resume training.

---

## Output Structure

A typical run directory contains:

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
| `config.json` | Resolved experiment settings |
| `epoch_log.csv` | Per-epoch losses, metrics, and runtime |
| `last_checkpoint.pt` | Latest resumable training state |
| `final_metrics.json` | Final metrics and experiment metadata |
| `model.pt` | Final trained model |
| `per_run_metrics.csv` | Results from individual seeds or repetitions |
| `summary_metrics.json` | Mean and standard deviation across available runs |

Use the raw JSON and CSV outputs for analysis rather than manually averaging rounded values from paper tables.

---

## Evaluation

### Predictive metrics

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- ROC-AUC

### Resource metrics

- Total trainable parameters
- Classical trainable parameters
- Quantum trainable parameters
- Qubit count
- Circuit depth
- Circuit size where available
- Training time

Results are reported as mean ± standard deviation across seeds when repeated runs are available. A standard deviation of zero may indicate that only one completed run was available; it should not automatically be interpreted as perfect stability.

---

## Reproduction Checklist

For a controlled reproduction:

1. Confirm the dataset path and split.
2. Use the same image preprocessing and ImageNet normalization.
3. Keep the pretrained ResNet-18 backbone frozen.
4. Match the method-specific qubit and depth settings.
5. Match the optimizer, learning rate, weight decay, scheduler, batch size, and loss.
6. Preserve any balanced-subset restriction used by that configuration.
7. Run seeds `42`, `123`, and `600` when computationally feasible.
8. Record the actual number of completed epochs.
9. Aggregate the full-precision result files.
10. Report predictive performance together with computational cost.

---

## Interpretation Notes

- No single QTL family is expected to dominate every dataset.
- Strong performance from a QTL model does not by itself establish quantum utility; the frozen backbone and classical baselines must be considered.
- Increasing qubit count or depth can improve one dataset while offering little benefit on another.
- AE-CQTL uses 9 qubits because its 512-dimensional amplitude encoding requires them, not because 9 qubits are part of the general benchmark budget.
- CIFAR-10 results cover selected configurations only.
- Some runs ended before 80 epochs and are labeled accordingly in the paper.
- Cached and non-cached classical runtimes are not directly equivalent.
- Quantum simulation time depends strongly on simulator implementation, circuit width, circuit depth, batch handling, and available hardware.

For architecture-level details, exact gate sequences, observables, argument definitions, and experiment-specific exceptions, inspect the corresponding training script and the accompanying paper.

---

## Paper

This repository accompanies:

> **Towards Fair Benchmarking of Quantum Transfer Learning**

The paper contains the complete methodology, controlled comparison protocol, quantitative results, circuit-depth analysis, resource comparison, and discussion of current QTL limitations.

Please use the final publication metadata when citing this work.

---

## Research Code Notice

This repository contains research code and experimental artifacts. Some paths, resource requests, and Slurm settings reflect the original HPC environment. Review the selected script and launcher before starting a large experiment, and begin with a reduced sample or epoch count when adapting the code to a new system.

