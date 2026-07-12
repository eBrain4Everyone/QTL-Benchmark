#!/usr/bin/env python3
"""
summarize_tlqnn_results.py

Reads:
    runs/seed_<seed>_depth_<depth>/final_metrics.json

Builds:
    runs/tlqnn_fashionmnist_summary.csv

Columns:
    Paper, Dataset, Method, Classical backbone, Transfer Strategy, Qubits,
    Circuit Depth, Classes, Epochs, Training Mode, Optimizer, Learning Rate,
    Batch size, Input Encoding Mechanism, Train acc(%), Train loss,
    Test acc(%), Test Loss (%), Precision, F1 Score, Recall, AUC,
    Training Time, No. of Classical Paramters, No. of Quantum Paramters
"""

import os
import csv
import json
import argparse

SEEDS = [42, 123, 600]
DEPTHS = [2, 4, 6]

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root_dir",
        type=str,
        default=os.path.join("/scratch", os.environ["USER"], "runs_tlqnn"),
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Optional output CSV path",
    )
    args = parser.parse_args()

    output_csv = args.output_csv or os.path.join(args.root_dir, "tlqnn_fashionmnist_summary.csv")
    rows = []

    for seed in SEEDS:
        for depth in DEPTHS:
            metrics_path = os.path.join(
                args.root_dir,
                f"seed_{seed}_depth_{depth}",
                "final_metrics.json",
            )

            if not os.path.exists(metrics_path):
                print(f"Skipping missing result: {metrics_path}")
                continue

            m = load_json(metrics_path)

            rows.append({
                "Paper": m["paper"],
                "Dataset": m["dataset"],
                "Method": m["method"],
                "Classical backbone": m["classical_backbone"],
                "Transfer Strategy": m["transfer_strategy"],
                "Qubits": m["qubits"],
                "Circuit Depth": m["circuit_depth"],
                "Classes": m["classes"],
                "Epochs": m["epochs"],
                "Training Mode": m["training_mode"],
                "Optimizer": m["optimizer"],
                "Learning Rate": m["learning_rate"],
                "Batch size": m["batch_size"],
                "Input Encoding Mechanism": m["input_encoding_mechanism"],
                "Train acc(%)": m["train_acc_percent"],
                "Train loss": m["train_loss"],
                "Test acc(%)": m["test_acc_percent"],
                "Test Loss (%)": m["test_loss"],
                "Precision": m["precision_macro"],
                "F1 Score": m["f1_macro"],
                "Recall": m["recall_macro"],
                "AUC": m["auc_macro_ovr"],
                "Training Time": m["training_time_sec"],
                "No. of Classical Paramters": m["num_classical_parameters"],
                "No. of Quantum Paramters": m["num_quantum_parameters"],
                "Seed": m["seed"],
            })

    rows.sort(key=lambda r: (r["Seed"], r["Circuit Depth"]))

    if not rows:
        raise FileNotFoundError("No final_metrics.json files found. Run training first.")

    fieldnames = [
        "Paper",
        "Dataset",
        "Method",
        "Classical backbone",
        "Transfer Strategy",
        "Qubits",
        "Circuit Depth",
        "Classes",
        "Epochs",
        "Training Mode",
        "Optimizer",
        "Learning Rate",
        "Batch size",
        "Input Encoding Mechanism",
        "Train acc(%)",
        "Train loss",
        "Test acc(%)",
        "Test Loss (%)",
        "Precision",
        "F1 Score",
        "Recall",
        "AUC",
        "Training Time",
        "No. of Classical Paramters",
        "No. of Quantum Paramters",
        "Seed",
    ]

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved summary CSV to: {output_csv}")

if __name__ == "__main__":
    main()