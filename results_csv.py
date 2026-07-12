import json
import csv
import glob

# Folder where your result files are stored
files = glob.glob("/scratch/sr7849/runs_tlqnn*.json")   # change path

rows = []

for f in files:
    with open(f, "r") as file:
        data = json.load(file)

    row = {
        "Train acc(%)": data.get("train_acc_percent"),
        "Train loss": data.get("train_loss"),
        "Test acc(%)": data.get("test_acc_percent"),
        "Test Loss (%)": data.get("test_loss"),
        "Precision": data.get("precision_macro"),
        "F1 Score": data.get("f1_macro"),
        "Recall": data.get("recall_macro"),
        "AUC": data.get("auc_macro_ovr"),
        "Training Time (s)": data.get("training_time_sec"),
        "No. of Classical Parameters": data.get("num_classical_parameters"),
        "No. of Quantum Parameters": data.get("num_quantum_parameters"),
    }

    rows.append(row)

# Save to CSV
with open("results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("CSV created!")