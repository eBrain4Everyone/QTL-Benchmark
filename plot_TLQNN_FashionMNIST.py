import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# --- 1. Gather Data (Replace with your actual data) ---
# Data for different model architectures and datasets
# e.g., points = [
#     {"model": "AE-CQTL d=2", "params": 81,  "time": 2600.0,  "acc": 65.30, "dataset": "F-MNIST"},
#     {"model": "AE-CQTL d=4", "params": 135, "time": 35491.2, "acc": 71.78, "dataset": "F-MNIST"},
#     {"model": "AE-CQTL d=6", "params": 189, "time": 50006.1, "acc": 74.98, "dataset": "F-MNIST"},
#     {"model": "DQN-QTL",      "params": 36,  "time": 148378.1,"acc": 88.22, "dataset": "F-MNIST"},
#     {"model": "PVCQTL (Mod) 4q","params": "TBD", "time": 352485.6,"acc": 87.35,"dataset": "F-MNIST"},
# ]

# Conceptualized placeholder lists for demonstration:
params = [81, 135, 189, 36, 16]         # X-axis (Complexity)
train_times = [2.6, 35.5, 50.0, 148.4, 352.5] # Y-axis (Efficiency, say in 1000s of seconds)
accuracies = [65.30, 71.78, 74.98, 88.22, 87.35] # Z-axis (Performance)

# Define groupings for color/shape
group_ids = [0, 0, 0, 1, 2] # 0=AE-CQTL, 1=DQN, 2=PVCQTL
colors = ['blue', 'blue', 'blue', 'red', 'green']
labels = ['AE-CQTL d=2', 'AE-CQTL d=4', 'AE-CQTL d=6', 'DQN-QTL', 'PVCQTL']

# --- 2. Create Plot ---
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# --- 3. Add Scatter Points ---
for i in range(len(params)):
    ax.scatter(params[i], train_times[i], accuracies[i], 
               c=colors[i], label=labels[i], s=100, alpha=0.8)

# --- 4. Customize Axes and Labels ---
# Reverse Complexity and Time axes to make "best" results (low/low) near front
ax.set_xlim(ax.get_xlim()[::-1])
ax.set_ylim(ax.get_ylim()[::-1])

ax.set_xlabel('Quantum Parameters (Complexity)')
ax.set_ylabel('Training Time (s $\\times$ 1000) (Efficiency)')
ax.set_zlabel('Test Accuracy (%)')

ax.set_title('TLQNN Framework 3D Complexity-Efficiency-Performance Space')

# Add depth and data reference lines
ax.grid(True, linestyle='--', alpha=0.5)

# Optional: Add data labels to specific points for clarity
for i in [2, 3]: # Label peaks for AE and DQN
    ax.text(params[i], train_times[i], accuracies[i], labels[i], size=8, zorder=1, color='black')

plt.legend(loc='best', fontsize='small')
plt.show()