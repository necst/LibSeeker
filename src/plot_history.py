from json import load
from pathlib import Path

import sys
import matplotlib.pyplot as plt


PREFIX = "struct2vec/10_fold_175/"

def plot_history(history, save_path):
    """
    Plot training history.
    :param history: Dictionary containing training history.
    :param save_path: Path to save the plot.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))  # 2x2 grid of subplots
    axes = axes.flatten()  # Flatten for easier indexing

    for i, (key, values) in enumerate(history.items()):
        axes[i].plot(range(1, len(values) + 1), values, linestyle='-', label=key)
        axes[i].set_title(key)
        axes[i].set_xlabel("Epoch")
        axes[i].set_ylabel("Value")
        axes[i].legend()
        axes[i].grid(True)

    # Adjust layout and show plot
    plt.tight_layout()
    # Save the plot
    plt.savefig(save_path, dpi=400, bbox_inches='tight')


datas = []
i = 1
history = Path(sys.argv[1])
if history.is_file():
    files = [history]
elif history.is_dir():
    files = list(history.glob("*.json"))

for file in files:
    if file.is_file() and file.name.endswith('.json'):
        with open(file, 'r') as f:
            data = load(f)
            datas.append(data)
            plot_history({k: v for k, v in data.items() if k != "epoches"}, sys.argv[2])
            i += 1
