"""
Small helper utilities for plotting and saving training outputs.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt


def ensure_dir(path: str) -> None:
    """Create directory if it does not exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def save_history_json(history, model_name: str, output_dir: str = "results/metrics") -> str:
    """Save Keras History object into JSON file."""
    ensure_dir(output_dir)
    output_path = Path(output_dir) / f"{model_name}_history.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(history.history, file, indent=2)

    return str(output_path)


def plot_training_curves(history, model_name: str, output_dir: str = "results/plots") -> str:
    """Plot accuracy and loss curves and save figure."""
    ensure_dir(output_dir)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy plot
    axes[0].plot(history.history.get("accuracy", []), label="train", linewidth=2)
    axes[0].plot(history.history.get("val_accuracy", []), label="val", linewidth=2)
    axes[0].set_title(f"{model_name.upper()} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Loss plot
    axes[1].plot(history.history.get("loss", []), label="train", linewidth=2)
    axes[1].plot(history.history.get("val_loss", []), label="val", linewidth=2)
    axes[1].set_title(f"{model_name.upper()} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()

    output_path = Path(output_dir) / f"{model_name}_training_curves.png"
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def visualize_dataset_batch(dataset, class_names, max_images: int = 9):
    """Display a few images from a dataset batch (for quick sanity checks)."""
    import numpy as np

    for images, labels in dataset.take(1):
        images = images.numpy()
        labels = labels.numpy()

        n = min(max_images, len(images))
        cols = 3
        rows = int(np.ceil(n / cols))

        fig, axes = plt.subplots(rows, cols, figsize=(10, 3 * rows))
        axes = np.array(axes).reshape(-1)

        for i in range(n):
            img = images[i]
            # If image is normalized to [0,1], convert for display.
            if img.max() <= 1.0:
                img = img * 255.0
            axes[i].imshow(img.astype("uint8"))
            axes[i].set_title(class_names[int(labels[i])])
            axes[i].axis("off")

        for i in range(n, len(axes)):
            axes[i].axis("off")

        fig.tight_layout()
        return fig

    return None
