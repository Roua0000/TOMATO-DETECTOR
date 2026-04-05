"""
Evaluation utilities for trained tomato leaf disease models.

Metrics computed:
- loss
- accuracy
- precision (weighted)
- recall (weighted)
- f1-score (weighted)
- confusion matrix
- classification report
"""

import argparse
import json
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    # Package-safe imports (recommended): python -m src.evaluate
    from .data_loader import load_datasets
    from .preprocessing import prepare_dataset
    from .utils import ensure_dir
except ImportError:
    # Script fallback: python src/evaluate.py
    from data_loader import load_datasets
    from preprocessing import prepare_dataset
    from utils import ensure_dir


def infer_model_type(model_path: str) -> str:
    """Infer model type from filename if user does not specify it."""
    lower = model_path.lower()
    if "mobilenet" in lower:
        return "mobilenet"
    return "cnn"


def collect_predictions(
    model: tf.keras.Model, dataset: tf.data.Dataset
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect true labels and predicted labels from a dataset."""
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, labels in dataset:
        probs = model.predict(images, verbose=0)
        preds = np.argmax(probs, axis=1).astype(np.int64)
        true_labels = labels.numpy().astype(np.int64).reshape(-1)

        y_true.extend(true_labels.tolist())
        y_pred.extend(preds.tolist())

    return np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)


def save_confusion_matrix_plot(cm, class_names, model_name: str, output_dir: str) -> str:
    """Plot and save confusion matrix image."""
    ensure_dir(output_dir)
    output_path = Path(output_dir) / f"{model_name}_confusion_matrix.png"

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Count"},
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()

    return str(output_path)


def evaluate_model(
    model: tf.keras.Model,
    test_ds,
    class_names,
    model_name: str,
    output_metrics_dir: str = "results/metrics",
    output_plots_dir: str = "results/plots",
):
    """Evaluate one model and save all evaluation artifacts."""
    ensure_dir(output_metrics_dir)
    ensure_dir(output_plots_dir)

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    y_true, y_pred = collect_predictions(model, test_ds)

    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    report_text = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    cm_plot_path = save_confusion_matrix_plot(cm, class_names, model_name, output_plots_dir)

    metrics = {
        "model_name": model_name,
        "loss": float(test_loss),
        "accuracy": float(test_accuracy),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_plot": cm_plot_path,
    }

    metrics_path = Path(output_metrics_dir) / f"{model_name}_metrics.json"
    report_path = Path(output_metrics_dir) / f"{model_name}_classification_report.txt"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with report_path.open("w", encoding="utf-8") as file:
        file.write(report_text)

    print("\n" + "=" * 70)
    print(f"EVALUATION RESULTS - {model_name.upper()}")
    print("=" * 70)
    print(f"loss:      {test_loss:.4f}")
    print(f"accuracy:  {test_accuracy:.4f}")
    print(f"precision: {precision:.4f}")
    print(f"recall:    {recall:.4f}")
    print(f"f1-score:  {f1:.4f}")
    print("-" * 70)
    print("Classification report:")
    print(report_text)
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved report:  {report_path}")
    print(f"Saved plot:    {cm_plot_path}")

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained tomato leaf disease models")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Dataset root path")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Optional: evaluate one specific model path",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["cnn", "mobilenet"],
        default=None,
        help="Optional: preprocessing type for --model_path",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    ensure_dir("results/metrics")
    ensure_dir("results/plots")

    # Load the same deterministic split used in training scripts.
    train_raw, val_raw, test_raw, class_names = load_datasets(
        data_path=args.data_dir,
        target_size=(224, 224),
        batch_size=args.batch_size,
        validation_split=0.15,
        test_split=0.15,
        seed=args.seed,
    )

    if args.model_path:
        model_path = Path(args.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model_type = args.model_type or infer_model_type(str(model_path))
        test_ds = prepare_dataset(test_raw, model_type=model_type, training=False)

        model = tf.keras.models.load_model(model_path)
        evaluate_model(
            model=model,
            test_ds=test_ds,
            class_names=class_names,
            model_name=model_path.stem,
        )
        return

    # Default behavior: evaluate both standard models if available.
    default_models = [
        (Path("models/cnn_best.h5"), "cnn"),
        (Path("models/mobilenet_best.h5"), "mobilenet"),
    ]

    available = [(path, model_type) for path, model_type in default_models if path.exists()]
    if not available:
        raise FileNotFoundError(
            "No default model checkpoints found. "
            "Expected models/cnn_best.h5 and/or models/mobilenet_best.h5"
        )

    summary = {}
    for model_path, model_type in available:
        print(f"\n[INFO] Evaluating {model_path} ({model_type})")
        test_ds = prepare_dataset(test_raw, model_type=model_type, training=False)
        model = tf.keras.models.load_model(model_path)
        metrics = evaluate_model(
            model=model,
            test_ds=test_ds,
            class_names=class_names,
            model_name=model_path.stem,
        )
        summary[model_path.stem] = metrics

    summary_path = Path("results/metrics") / "evaluation_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"\n[INFO] Evaluation summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
