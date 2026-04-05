"""
Training script for tomato leaf disease classification.

Workflow followed in this script:
1) Load dataset
2) Train simple CNN baseline
3) Train MobileNetV2 transfer learning model
4) Compare results
5) Save models and training artifacts
"""

import argparse
import json
from pathlib import Path

import tensorflow as tf

try:
    # Package-safe imports (recommended): python -m src.train
    from .data_loader import load_datasets, print_dataset_info
    from .models import build_cnn_model, build_mobilenet_model, enable_fine_tuning
    from .preprocessing import create_augmentation, prepare_dataset
    from .utils import ensure_dir, plot_training_curves, save_history_json
except ImportError:
    # Script fallback: python src/train.py
    from data_loader import load_datasets, print_dataset_info
    from models import build_cnn_model, build_mobilenet_model, enable_fine_tuning
    from preprocessing import create_augmentation, prepare_dataset
    from utils import ensure_dir, plot_training_curves, save_history_json


def create_callbacks(model_name: str, models_dir: str = "models", patience: int = 5):
    """Create standard callbacks for beginner-friendly training."""
    checkpoint_path = Path(models_dir) / f"{model_name}_best.h5"

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=patience,
        restore_best_weights=True,
        verbose=1,
    )

    return [checkpoint, early_stopping], str(checkpoint_path)


def _merge_histories(base_history, extra_history):
    """Merge two Keras History objects into one dict-like history."""
    merged = {key: list(values) for key, values in base_history.history.items()}
    for key, values in extra_history.history.items():
        merged.setdefault(key, [])
        merged[key].extend(values)
    base_history.history = merged
    return base_history


def train_one_model(
    model,
    model_name: str,
    train_ds,
    val_ds,
    test_ds,
    epochs: int,
    models_dir: str = "models",
    results_dir: str = "results",
    fine_tune: bool = False,
    fine_tune_epochs: int = 5,
    fine_tune_unfreeze_layers: int = 20,
    fine_tune_learning_rate: float = 1e-5,
):
    """Train one model, evaluate on test set, and save artifacts."""
    callbacks, best_model_path = create_callbacks(model_name=model_name, models_dir=models_dir)

    print("\n" + "=" * 70)
    print(f"TRAINING {model_name.upper()}")
    print("=" * 70)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    fine_tuned = False
    if fine_tune and model_name == "mobilenet":
        print("\n[STEP 4.1] Enabling MobileNetV2 fine-tuning...")
        model = enable_fine_tuning(
            model,
            unfreeze_layers=fine_tune_unfreeze_layers,
            learning_rate=fine_tune_learning_rate,
        )
        fine_tune_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
            verbose=1,
        )
        history = _merge_histories(history, fine_tune_history)
        fine_tuned = True

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)

    # Save final model (last epoch) in addition to best checkpoint.
    final_model_path = Path(models_dir) / f"{model_name}_final.h5"
    model.save(final_model_path)

    # Save training artifacts.
    curves_path = plot_training_curves(history, model_name=model_name, output_dir=f"{results_dir}/plots")
    history_path = save_history_json(history, model_name=model_name, output_dir=f"{results_dir}/metrics")

    print(f"[INFO] {model_name} test loss: {test_loss:.4f}")
    print(f"[INFO] {model_name} test accuracy: {test_accuracy:.4f}")
    print(f"[INFO] Best checkpoint: {best_model_path}")
    print(f"[INFO] Final model: {final_model_path}")
    print(f"[INFO] Training curves: {curves_path}")
    print(f"[INFO] History JSON: {history_path}")

    return {
        "model_name": model_name,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "best_model_path": best_model_path,
        "final_model_path": str(final_model_path),
        "history_path": history_path,
        "curves_path": curves_path,
        "fine_tuned": fine_tuned,
        "fine_tune_epochs": fine_tune_epochs if fine_tuned else 0,
    }


def parse_args():
    """Parse CLI arguments for flexible local training."""
    parser = argparse.ArgumentParser(description="Train tomato leaf disease models (CNN + MobileNetV2)")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Path to dataset root")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--cnn_epochs", type=int, default=20, help="Epochs for CNN")
    parser.add_argument("--mobilenet_epochs", type=int, default=15, help="Epochs for MobileNetV2")
    parser.add_argument("--mobilenet_alpha", type=float, default=1.0, help="MobileNetV2 width multiplier")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits")
    parser.add_argument("--fine_tune", action="store_true", help="Enable MobileNetV2 fine-tuning after base training")
    parser.add_argument(
        "--models",
        type=str,
        choices=["cnn", "mobilenet", "both"],
        default="both",
        help="Which model(s) to train",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Create output folders.
    ensure_dir("models")
    ensure_dir("results/plots")
    ensure_dir("results/metrics")

    print("\n" + "=" * 70)
    print("TOMATO LEAF DISEASE CLASSIFICATION - TRAINING")
    print("=" * 70)

    # ---------------------------------------------------------------------
    # STEP 1: Load dataset
    # ---------------------------------------------------------------------
    print("\n[STEP 1] Checking dataset structure...")
    print_dataset_info(args.data_dir)

    print("[STEP 1] Loading train/validation/test datasets...")
    train_raw, val_raw, test_raw, class_names = load_datasets(
        data_path=args.data_dir,
        target_size=(224, 224),
        batch_size=args.batch_size,
        validation_split=0.15,
        test_split=0.15,
        seed=args.seed,
    )
    print(f"[INFO] Class names: {class_names}")

    augmentation = create_augmentation()
    trained_results = {}

    if args.models in {"cnn", "both"}:
        # -----------------------------------------------------------------
        # STEP 3: Train simple CNN baseline
        # -----------------------------------------------------------------
        print("\n[STEP 3] Training simple CNN baseline...")
        train_cnn = prepare_dataset(train_raw, model_type="cnn", augmentation=augmentation, training=True)
        val_cnn = prepare_dataset(val_raw, model_type="cnn", training=False)
        test_cnn = prepare_dataset(test_raw, model_type="cnn", training=False)

        cnn_model = build_cnn_model(input_shape=(224, 224, 3), num_classes=len(class_names))
        trained_results["cnn"] = train_one_model(
            model=cnn_model,
            model_name="cnn",
            train_ds=train_cnn,
            val_ds=val_cnn,
            test_ds=test_cnn,
            epochs=args.cnn_epochs,
        )

    if args.models in {"mobilenet", "both"}:
        # -----------------------------------------------------------------
        # STEP 4: Train MobileNetV2 transfer learning model
        # -----------------------------------------------------------------
        print("\n[STEP 4] Training MobileNetV2 transfer learning model...")
        train_mobilenet = prepare_dataset(
            train_raw,
            model_type="mobilenet",
            augmentation=augmentation,
            training=True,
        )
        val_mobilenet = prepare_dataset(val_raw, model_type="mobilenet", training=False)
        test_mobilenet = prepare_dataset(test_raw, model_type="mobilenet", training=False)

        mobilenet_model = build_mobilenet_model(
            input_shape=(224, 224, 3),
            num_classes=len(class_names),
            alpha=args.mobilenet_alpha,
        )
        trained_results["mobilenet"] = train_one_model(
            model=mobilenet_model,
            model_name="mobilenet",
            train_ds=train_mobilenet,
            val_ds=val_mobilenet,
            test_ds=test_mobilenet,
            epochs=args.mobilenet_epochs,
            fine_tune=args.fine_tune,
            fine_tune_epochs=5,
            fine_tune_unfreeze_layers=20,
            fine_tune_learning_rate=1e-5,
        )

    # ---------------------------------------------------------------------
    # STEP 5: Compare results (when both are trained)
    # ---------------------------------------------------------------------
    if len(trained_results) == 2:
        cnn_results = trained_results["cnn"]
        mobilenet_results = trained_results["mobilenet"]

        print("\n" + "=" * 70)
        print("STEP 5 - MODEL COMPARISON")
        print("=" * 70)
        print(
            f"CNN        -> test_loss: {cnn_results['test_loss']:.4f}, "
            f"test_accuracy: {cnn_results['test_accuracy']:.4f}"
        )
        print(
            "MobileNetV2-> "
            f"test_loss: {mobilenet_results['test_loss']:.4f}, "
            f"test_accuracy: {mobilenet_results['test_accuracy']:.4f}"
        )

        if mobilenet_results["test_accuracy"] >= cnn_results["test_accuracy"]:
            best_model = "mobilenet"
            best_model_path = mobilenet_results["best_model_path"]
        else:
            best_model = "cnn"
            best_model_path = cnn_results["best_model_path"]
    elif len(trained_results) == 1:
        best_model = next(iter(trained_results))
        best_model_path = trained_results[best_model]["best_model_path"]

        print("\n" + "=" * 70)
        print("STEP 5 - MODEL COMPARISON")
        print("=" * 70)
        print("[INFO] Only one model was selected for training, comparison skipped.")
    else:
        raise RuntimeError("No model was trained. Use --models cnn, mobilenet, or both.")

    # ---------------------------------------------------------------------
    # STEP 6: Save best model info
    # ---------------------------------------------------------------------
    summary = {
        "class_names": class_names,
        "trained_models": list(trained_results.keys()),
        "cnn": trained_results.get("cnn"),
        "mobilenet": trained_results.get("mobilenet"),
        "best_model": best_model,
        "best_model_path": best_model_path,
    }

    summary_path = Path("results/metrics") / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n[STEP 6] Best model saved in summary file")
    print(f"[INFO] Best model: {best_model}")
    print(f"[INFO] Best checkpoint path: {best_model_path}")
    print(f"[INFO] Summary path: {summary_path}")

    print("\n[STEP 7] Use predict.py to test on a new image")
    print("Example:")
    print("python -m src.predict --model models/mobilenet_best.h5 --image path/to/new_leaf.jpg")


if __name__ == "__main__":
    main()
