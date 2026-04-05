"""
Helper entrypoint for training in Google Colab only.

This script is designed to run inside Colab and automate:
1) optional Google Drive mount
2) optional requirements installation
3) training via src.train

Example:
    python -m src.colab_train --mount_drive \
        --project_dir "/content/drive/MyDrive/tomato-disease-classifier"
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def parse_args():
    """Parse CLI arguments for Colab workflow."""
    parser = argparse.ArgumentParser(description="Train models in Colab and save artifacts to Drive")
    parser.add_argument(
        "--project_dir",
        type=str,
        default="/content/drive/MyDrive/tomato-disease-classifier",
        help="Project root inside Colab/Drive",
    )
    parser.add_argument(
        "--mount_drive",
        action="store_true",
        help="Mount Google Drive at /content/drive before training",
    )
    parser.add_argument(
        "--skip_requirements",
        action="store_true",
        help="Skip pip install -r requirements.txt",
    )
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Dataset directory relative to project_dir")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--cnn_epochs", type=int, default=20, help="CNN epochs")
    parser.add_argument("--mobilenet_epochs", type=int, default=15, help="MobileNetV2 epochs")
    parser.add_argument("--mobilenet_alpha", type=float, default=1.0, help="MobileNetV2 width multiplier")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--fine_tune",
        action="store_true",
        help="Enable MobileNetV2 fine-tuning after base training",
    )
    parser.add_argument(
        "--models",
        type=str,
        choices=["cnn", "mobilenet", "both"],
        default="both",
        help="Which model(s) to train in Colab",
    )
    return parser.parse_args()


def _mount_drive_if_requested(mount_drive: bool):
    """Mount Google Drive in Colab when requested."""
    if not mount_drive:
        return

    try:
        from google.colab import drive  # type: ignore
    except ImportError as error:
        raise RuntimeError(
            "--mount_drive was used, but google.colab is unavailable. Run this inside Google Colab."
        ) from error

    drive.mount("/content/drive")


def _run_command(command, cwd: Path):
    """Run a command and stream output."""
    print(f"[INFO] Running: {' '.join(command)}")
    subprocess.check_call(command, cwd=str(cwd))


def main():
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        from google.colab import userdata  # type: ignore

        os.environ.setdefault("HF_TOKEN", userdata.get("HF_TOKEN"))
    except Exception:
        pass

    args = parse_args()

    _mount_drive_if_requested(args.mount_drive)

    project_dir = Path(args.project_dir)
    if not project_dir.exists():
        raise FileNotFoundError(f"Project directory not found: {project_dir}")

    requirements_path = project_dir / "requirements.txt"
    if not args.skip_requirements:
        if not requirements_path.exists():
            raise FileNotFoundError(f"requirements.txt not found: {requirements_path}")
        _run_command([sys.executable, "-m", "pip", "install", "-r", str(requirements_path)], cwd=project_dir)

    train_command = [
        sys.executable,
        "-m",
        "src.train",
        "--data_dir",
        args.data_dir,
        "--batch_size",
        str(args.batch_size),
        "--cnn_epochs",
        str(args.cnn_epochs),
        "--mobilenet_epochs",
        str(args.mobilenet_epochs),
        "--mobilenet_alpha",
        str(args.mobilenet_alpha),
        "--seed",
        str(args.seed),
        "--models",
        args.models,
    ]
    if args.fine_tune:
        train_command.append("--fine_tune")
    _run_command(train_command, cwd=project_dir)

    print("\n[INFO] Colab training finished.")
    print("[INFO] Expected outputs:")
    if args.models in {"cnn", "both"}:
        print(f"- {project_dir / 'models' / 'cnn_best.h5'}")
    if args.models in {"mobilenet", "both"}:
        print(f"- {project_dir / 'models' / 'mobilenet_best.h5'}")
    print("\n[INFO] Next step in VS Code:")
    print("python -m src.predict --model models/mobilenet_best.h5 --image path/to/leaf.jpg")


if __name__ == "__main__":
    main()
