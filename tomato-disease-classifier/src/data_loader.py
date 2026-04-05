"""
Data loading utilities for tomato leaf disease classification.

This module expects exactly three class folders inside the dataset directory:
- Healthy
- Early_Blight
- Late_Blight

It provides reproducible train/validation/test splits and returns TensorFlow datasets.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf

# Keep a fixed class order everywhere in the project.
EXPECTED_CLASSES = ["Healthy", "Early_Blight", "Late_Blight"]
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images_in_class(class_dir: Path) -> List[Path]:
    """Return sorted image files for one class folder."""
    return sorted(
        [
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        ]
    )


def _validate_expected_class_folders(data_dir: Path) -> None:
    """Ensure expected class folders exist and are not empty."""
    for class_name in EXPECTED_CLASSES:
        class_dir = data_dir / class_name
        if not class_dir.exists() or not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing class folder: {class_dir}. "
                f"Expected folders: {EXPECTED_CLASSES}"
            )
        if not _list_images_in_class(class_dir):
            raise ValueError(f"No images found in class folder: {class_dir}")


def _create_directory_dataset(
    data_dir: Path,
    target_size: Tuple[int, int],
    batch_size: int,
    seed: int,
    shuffle: bool,
    validation_split: float | None = None,
    subset: str | None = None,
) -> tf.data.Dataset:
    """Create a dataset from local class folders with TensorFlow utility."""
    return tf.keras.utils.image_dataset_from_directory(
        directory=str(data_dir),
        labels="inferred",
        label_mode="int",
        class_names=EXPECTED_CLASSES,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=target_size,
        shuffle=shuffle,
        seed=seed,
        validation_split=validation_split,
        subset=subset,
        interpolation="bilinear",
    )


def _build_dataset_from_arrays(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    seed: int,
    training: bool,
) -> tf.data.Dataset:
    """Build a tf.data dataset from in-memory image and label arrays."""
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(buffer_size=len(images), seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _fallback_split_without_stratify(
    image_paths: np.ndarray,
    labels: np.ndarray,
    validation_split: float,
    test_split: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset without stratification for very small datasets.

    This keeps the pipeline runnable for smoke tests (for example 1 image/class).
    """
    total_samples = len(image_paths)
    if total_samples < 3:
        raise ValueError(
            "Dataset too small: need at least 3 images total to create train/validation/test splits."
        )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(total_samples)
    shuffled_paths = image_paths[indices]
    shuffled_labels = labels[indices]

    val_count = max(1, int(round(total_samples * validation_split)))
    test_count = max(1, int(round(total_samples * test_split)))
    train_count = total_samples - val_count - test_count

    # Guarantee at least one training sample.
    while train_count < 1 and (val_count > 1 or test_count > 1):
        if val_count >= test_count and val_count > 1:
            val_count -= 1
        elif test_count > 1:
            test_count -= 1
        train_count = total_samples - val_count - test_count

    if train_count < 1:
        raise ValueError(
            "Dataset too small to create non-empty train/validation/test splits. Add more images."
        )

    train_end = train_count
    val_end = train_count + val_count

    train_paths = shuffled_paths[:train_end]
    train_labels = shuffled_labels[:train_end]
    val_paths = shuffled_paths[train_end:val_end]
    val_labels = shuffled_labels[train_end:val_end]
    test_paths = shuffled_paths[val_end:]
    test_labels = shuffled_labels[val_end:]

    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


def _count_dataset_samples(dataset: tf.data.Dataset) -> int:
    """Return exact number of samples in a dataset."""
    count = 0
    for _, labels in dataset:
        count += int(labels.shape[0])
    return count


def load_datasets(
    data_path: str,
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    validation_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
):
    """
    Load dataset and create train/validation/test TensorFlow datasets.

    Returns:
        train_ds, val_ds, test_ds, class_names
    """
    if validation_split <= 0 or test_split <= 0:
        raise ValueError("validation_split and test_split must be > 0")
    if validation_split + test_split >= 1.0:
        raise ValueError("validation_split + test_split must be < 1.0")

    data_dir = Path(data_path)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset path not found: {data_path}")

    _validate_expected_class_folders(data_dir)

    temp_ratio = validation_split + test_split
    relative_test_ratio = test_split / temp_ratio

    try:
        train_ds = _create_directory_dataset(
            data_dir=data_dir,
            target_size=target_size,
            batch_size=batch_size,
            seed=seed,
            shuffle=True,
            validation_split=temp_ratio,
            subset="training",
        )

        temp_ds = _create_directory_dataset(
            data_dir=data_dir,
            target_size=target_size,
            batch_size=batch_size,
            seed=seed,
            shuffle=False,
            validation_split=temp_ratio,
            subset="validation",
        )

        temp_unbatched = temp_ds.unbatch()
        temp_count = int(tf.data.experimental.cardinality(temp_unbatched).numpy())
        if temp_count < 2:
            raise ValueError(
                "Dataset split too small after first split. "
                "Need at least 2 images in validation+test partition."
            )

        test_count = max(1, int(round(temp_count * relative_test_ratio)))
        val_count = temp_count - test_count
        if val_count < 1:
            raise ValueError("Validation split has zero samples. Increase dataset size.")

        val_ds = temp_unbatched.take(val_count).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        test_ds = temp_unbatched.skip(val_count).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    except ValueError as split_error:
        print("[WARN] Default directory split is not possible with current dataset size.")
        print(f"[WARN] Falling back to non-stratified split. Details: {split_error}")

        full_ds = _create_directory_dataset(
            data_dir=data_dir,
            target_size=target_size,
            batch_size=1,
            seed=seed,
            shuffle=True,
        )

        images: List[np.ndarray] = []
        labels: List[int] = []
        for batch_images, batch_labels in full_ds:
            images.append(batch_images[0].numpy())
            labels.append(int(batch_labels.numpy()[0]))

        image_array = np.stack(images).astype(np.float32)
        label_array = np.asarray(labels, dtype=np.int64)

        train_images, val_images, test_images, train_labels, val_labels, test_labels = (
            _fallback_split_without_stratify(
                image_paths=image_array,
                labels=label_array,
                validation_split=validation_split,
                test_split=test_split,
                seed=seed,
            )
        )

        train_ds = _build_dataset_from_arrays(train_images, train_labels, batch_size, seed, training=True)
        val_ds = _build_dataset_from_arrays(val_images, val_labels, batch_size, seed, training=False)
        test_ds = _build_dataset_from_arrays(test_images, test_labels, batch_size, seed, training=False)

    print("[INFO] Dataset loaded successfully")
    print(f"[INFO] Classes: {EXPECTED_CLASSES}")
    print(f"[INFO] Train images: {_count_dataset_samples(train_ds)}")
    print(f"[INFO] Validation images: {_count_dataset_samples(val_ds)}")
    print(f"[INFO] Test images: {_count_dataset_samples(test_ds)}")

    return train_ds, val_ds, test_ds, EXPECTED_CLASSES.copy()


def load_dataset(*args, **kwargs):
    """Backward-compatible alias for load_datasets()."""
    return load_datasets(*args, **kwargs)


def count_images(data_path: str) -> Dict[str, int]:
    """Count how many images exist in each class folder."""
    data_dir = Path(data_path)
    counts: Dict[str, int] = {}

    for class_name in EXPECTED_CLASSES:
        class_dir = data_dir / class_name
        if not class_dir.exists() or not class_dir.is_dir():
            counts[class_name] = 0
            continue

        counts[class_name] = len(_list_images_in_class(class_dir))

    return counts


def print_dataset_info(data_path: str) -> None:
    """Print a small dataset summary for quick checks."""
    counts = count_images(data_path)
    total_images = sum(counts.values())

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Dataset path: {data_path}")

    if total_images == 0:
        print("No images found. Check folder names and file extensions.")
        print(f"Expected class folders: {EXPECTED_CLASSES}")
        print("=" * 60 + "\n")
        return

    for class_name in EXPECTED_CLASSES:
        class_count = counts.get(class_name, 0)
        percentage = (class_count / total_images) * 100
        print(f"{class_name:<15} -> {class_count:>5} images ({percentage:>6.2f}%)")

    print(f"Total images     -> {total_images:>5}")
    print("=" * 60 + "\n")
