"""
Predict tomato leaf class from one image using a trained model.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

try:
    # Package-safe imports (recommended): python -m src.predict
    from .data_loader import EXPECTED_CLASSES
    from .preprocessing import load_raw_image, preprocess_single_image
except ImportError:
    # Script fallback: python src/predict.py
    from data_loader import EXPECTED_CLASSES
    from preprocessing import load_raw_image, preprocess_single_image


def infer_model_type(model_path: str) -> str:
    """Infer model type from filename if not given by user."""
    lower = model_path.lower()
    if "mobilenet" in lower:
        return "mobilenet"
    return "cnn"


def predict_image(model, image_path: str, model_type: str, class_names=None):
    """Run inference on one image and return class probabilities."""
    if class_names is None:
        class_names = EXPECTED_CLASSES

    input_array = preprocess_single_image(image_path=image_path, model_type=model_type, target_size=(224, 224))
    probabilities = model.predict(input_array, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])

    return predicted_class, confidence, probabilities


def print_prediction(predicted_class: str, confidence: float, class_names, probabilities):
    """Print prediction result in a readable table."""
    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence:      {confidence * 100:.2f}%")
    print("\nClass probabilities:")

    for class_name, prob in zip(class_names, probabilities):
        print(f"- {class_name:<12}: {prob * 100:6.2f}%")

    print("=" * 60 + "\n")


def plot_prediction(image_path: str, class_names, probabilities, predicted_class: str):
    """Visualize input image and class probability bars."""
    image = load_raw_image(image_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].imshow(image)
    axes[0].set_title("Input image")
    axes[0].axis("off")

    colors = ["tab:green" if name == predicted_class else "tab:blue" for name in class_names]
    axes[1].barh(class_names, probabilities, color=colors)
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Probability")
    axes[1].set_title("Prediction probabilities")

    for i, prob in enumerate(probabilities):
        axes[1].text(prob + 0.01, i, f"{prob * 100:.1f}%", va="center")

    fig.tight_layout()
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(description="Predict tomato leaf disease from one image")
    parser.add_argument("--model", "-m", type=str, required=True, help="Path to trained model (.h5)")
    parser.add_argument("--image", "-i", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["cnn", "mobilenet"],
        default=None,
        help="Optional preprocessing type (auto-detected if omitted)",
    )
    parser.add_argument("--show", action="store_true", help="Show matplotlib visualization")
    return parser.parse_args()


def main():
    args = parse_args()

    model_path = Path(args.model)
    image_path = Path(args.image)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model_type = args.model_type or infer_model_type(str(model_path))
    print(f"[INFO] Using model type: {model_type}")

    model = tf.keras.models.load_model(model_path)
    class_names = EXPECTED_CLASSES

    predicted_class, confidence, probabilities = predict_image(
        model=model,
        image_path=str(image_path),
        model_type=model_type,
        class_names=class_names,
    )

    print_prediction(predicted_class, confidence, class_names, probabilities)

    if args.show:
        plot_prediction(str(image_path), class_names, probabilities, predicted_class)


if __name__ == "__main__":
    main()
