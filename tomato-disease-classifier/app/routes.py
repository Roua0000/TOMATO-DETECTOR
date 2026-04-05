from flask import Blueprint, render_template, request, redirect, url_for, current_app
from pathlib import Path
from PIL import Image
import numpy as np
import tensorflow as tf
import uuid

main = Blueprint("main", __name__)
UPLOAD_FOLDER = Path("app/static/uploads")
ALLOWED = {".jpg", ".jpeg", ".png", ".webp"}
UNCERTAIN_THRESHOLD = 60.0

LABELS = {
    "Healthy": ("\u2713", "healthy", "Feuille saine. Continuez les bonnes pratiques."),
    "Early_Blight": ("\u26a0", "warning", "Mildiou precoce detecte. Traitez rapidement."),
    "Late_Blight": ("\u2717", "alert", "Mildiou tardif detecte. Agissez immediatement."),
}
CLASS_NAMES = ["Healthy", "Early_Blight", "Late_Blight"]


@main.route("/")
def index():
    return render_template("index.html")


@main.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if not file or Path(file.filename).suffix.lower() not in ALLOWED:
        return redirect(url_for("main.index"))

    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}{Path(file.filename).suffix.lower()}"
    filepath = UPLOAD_FOLDER / filename
    file.save(filepath)

    model = current_app.config["MODEL"]
    model_type = current_app.config.get("MODEL_TYPE", "mobilenet")

    image = Image.open(filepath).convert("RGB").resize((224, 224))
    array = np.array(image, dtype=np.float32)

    if model_type == "cnn":
        array = array / 255.0
    else:
        array = tf.keras.applications.mobilenet_v2.preprocess_input(array)

    array = np.expand_dims(array, axis=0)
    probs = model.predict(array, verbose=0)[0]

    idx = int(np.argmax(probs))
    confidence = float(probs[idx]) * 100
    predicted_class = CLASS_NAMES[idx]
    predicted_label = predicted_class.replace("_", " ")

    is_uncertain = confidence < UNCERTAIN_THRESHOLD
    if is_uncertain:
        predicted_class = "Uncertain"
        predicted_label = "Incertain"
        icon, tone, message = "?", "neutral", "Image peu claire. Reessayez avec une meilleure photo."
    else:
        icon, tone, message = LABELS[predicted_class]

    probabilities = [
        {"label": CLASS_NAMES[i], "name": CLASS_NAMES[i], "value": float(probs[i]) * 100}
        for i in range(len(CLASS_NAMES))
    ]

    return render_template(
        "result.html",
        filename=filename,
        predicted_class=predicted_class,
        predicted_label=predicted_label,
        confidence=confidence,
        icon=icon,
        tone=tone,
        message=message,
        probabilities=probabilities,
        is_uncertain=is_uncertain,
    )
