import json
from pathlib import Path

import tensorflow as tf
from flask import Flask


def create_app():
    app = Flask(__name__)

    summary_path = Path("results/metrics/training_summary.json")
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        model_type = summary["best_model"]
        model_path = summary["best_model_path"]
    else:
        model_type = "mobilenet"
        model_path = "models/mobilenet_best.h5"

    app.config["MODEL"] = tf.keras.models.load_model(model_path)
    app.config["MODEL_TYPE"] = model_type

    from .routes import main

    app.register_blueprint(main)

    return app
