# Tomato Leaf Disease Classifier

Deep learning project that recognises tomato leaf diseases from a photo and classifies it into **3 classes**: `Healthy`, `Early_Blight` and `Late_Blight`.

## What it does

- Prepares and preprocesses a leaf image dataset
- Trains a **CNN baseline** and a **MobileNetV2 transfer-learning model** (TensorFlow / Keras, trained in Google Colab)
- Compares both models (accuracy, precision, recall, F1-score, confusion matrix) and keeps the best one
- Serves predictions through a small **Flask web app**: upload a leaf photo, get the predicted disease

## Tech stack

Python · TensorFlow / Keras · MobileNetV2 · NumPy · Matplotlib · Flask · Google Colab

## Project structure

```
tomato-disease-classifier/
├── app/            # Flask web app (routes, templates, static files)
├── src/            # data loading, preprocessing, models, training, evaluation, prediction
├── notebooks/      # Colab training notebook
├── models/         # saved models (CNN, MobileNetV2)
├── results/        # training history and plots
└── run.py          # starts the web app
```

Full documentation (setup, training and prediction steps): [`tomato-disease-classifier/README.md`](tomato-disease-classifier/README.md)

---
**Author:** Roua Khmakhem · [GitHub](https://github.com/Roua0000)
