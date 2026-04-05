# Tomato Leaf Disease Classification (3 Classes)

Beginner-friendly deep learning project using TensorFlow/Keras.

## 1) Project Goal
Build an image classifier that predicts one of exactly three classes from a tomato leaf image:
- `Healthy`
- `Early_Blight`
- `Late_Blight`

This project is designed for a 1-month individual student project and follows a clear academic workflow:
1. Prepare dataset
2. Train in Google Colab
3. Train CNN baseline
4. Train MobileNetV2 transfer learning model
5. Compare both models
6. Save best model
7. Predict on new image

## 2) Project Structure

```text
plant-disease-project/
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- notebooks/
|   |-- training_colab.ipynb
|
|-- src/
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- model_cnn.py
|   |-- model_mobilenet.py
|   |-- train.py
|   |-- colab_train.py
|   |-- evaluate.py
|   |-- predict.py
|   |-- utils.py
|
|-- models/
|-- results/
|   |-- plots/
|   |-- metrics/
|
|-- requirements.txt
|-- run_local_predict.ps1
|-- README.md
```

Notes:
- `utils.py` is a small helper module for plotting and saving training history.
- Keep only the three class folders in your dataset.

## 3) Dataset Organization

Expected class folders:

```text
dataset/
|-- Healthy/
|-- Early_Blight/
|-- Late_Blight/
```

### Where to place dataset locally (VS Code)
Copy the three class folders into:

```text
data/raw/
|-- Healthy/
|-- Early_Blight/
|-- Late_Blight/
```

### Where to place dataset in Google Drive (Colab)

```text
MyDrive/tomato-disease-classifier/data/raw/
|-- Healthy/
|-- Early_Blight/
|-- Late_Blight/
```

## 4) Environment Setup (Local)

Use Python 3.11 for best TensorFlow compatibility on Windows.

```bash
pip install -r requirements.txt
```

Main libraries:
- TensorFlow/Keras
- NumPy
- Matplotlib
- scikit-learn
- Pillow

## 5) Workflow (Exact Steps)

### STEP 1: Organize the dataset
Create exactly three folders:
- `Healthy`
- `Early_Blight`
- `Late_Blight`

### STEP 2: Train in Google Colab
Use `notebooks/training_colab.ipynb`.

### STEP 3: Train simple CNN baseline
CNN is the baseline model to understand fundamentals.

### STEP 4: Train MobileNetV2 (transfer learning)
MobileNetV2 is the main model for better accuracy and faster convergence.

### STEP 5: Compare results
Compare accuracy, precision, recall, F1-score, and confusion matrix.

### STEP 6: Save best model
Best checkpoints are saved in `models/`.

### STEP 7: Test with `predict.py`
Use one new image and get class + confidence score.

## 6) Run Locally in VS Code

Recommended launch style (package-safe): use `python -m` from the project root.

From the project root:

```bash
python -m src.train
```

Then evaluate:

```bash
python -m src.evaluate
```

Predict on one image:

```bash
python -m src.predict --model models/mobilenet_best.h5 --image path/to/leaf.jpg
```

Optional explicit model type:

```bash
python -m src.predict --model models/cnn_best.h5 --image path/to/leaf.jpg --model_type cnn
python -m src.predict --model models/mobilenet_best.h5 --image path/to/leaf.jpg --model_type mobilenet
```

## 6.1) Split Workflow: Colab Training + VS Code Execution

Use this when you want a strict separation:
- Google Colab: training only
- VS Code: prediction only

### Colab (train only)

Open Colab terminal/cell and run:

```bash
cd /content/drive/MyDrive/tomato-disease-classifier
python -m src.colab_train --mount_drive
```

This trains models and saves:
- `models/cnn_best.h5`
- `models/mobilenet_best.h5`

To split training runs in Colab:

```bash
# CNN only
python -m src.colab_train --mount_drive --models cnn

# MobileNetV2 only
python -m src.colab_train --mount_drive --models mobilenet
```

### VS Code (predict only)

After you have a trained model locally in `models/`, run:

```powershell
.\run_local_predict.ps1 -ImagePath "C:\path\to\leaf.jpg" -ModelPath "models\mobilenet_best.h5" -Show
```

## 7) Train in Google Colab (Step-by-Step)

1. Open Google Colab.
2. Upload `notebooks/training_colab.ipynb`.
3. Set runtime to GPU (`Runtime > Change runtime type > T4 GPU` if available).
4. Mount Google Drive in the notebook.
5. Set `PROJECT_DIR` and `DATA_DIR` cells correctly.
6. Run cells from top to bottom.
7. Download or keep saved models from Google Drive:
   - `models/cnn_best.h5`
   - `models/mobilenet_best.h5`

## 8) Model Summary

### Simple CNN (baseline)
- Built from scratch with Conv2D + MaxPooling blocks.
- Easy to understand.
- Good as a baseline for report comparison.

### MobileNetV2 (main model)
- Uses ImageNet pretrained weights (`include_top=False`).
- Base model frozen initially.
- Custom classification head added.
- Optional fine-tuning function can unfreeze upper layers.

## 9) Evaluation Metrics

The project reports:
- `loss`
- `accuracy`
- `precision`
- `recall`
- `f1-score`
- confusion matrix
- classification report

Outputs are saved in:
- `results/plots/` (training curves, confusion matrices)
- `results/metrics/` (JSON metrics and reports)

## 10) Academic / Report Orientation

Suggested structure for a university mini-project report:
1. Project description and problem statement
2. Objective
3. Methodology
4. Models used (CNN baseline and MobileNetV2)
5. Evaluation metrics
6. Results and comparison
7. Conclusion and future work

Expected deliverables:
- Reproducible training notebook
- Saved model files
- Quantitative evaluation metrics
- Confusion matrix and plots

## 11) Quick Command Recap

```bash
# 1) Install
pip install -r requirements.txt

# 2) Train both models
python -m src.train

# 3) Evaluate
python -m src.evaluate

# 4) Predict a new image
python -m src.predict --model models/mobilenet_best.h5 --image path/to/leaf.jpg
```

## 12) Troubleshooting

- If class folders are not detected, verify folder names are exactly:
  - `Healthy`
  - `Early_Blight`
  - `Late_Blight`
- If Colab runs out of memory, reduce batch size from `32` to `16`.
- If accuracy is low, check image quality and class balance.

---
This project is intentionally simple, modular, and beginner-friendly for a clean PFE-style implementation.
