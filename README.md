# Tomato Disease Classification

An image classification system powered by deep learning to identify and classify tomato leaf diseases. The pipeline leverages **Transfer Learning** using a pre-trained **MobileNetV2** base architecture fine-tuned with custom classification layers, built on top of TensorFlow and Keras.

---

## Features

- **Transfer Learning**: Employs `MobileNetV2` (pre-trained on ImageNet) to extract high-quality features from images, frozen in the first phase, then partly unfrozen for fine-tuning.
- **Robust Preprocessing & Augmentation**: Utilizes `ImageDataGenerator` for real-time augmentation (rotation, shifts, shears, zooms, and horizontal flips) to improve generalization on training data.
- **Comprehensive Evaluation**:
  - Training vs. Validation Loss and Accuracy curve plotting.
  - Multi-class classification report detailing Precision, Recall, F1-Score, and Accuracy.
  - Interactive Seaborn-based Confusion Matrix heatmaps.
- **Visual Validation**: Generates visual comparisons of actual vs. predicted labels with confidence percentages on test/validation samples.
- **Model Export**: Saves model checkpoints (`tomato_disease_model.keras`) for downstream deployment or single-image inference.

---

## Results

The first training phase (frozen MobileNetV2 base) scored **90.1% accuracy** and a macro F1 of 0.899 on the hold-out
test set, across five classes: bacterial spot, early blight, late blight, leaf mold and healthy
(see `phase1_metrics.json`).

![Confusion matrix after fine-tuning](confusion_matrix_finetuned.png)

---

## Repository Layout

```tree
├── clean_dataset.py                  # Deletes corrupted images before training
├── create_test_split.py              # Moves half of val/ into a hold-out test set
├── tomato_disease_classification.py  # Phase 1: training and evaluation
├── finetune.py                       # Phase 2: unfreezes the last 30 base layers
├── app.py                            # Streamlit app for classifying a photo
├── tomato_disease_model.keras        # Trained model used by the app
├── class_indices.json                # Class name to index map
├── phase1_metrics.json               # Phase 1 test results
├── requirements.txt                  # Dependencies
└── dataset/                          # Images (ignored by Git)
```

---

## Getting Started

### 1. Setup Virtual Environment
Ensure you have Python 3.10+ installed. Run the following to create and activate a virtual environment:

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows)
.venv\Scripts\activate

# Activate virtual environment (Mac/Linux)
source .venv/bin/activate
```

### 2. Install Dependencies
Install all required dependencies (TensorFlow, NumPy, Scikit-Learn, Matplotlib, Seaborn) pinned to the tested versions:

```bash
pip install -r requirements.txt
```

### 3. Try the App
The trained model is included, so no dataset is needed:

```bash
streamlit run app.py
```

### 4. Train It Yourself
Place the dataset under `dataset/train` and `dataset/val`, then run in this order:

```bash
python clean_dataset.py                  # permanently deletes corrupted images
python create_test_split.py
python tomato_disease_classification.py
python finetune.py
```

---

## Team

A group project for CSC566 at UiTM. See the [contributors](https://github.com/HarizIkhwann/CSC566-Project/graphs/contributors).
