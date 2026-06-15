# Tomato Disease Classification

An image classification system powered by deep learning to identify and classify tomato leaf diseases. The pipeline leverages **Transfer Learning** using a pre-trained **MobileNetV2** base architecture fine-tuned with custom classification layers, built on top of TensorFlow and Keras.

---

## Features

- **Transfer Learning**: Employs `MobileNetV2` (pre-trained on ImageNet) to extract high-quality features from images, frozen to prevent overfitting.
- **Robust Preprocessing & Augmentation**: Utilizes `ImageDataGenerator` for real-time augmentation (rotation, shifts, shears, zooms, and horizontal flips) to improve generalization on training data.
- **Comprehensive Evaluation**:
  - Training vs. Validation Loss and Accuracy curve plotting.
  - Multi-class classification report detailing Precision, Recall, F1-Score, and Accuracy.
  - Interactive Seaborn-based Confusion Matrix heatmaps.
- **Visual Validation**: Generates visual comparisons of actual vs. predicted labels with confidence percentages on test/validation samples.
- **Model Export**: Saves model checkpoints (`tomato_disease_model.h5`) for downstream deployment or single-image inference.

---

## Repository Layout

```tree
├── .venv/                         # Local python virtual environment (ignored by Git)
├── dataset/                       # Train and validation images (ignored by Git)
│   ├── train/
│   └── val/
├── .gitignore                     # Git exclusion rules
├── README.md                      # Project documentation
├── requirements.txt               # Pinned direct dependencies
├── tomato_disease_classification.py # Main training & evaluation script
├── tomato_disease_model.h5        # Trained model checkpoint (ignored by Git)
└── *.png                          # Generated plots & visualization outputs (ignored by Git)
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

### 3. Run Training & Evaluation Pipeline
Ensure your dataset is placed under `dataset/train` and `dataset/val`, then execute the training script:

```bash
python tomato_disease_classification.py
```

---

## Outputs & Visualizations
Upon completing training, the pipeline generates several diagnostic figures:
- `sample_images.png`: Preview of random augmented training images with labels.
- `training_curves.png`: Side-by-side plots of loss and accuracy trajectories.
- `confusion_matrix.png`: Heatmap demonstrating misclassifications across plant classes.
- `sample_predictions.png`: Visual verification grid displaying sample predictions with confidence scores.
- `tomato_disease_model.h5`: The exported Keras model weights.
