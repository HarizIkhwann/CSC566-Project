import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, accuracy_score
)

# =====================================================================
# 1. Configuration & Constants
# =====================================================================
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"

IMG_SIZE = (224,224)
BATCH_SIZE = 32
EPOCHS = 15

# =====================================================================
# 2. Data Preparation & Augmentation
# =====================================================================
# Train data generator with data augmentation to prevent overfitting
train_datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

# Validation data generator (only rescaling, no augmentation)
val_datagen = ImageDataGenerator(rescale=1.0/255.0)
 
# Load training images from directories
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)
 
# Load validation images from directories
val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)
 
# Extract and print class details
class_names = list(train_generator.class_indices.keys())
num_classes = len(class_names)
print("Classes:", class_names)
print("Number of classes:", num_classes)

# =====================================================================
# 3. Data Visualization (Sample Batch)
# =====================================================================
# Fetch a batch of training images and labels to visualize
images, labels = next(train_generator)
 
plt.figure(figsize=(12, 8))
for i in range(min(8, len(images))):
    plt.subplot(2, 4, i + 1)
    plt.imshow(images[i])
    label_idx = np.argmax(labels[i])
    plt.title(class_names[label_idx])
    plt.axis("off")
plt.suptitle("Sample Training Images")
plt.tight_layout()
plt.savefig("sample_images.png", dpi=150)
plt.show()

# =====================================================================
# 4. Model Architecture & Definition (Transfer Learning)
# =====================================================================
# Load pre-trained MobileNetV2 base model trained on ImageNet
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze the base model to retain learned features
base_model.trainable = False
 
# Construct classification head on top of base model
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])
 
# Compile the model with Adam optimizer and categorical cross-entropy loss
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
 
# Output model summary details
model.summary()

# =====================================================================
# 5. Model Training
# =====================================================================
# Train the model with training generator and validate on validation generator
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

# =====================================================================
# 6. Evaluation & Training Curves Plotting
# =====================================================================
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]
epochs_range = range(1, len(acc) + 1)
 
plt.figure(figsize=(12, 5))
 
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, "b-", label="Training Accuracy")
plt.plot(epochs_range, val_acc, "r-", label="Validation Accuracy")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
 
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, "b-", label="Training Loss")
plt.plot(epochs_range, val_loss, "r-", label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
 
plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
plt.show()

# =====================================================================
# 7. Model Evaluation & Classification Report
# =====================================================================
# Reset validation generator to ensure order alignment
val_generator.reset()
y_true = val_generator.classes
y_pred_probs = model.predict(val_generator)
y_pred = np.argmax(y_pred_probs, axis=1)

# Calculate classification metrics
test_accuracy = accuracy_score(y_true, y_pred)
error_rate = 1 - test_accuracy

precision = precision_score(y_true, y_pred, average="macro")
recall = recall_score(y_true, y_pred, average="macro")
f1 = f1_score(y_true, y_pred, average="macro")
 
print(f"Test Accuracy : {test_accuracy:.4f}")
print(f"Error Rate    : {error_rate:.4f}")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1-Score      : {f1:.4f}")
 
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# =====================================================================
# 8. Confusion Matrix Visualization
# =====================================================================
cm = confusion_matrix(y_true, y_pred)
 
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# =====================================================================
# 9. Sample Predictions Visualization
# =====================================================================
# Fetch validation samples and plot prediction results with confidence scores
val_generator.reset()
images, labels = next(val_generator)
preds = model.predict(images)
 
plt.figure(figsize=(15, 10))
for i in range(min(9, len(images))):
    plt.subplot(3, 3, i + 1)
    plt.imshow(images[i])
    true_label = class_names[np.argmax(labels[i])]
    pred_label = class_names[np.argmax(preds[i])]
    confidence = np.max(preds[i]) * 100
    color = "green" if true_label == pred_label else "red"
    plt.title(f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)",
              color=color, fontsize=10)
    plt.axis("off")
plt.suptitle("Sample Predictions")
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150)
plt.show()

# =====================================================================
# 10. Save Model
# =====================================================================
model.save("tomato_disease_model.h5")
print("Model saved as tomato_disease_model.h5")

# =====================================================================
# 11. Helper Function for Single Image Inference (Optional / Unused)
# =====================================================================
# from tensorflow.keras.preprocessing import image as keras_image
 
# def predict_single_image(img_path, model, class_names):
#     """
#     Loads a single image, pre-processes it, and outputs predicted disease category.
#     """
#     img = keras_image.load_img(img_path, target_size=IMG_SIZE)
#     img_array = keras_image.img_to_array(img) / 255.0
#     img_array = np.expand_dims(img_array, axis=0)
 
#     pred = model.predict(img_array)
#     pred_class = class_names[np.argmax(pred)]
#     confidence = np.max(pred) * 100
 
#     plt.imshow(img)
#     plt.title(f"Predicted: {pred_class} ({confidence:.1f}%)")
#     plt.axis("off")
#     plt.show()
 
#     return pred_class, confidence