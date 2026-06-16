import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, accuracy_score
)

TRAIN_DIR       = "dataset/train"
VAL_DIR         = "dataset/val"
IMG_SIZE        = (224, 224)
BATCH_SIZE      = 32
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LR    = 1e-5
UNFREEZE_FROM   = -30 

P1_ACCURACY  = 0.9130
P1_ERROR     = 0.0870
P1_PRECISION = 0.9116
P1_RECALL    = 0.9113
P1_F1        = 0.9111

# 1. Load the saved Phase 1 model
print("Loading Phase 1 model...")
model = tf.keras.models.load_model("tomato_disease_model.h5")
print("Model loaded successfully.")

# 2. Rebuild data generators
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
val_datagen = ImageDataGenerator(rescale=1.0/255.0)
 
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)
val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)
 
class_names = list(train_generator.class_indices.keys())
print("Classes:", class_names)

# 3. Unfreeze the last 30 layers of the MobileNetV2 base
base_model = model.layers[0]   # MobileNetV2 is the first layer in Sequential
base_model.trainable = True
for layer in base_model.layers[:UNFREEZE_FROM]:
    layer.trainable = False
 
trainable = sum(1 for l in base_model.layers if l.trainable)
frozen    = len(base_model.layers) - trainable
print(f"Base model: {trainable} layers unfrozen, {frozen} layers frozen")
 
# 4. Recompile with lower learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
 
# 5. Fine-tune training
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=4,
    restore_best_weights=True,
    verbose=1
)
 
print("\nStarting fine-tuning...")
history_ft = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=[early_stop]
)
 
# 6. Training curves
acc      = history_ft.history["accuracy"]
val_acc  = history_ft.history["val_accuracy"]
loss     = history_ft.history["loss"]
val_loss = history_ft.history["val_loss"]
epochs_range = range(1, len(acc) + 1)
 
plt.figure(figsize=(12, 5))
 
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, "b-", label="Training Accuracy")
plt.plot(epochs_range, val_acc, "r-", label="Validation Accuracy")
plt.title("Fine-Tuning: Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
 
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, "b-", label="Training Loss")
plt.plot(epochs_range, val_loss, "r-", label="Validation Loss")
plt.title("Fine-Tuning: Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
 
plt.tight_layout()
plt.savefig("training_curves_finetuned.png", dpi=150)
plt.show()
print("Saved: training_curves_finetuned.png")
 
# 7. Evaluate
val_generator.reset()
y_true       = val_generator.classes
y_pred_probs = model.predict(val_generator)
y_pred       = np.argmax(y_pred_probs, axis=1)
 
accuracy  = accuracy_score(y_true, y_pred)
error     = 1 - accuracy
precision = precision_score(y_true, y_pred, average="macro")
recall    = recall_score(y_true, y_pred, average="macro")
f1        = f1_score(y_true, y_pred, average="macro")
 
print("\n=== Results Comparison ===")
print(f"{'Metric':<15} {'Phase 1':>10} {'Fine-Tuned':>12} {'Change':>10}")
print("-" * 50)
print(f"{'Accuracy':<15} {P1_ACCURACY:>10.4f} {accuracy:>12.4f} {accuracy - P1_ACCURACY:>+10.4f}")
print(f"{'Error Rate':<15} {P1_ERROR:>10.4f} {error:>12.4f} {error - P1_ERROR:>+10.4f}")
print(f"{'Precision':<15} {P1_PRECISION:>10.4f} {precision:>12.4f} {precision - P1_PRECISION:>+10.4f}")
print(f"{'Recall':<15} {P1_RECALL:>10.4f} {recall:>12.4f} {recall - P1_RECALL:>+10.4f}")
print(f"{'F1-Score':<15} {P1_F1:>10.4f} {f1:>12.4f} {f1 - P1_F1:>+10.4f}")
 
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))
 
# 8. Confusion matrix
cm = confusion_matrix(y_true, y_pred)
 
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix (Fine-Tuned)")
plt.tight_layout()
plt.savefig("confusion_matrix_finetuned.png", dpi=150)
plt.show()
print("Saved: confusion_matrix_finetuned.png")
 
# 9. Save final model
model.save("tomato_disease_model_finetuned.h5")
print("\nFine-tuned model saved as tomato_disease_model_finetuned.h5")
