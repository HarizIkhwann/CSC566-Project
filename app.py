import json
import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tomato Disease Detection",
    page_icon="🍅",
    layout="centered"
)

# ── Model & class-name loading (cached — runs once per session) ────────────────
@st.cache_resource
def load_model():
    """Load the best available model: fine-tuned preferred, .keras before .h5."""
    candidates = [
        "tomato_disease_model.keras",
        "tomato_disease_model_finetuned.keras",
        "tomato_disease_model_finetuned.h5",
        
        "tomato_disease_model.h5",
    ]
    for path in candidates:
        if os.path.exists(path):
            return tf.keras.models.load_model(path), path
    st.error("❌ No model file found. Please run the training script first.")
    st.stop()


@st.cache_resource
def load_class_names():
    """Load class names from saved JSON index map, or fall back to alphabetical."""
    if os.path.exists("class_indices.json"):
        with open("class_indices.json") as f:
            idx = json.load(f)
        return [k for k, _ in sorted(idx.items(), key=lambda x: x[1])]
    # Fallback: alphabetical order (matches ImageDataGenerator.flow_from_directory)
    return ["Bacterial_spot", "Early_blight", "Late_blight", "Leaf_Mold", "healthy"]


model, model_path = load_model()
class_names = load_class_names()

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.60

# ── UI ──────────────────────────────────────────────────────────────────────────
st.title("🍅 Tomato Disease Detection System")
st.caption(f"Model: `{model_path}`  |  Classes: {len(class_names)}")

uploaded_file = st.file_uploader(
    "Upload a tomato leaf image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    # Convert to RGB to safely handle RGBA (PNG with alpha) and grayscale inputs
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Pre-process: resize → normalise → add batch dimension
    img = image.resize(IMG_SIZE)
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Run inference
    with st.spinner("Analysing…"):
        prediction = model.predict(img, verbose=0)

    class_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction))
    predicted_class = class_names[class_index]

    st.subheader("Prediction Result")

    if confidence < CONFIDENCE_THRESHOLD:
        st.warning(
            f"⚠️ Low confidence ({confidence * 100:.1f}%). "
            "The image may not be a tomato leaf, or the disease pattern is ambiguous."
        )
    elif predicted_class.lower() == "healthy":
        st.success(f"✅ **{predicted_class}** — No disease detected ({confidence * 100:.2f}%)")
    else:
        st.error(f"🦠 **{predicted_class}** detected ({confidence * 100:.2f}%)")

    # Class probability breakdown
    with st.expander("Show all class probabilities"):
        for name, prob in sorted(
            zip(class_names, prediction[0]), key=lambda x: x[1], reverse=True
        ):
            st.progress(float(prob), text=f"{name}: {prob * 100:.1f}%")