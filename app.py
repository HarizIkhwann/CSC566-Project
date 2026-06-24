import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("tomato_disease_model.h5")

class_names = ['Bacterial_spot', 'Early_blight', 'Late_blight', 'Leaf_Mold', 'healthy']
IMG_SIZE = (224, 224)

st.title("🍅 Tomato Disease Detection System")

uploaded_file = st.file_uploader("Upload tomato leaf image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = image.resize(IMG_SIZE)
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    st.subheader("Prediction Result")
    st.write("Class:", class_names[class_index])
    st.write("Confidence:", f"{confidence*100:.2f}%")