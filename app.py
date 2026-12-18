from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "dogs_vs_cats.keras"
IMAGE_SIZE = (224, 224)

st.set_page_config(page_title="Dogs vs Cats CNN", page_icon="🐾")
st.title("🐾 Dogs vs Cats Classifier")
st.write("Upload a picture and the CNN will predict whether it shows a cat or a dog.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH)

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Your uploaded image", use_container_width=True)

    model = load_model()
    if model is None:
        st.error("No trained model found. First run `python train.py`.")
    elif st.button("Classify image"):
        resized = image.resize(IMAGE_SIZE)
        array = np.asarray(resized, dtype=np.float32)
        array = np.expand_dims(array, axis=0)
        dog_probability = float(model.predict(array, verbose=0)[0][0])

        if dog_probability >= 0.5:
            label = "Dog"
            confidence = dog_probability
        else:
            label = "Cat"
            confidence = 1.0 - dog_probability

        st.success(f"Prediction: **{label}**")
        st.metric("Model confidence", f"{confidence * 100:.1f}%")
        st.caption("Confidence is the model's score, not a guarantee that the prediction is correct.")
