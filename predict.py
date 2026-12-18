
from pathlib import Path
import argparse
import numpy as np
import tensorflow as tf

IMAGE_SIZE = (224, 224)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "dogs_vs_cats.keras"
)


def predict_image(image_path):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run python train.py first."
        )

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Load trained model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load and preprocess image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    # Prediction
    probability = float(
        model.predict(image_array, verbose=0)[0][0]
    )

    # Assumes 0 = cats and 1 = dogs
    if probability >= 0.5:
        label = "Dog"
        confidence = probability
    else:
        label = "Cat"
        confidence = 1 - probability

    print("\n----- PREDICTION RESULT -----")
    print(f"Image: {image_path.name}")
    print(f"Prediction: {label}")
    print(f"Dog probability: {probability * 100:.2f}%")
    print(f"Cat probability: {(1-probability) * 100:.2f}%")
    print("-----------------------------")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image",
        help="Path of the image"
    )

    args = parser.parse_args()

    predict_image(args.image)
