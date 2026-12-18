# Dogs vs Cats Classification using CNN

A beginner-friendly image-classification project built with TensorFlow/Keras.
It trains a Convolutional Neural Network (CNN) to classify an image as **cat**
or **dog**, saves the trained model, and provides a simple Streamlit web app.


## Improving Model Accuracy Using MobileNetV2 (Transfer Learning)

### 1. Initial Model: Custom CNN
Initially, I developed a Convolutional Neural Network (CNN) from scratch to classify images into two categories:
- Cats
- Dogs

The initial model achieved a test accuracy of **80.82%**.

### 2. Why I Switched to MobileNetV2

To improve classification performance, I adopted **MobileNetV2**, a lightweight deep learning architecture developed for efficient image recognition.

Instead of training an entire network from scratch, I used Transfer Learning with pretrained ImageNet weights. This allowed the model to benefit from features learned from a large image dataset.

### 3. Improvements Implemented

- **Transfer Learning:** Used pretrained MobileNetV2 weights from ImageNet.
- **Image Resizing:** Standardized input images to 224 × 224 pixels.
- **Data Augmentation:** Applied random horizontal flipping and image rotation to improve generalization.
- **Binary Classification:** Used a sigmoid output layer to distinguish between cats and dogs.
- **Optimization:** Used the Adam optimizer and binary cross-entropy loss.
- **Batch Training:** Used a batch size of 32.
- **Early Stopping:** Monitored validation loss to help prevent overfitting.

### 4. Model Performance Comparison

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 80.82% |
| MobileNetV2 | **98.96%** |

The MobileNetV2 model achieved an improvement of **18.14 percentage points** over the initial CNN in my reported experiments.

### 5. Final Outcome

By implementing MobileNetV2 with Transfer Learning, I significantly improved the test accuracy of my Cats vs Dogs image classification project.

The trained model is integrated with a Streamlit web application, allowing users to upload an image and receive a predicted class.

**Technologies Used:** Python, TensorFlow, Keras, MobileNetV2, NumPy, Streamlit.

## 1. Project structure

```text
dogs_cats_cnn/
├── app.py                 # Upload an image and predict
├── train.py               # Train the CNN
├── predict.py             # Predict from a local image in Terminal
├── requirements.txt
├── .gitignore
├── README.md
├── data/
│   └── train/
│       ├── cats/           # Put cat images here
│       └── dogs/           # Put dog images here
└── models/                 # Trained model is saved here
```

## 2. Set up on macOS

Open Terminal in this project folder. It is recommended to use a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If TensorFlow installation fails on your Mac, check the current TensorFlow
installation instructions for your macOS and Python version.

## 3. Get the dataset

Use a legitimate Cats vs Dogs image dataset, such as the Microsoft
[Kaggle Dogs vs. Cats dataset](https://www.kaggle.com/c/dogs-vs-cats/data)
(if you have access to it), or another dataset you are permitted to use.

Extract and arrange the images like this:

```text
data/train/cats/cat.0.jpg
data/train/cats/cat.1.jpg
data/train/dogs/dog.0.jpg
data/train/dogs/dog.1.jpg
```

The exact filenames do not matter. The class folder names `cats` and `dogs`
do matter. Keep the dataset out of GitHub unless its licence permits sharing.

## 4. Train the model

Make sure the folders contain images, then run:

```bash
python train.py
```

The script creates a training/validation split, trains a small CNN, and saves
the best model to `models/dogs_vs_cats.keras`.

## 5. Run the web app

After training completes:

```bash
streamlit run app.py
```

A browser tab will open. Upload a JPG, JPEG, or PNG image to see the prediction
and confidence score.

## 6. Predict from Terminal

```bash
python predict.py path/to/your_image.jpg
```

## 7. Important notes

- This is an educational demonstration, not a perfect classifier.
- Accuracy depends on dataset quality, image variety, and training time.
- The app expects a model created by `train.py`.
- Do not upload private images or a large dataset to a public repository.
