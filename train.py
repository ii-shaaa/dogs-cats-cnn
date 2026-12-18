
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent

TRAIN_DIR = ROOT / "data" / "data" / "train"
TEST_DIR = ROOT / "data" / "data" / "test"

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "dogs_vs_cats.keras"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

# 1. Load datasets
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    class_names=["cats", "dogs"],
    label_mode="binary",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=123
)

val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    class_names=["cats", "dogs"],
    label_mode="binary",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=123
)

test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR,
    class_names=["cats", "dogs"],
    label_mode="binary",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.shuffle(500).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# 2. Data augmentation
augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1)
])

# 3. Load pretrained MobileNetV2
base_model = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers initially
base_model.trainable = False

# 4. Build classification model
inputs = keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)

# MobileNetV2 expects pixel values between -1 and 1
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = keras.Model(inputs, outputs)

# 5. Compile
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 6. Train
MODEL_DIR.mkdir(parents=True, exist_ok=True)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),
    keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_loss",
        save_best_only=True
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# 7. Evaluate
test_loss, test_accuracy = model.evaluate(test_ds)

print("\n----- TEST RESULTS -----")
print("Test Loss:", round(float(test_loss), 4))
print("Test Accuracy:", round(float(test_accuracy) * 100, 2), "%")

# 8. Save
model.save(MODEL_PATH)

print("\nModel saved at:", MODEL_PATH)
