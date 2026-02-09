# ============================================================
# Treino EfficientNetB0 - 5-Fold Cross Validation
# ============================================================

import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
from keras import layers
from projeto_imagens.src.train_core import run_training_generic, IMG_SIZE

def build_model(augment=True):
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
    ], name="augmentation")

    from keras.applications.efficientnet import EfficientNetB0

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs) if augment else inputs

    # EfficientNetB0 (sem include_preprocessing em alguns setups): faz rescaling no modelo
    x = layers.Rescaling(1./255, name="rescale")(x)

    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=x
    )
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="effnetb0_seedclf")
    return model, base

def run_training(train_df, test_df, threshold=0.5):
    return run_training_generic(train_df, test_df, build_model_fn=build_model, title="EFFICIENTNETB0", threshold=threshold)
