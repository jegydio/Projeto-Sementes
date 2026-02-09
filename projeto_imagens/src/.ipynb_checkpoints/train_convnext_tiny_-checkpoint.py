# ============================================================
# Treino ConvNext Tiny - 5-Fold Cross Validation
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

    # ConvNeXtTiny existe em keras.applications em versões recentes.
    # Alguns ambientes têm include_preprocessing, outros não.
    from keras.applications.convnext import ConvNeXtTiny

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs) if augment else inputs

    try:
        base = ConvNeXtTiny(
            include_top=False,
            weights="imagenet",
            input_shape=IMG_SIZE + (3,),
            include_preprocessing=True
        )
        x2 = x
    except TypeError:
        # fallback: sem include_preprocessing -> rescale
        x2 = layers.Rescaling(1./255, name="rescale")(x)
        base = ConvNeXtTiny(
            include_top=False,
            weights="imagenet",
            input_shape=IMG_SIZE + (3,)
        )

    base.trainable = False

    x2 = base(x2, training=False)
    x2 = layers.GlobalAveragePooling2D()(x2)
    x2 = layers.Dropout(0.3)(x2)
    outputs = layers.Dense(1, activation="sigmoid")(x2)

    model = keras.Model(inputs, outputs, name="convnexttiny_seedclf")
    return model, base

def run_training(train_df, test_df, threshold=0.5):
    return run_training_generic(train_df, test_df, build_model_fn=build_model, title="CONVNEXT-TINY", threshold=threshold)
