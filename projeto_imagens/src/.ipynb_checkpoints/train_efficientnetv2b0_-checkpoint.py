# ============================================================
# Treino EfficientNetV2B0 - 5-Fold Cross Validation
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

    base = keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=IMG_SIZE + (3,),
        include_preprocessing=True
    )
    base.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs) if augment else inputs

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="effnetv2b0_seedclf")
    return model, base

def run_training(train_df, test_df, threshold=0.5):
    return run_training_generic(train_df, test_df, build_model_fn=build_model, title="EFFICIENTNETV2B0", threshold=threshold)




# import os
# import gc
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# from sklearn.model_selection import StratifiedKFold
# from sklearn.metrics import (classification_report, confusion_matrix, 
#                              f1_score, precision_score, recall_score, accuracy_score)

# # ==============================================================================
# # SETUP KERAS 3
# # ==============================================================================
# os.environ["KERAS_BACKEND"] = "tensorflow"

# import keras
# from keras import layers, ops
# import tensorflow as tf

# print(f"TensorFlow: {tf.__version__}")
# print(f"Keras: {keras.__version__}")

# # Seed
# SEED = 42
# keras.utils.set_random_seed(SEED)

# # ==============================================================================
# # CONFIGURAÇÕES
# # ==============================================================================
# IMG_SIZE = (224, 224)
# BATCH_SIZE = 32
# EPOCHS = 15
# KFOLDS = 5


# # ==============================================================================
# # DATASET - Usando Keras 3 API
# # ==============================================================================
# def load_and_preprocess(filepath, label):
#     """Carrega e preprocessa uma imagem."""
#     img = tf.io.read_file(filepath)
#     img = tf.image.decode_jpeg(img, channels=3)
#     img = tf.image.resize(img, IMG_SIZE)
#     img = tf.cast(img, tf.float32)
#     return img, label


# def make_dataset(filepaths, labels, shuffle=False, augment=False):
#     """Cria dataset."""
#     # Garante que são listas Python
#     filepaths = [str(f) for f in filepaths]
#     labels = [float(l) for l in labels]
    
#     # Cria dataset
#     ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
#     ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    
#     if shuffle:
#         ds = ds.shuffle(1024, seed=SEED)
    
#     ds = ds.batch(BATCH_SIZE)
    
#     if augment:
#         # Data augmentation como camada no modelo (mais eficiente no Keras 3)
#         pass  # Vamos aplicar no modelo
    
#     ds = ds.prefetch(tf.data.AUTOTUNE)
#     return ds


# # ==============================================================================
# # MODELO - Keras 3 API
# # ==============================================================================
# def build_model(augment=True):
#     """Constrói EfficientNetV2B0 com Keras 3."""
    
#     # Data augmentation layers
#     data_augmentation = keras.Sequential([
#         layers.RandomFlip("horizontal"),
#         layers.RandomRotation(0.05),
#         layers.RandomZoom(0.1),
#     ], name="augmentation")
    
#     # Base model
#     base = keras.applications.EfficientNetV2B0(
#         include_top=False,
#         weights="imagenet",
#         input_shape=IMG_SIZE + (3,),
#         include_preprocessing=True
#     )
#     base.trainable = False
    
#     # Modelo completo
#     inputs = keras.Input(shape=IMG_SIZE + (3,))
    
#     if augment:
#         x = data_augmentation(inputs)
#     else:
#         x = inputs
    
#     x = base(x, training=False)
#     x = layers.GlobalAveragePooling2D()(x)
#     x = layers.Dropout(0.3)(x)
#     outputs = layers.Dense(1, activation="sigmoid")(x)
    
#     model = keras.Model(inputs, outputs)
    
#     return model, base


# # ==============================================================================
# # TREINO
# # ==============================================================================
# def train_fold(train_paths, train_labels, val_paths, val_labels, fold_num):
#     """Treina um fold."""
#     print(f"\n{'='*50}")
#     print(f"FOLD {fold_num}")
#     print(f"{'='*50}")
#     print(f"Treino: {len(train_paths)} | Val: {len(val_paths)}")
    
#     # Datasets
#     ds_train = make_dataset(train_paths, train_labels, shuffle=True, augment=False)
#     ds_val = make_dataset(val_paths, val_labels, shuffle=False, augment=False)
    
#     # Modelo (com augmentation interno)
#     model, base = build_model(augment=True)
    
#     # Class weights
#     n_pos = sum(train_labels)
#     n_neg = len(train_labels) - n_pos
#     class_weight = {
#         0: len(train_labels) / (2 * n_neg), 
#         1: len(train_labels) / (2 * n_pos)
#     }
    
#     # Callbacks
#     callbacks = [
#         keras.callbacks.EarlyStopping(
#             monitor="val_loss", 
#             patience=5, 
#             restore_best_weights=True
#         ),
#         keras.callbacks.ReduceLROnPlateau(
#             monitor="val_loss",
#             factor=0.5,
#             patience=3,
#             min_lr=1e-6
#         )
#     ]
    
#     # Compila
#     model.compile(
#         optimizer=keras.optimizers.Adam(1e-3),
#         loss="binary_crossentropy",
#         metrics=["accuracy"]
#     )
    
#     # Treina
#     history = model.fit(
#         ds_train,
#         validation_data=ds_val,
#         epochs=EPOCHS,
#         class_weight=class_weight,
#         callbacks=callbacks,
#         verbose=1
#     )
    
#     return model, history


# def collect_predictions(ds, model):
#     """Coleta predições."""
#     y_true, y_prob = [], []
#     for x, y in ds:
#         p = model.predict(x, verbose=0).flatten()
#         y_true.extend(y.numpy().flatten())
#         y_prob.extend(p)
#     return np.array(y_true), np.array(y_prob)


# # ==============================================================================
# # PLOTS
# # ==============================================================================
# def plot_training_history(histories):
#     """Plota curvas de treino de todos os folds."""
#     fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
#     for i, h in enumerate(histories):
#         axes[0].plot(h.history['loss'], label=f'Fold {i+1} Train', alpha=0.7)
#         axes[0].plot(h.history['val_loss'], '--', label=f'Fold {i+1} Val', alpha=0.7)
    
#     axes[0].set_title('Loss por Época')
#     axes[0].set_xlabel('Época')
#     axes[0].set_ylabel('Loss')
#     axes[0].legend(fontsize=7)
#     axes[0].grid(True, alpha=0.3)
    
#     for i, h in enumerate(histories):
#         axes[1].plot(h.history['accuracy'], label=f'Fold {i+1} Train', alpha=0.7)
#         axes[1].plot(h.history['val_accuracy'], '--', label=f'Fold {i+1} Val', alpha=0.7)
    
#     axes[1].set_title('Accuracy por Época')
#     axes[1].set_xlabel('Época')
#     axes[1].set_ylabel('Accuracy')
#     axes[1].legend(fontsize=7)
#     axes[1].grid(True, alpha=0.3)
    
#     plt.tight_layout()
#     plt.show()


# def plot_confusion_matrix(y_true, y_pred, title="Matriz de Confusão"):
#     """Plota matriz de confusão."""
#     cm = confusion_matrix(y_true, y_pred)
    
#     plt.figure(figsize=(6, 5))
#     plt.imshow(cm, cmap='Blues')
#     plt.colorbar()
    
#     plt.xticks([0, 1], ['Bom (0)', 'Defeito (1)'])
#     plt.yticks([0, 1], ['Bom (0)', 'Defeito (1)'])
#     plt.xlabel('Predito')
#     plt.ylabel('Real')
#     plt.title(title)
    
#     for i in range(2):
#         for j in range(2):
#             color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
#             plt.text(j, i, str(cm[i, j]), ha='center', va='center', 
#                     color=color, fontsize=16, fontweight='bold')
    
#     plt.tight_layout()
#     plt.show()
    
#     return cm


# # ==============================================================================
# # PIPELINE PRINCIPAL
# # ==============================================================================
# def run_training(train_df, test_df, threshold=0.5):
#     """
#     Executa treino com 5-fold CV.
    
#     Args:
#         train_df: DataFrame com colunas [filepath, defeito]
#         test_df: DataFrame com colunas [filepath, defeito]
#         threshold: limiar para classificação (default 0.5)
#     """
#     # Extrai dados como listas Python
#     X_train = train_df["filepath"].astype(str).tolist()
#     y_train = train_df["defeito"].astype(int).tolist()
    
#     X_test = test_df["filepath"].astype(str).tolist()
#     y_test = test_df["defeito"].astype(int).tolist()
    
#     print("="*60)
#     print("TREINO EFFICIENTNETV2B0 - 5-FOLD CV")
#     print("="*60)
#     print(f"Treino: {len(X_train)} imagens")
#     print(f"Teste: {len(X_test)} imagens")
#     print(f"Defeitos treino: {sum(y_train)} ({100*sum(y_train)/len(y_train):.1f}%)")
#     print(f"Defeitos teste: {sum(y_test)} ({100*sum(y_test)/len(y_test):.1f}%)")
    
#     # K-Fold
#     skf = StratifiedKFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)
    
#     histories = []
#     fold_metrics = []
    
#     # Converte para array para indexação
#     X_train_arr = np.array(X_train, dtype=object)
#     y_train_arr = np.array(y_train, dtype=int)
    
#     for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train_arr, y_train_arr), 1):
#         keras.backend.clear_session()
#         gc.collect()
        
#         # Extrai dados do fold como listas
#         train_paths = [X_train_arr[i] for i in tr_idx]
#         train_labels = [y_train_arr[i] for i in tr_idx]
#         val_paths = [X_train_arr[i] for i in va_idx]
#         val_labels = [y_train_arr[i] for i in va_idx]
        
#         # Treina fold
#         model, history = train_fold(train_paths, train_labels, val_paths, val_labels, fold)
#         histories.append(history)
        
#         # Avalia no validation
#         ds_val = make_dataset(val_paths, val_labels)
#         y_true, y_prob = collect_predictions(ds_val, model)
#         y_pred = (y_prob >= threshold).astype(int)
        
#         # Métricas do fold
#         metrics = {
#             'fold': fold,
#             'f1': f1_score(y_true, y_pred),
#             'precision': precision_score(y_true, y_pred, zero_division=0),
#             'recall': recall_score(y_true, y_pred, zero_division=0),
#             'accuracy': accuracy_score(y_true, y_pred)
#         }
#         fold_metrics.append(metrics)
#         print(f"\nFold {fold} - F1: {metrics['f1']:.4f} | Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f}")
    
#     # Guarda último modelo
#     final_model = model
    
#     # ==== RESULTADOS DO CV ====
#     print("\n" + "="*60)
#     print("RESULTADOS CROSS-VALIDATION")
#     print("="*60)
    
#     df_metrics = pd.DataFrame(fold_metrics)
#     print(df_metrics.to_string(index=False))
    
#     print("\nMédia ± Std:")
#     for col in ['f1', 'precision', 'recall', 'accuracy']:
#         mean = df_metrics[col].mean()
#         std = df_metrics[col].std()
#         print(f"  {col.upper():12}: {mean:.4f} ± {std:.4f}")
    
#     # Plot curvas
#     print("\n--- Curvas de Treino ---")
#     plot_training_history(histories)
    
#     # ==== AVALIAÇÃO NO TESTE ====
#     print("\n" + "="*60)
#     print("AVALIAÇÃO NO CONJUNTO DE TESTE")
#     print("="*60)
    
#     ds_test = make_dataset(X_test, y_test)
#     y_test_true, y_test_prob = collect_predictions(ds_test, final_model)
#     y_test_pred = (y_test_prob >= threshold).astype(int)
    
#     # Métricas
#     print(f"\nThreshold: {threshold}")
#     print(f"F1-Score:  {f1_score(y_test_true, y_test_pred):.4f}")
#     print(f"Precision: {precision_score(y_test_true, y_test_pred, zero_division=0):.4f}")
#     print(f"Recall:    {recall_score(y_test_true, y_test_pred, zero_division=0):.4f}")
#     print(f"Accuracy:  {accuracy_score(y_test_true, y_test_pred):.4f}")
    
#     print("\n--- Classification Report ---")
#     print(classification_report(y_test_true, y_test_pred, 
#                                 target_names=['Bom', 'Defeito'], zero_division=0))
    
#     print("\n--- Matriz de Confusão ---")
#     cm = plot_confusion_matrix(y_test_true, y_test_pred, "Matriz de Confusão - Teste")
    
#     return {
#         'model': final_model,
#         'histories': histories,
#         'fold_metrics': df_metrics,
#         'test_predictions': {
#             'y_true': y_test_true, 
#             'y_prob': y_test_prob, 
#             'y_pred': y_test_pred
#         },
#         'confusion_matrix': cm
#     }


# # ==============================================================================
# if __name__ == "__main__":
#     print("Use: results = run_training(train_df, test_df)")