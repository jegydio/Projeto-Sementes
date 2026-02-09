# ============================================================
# Core compartilhado para treinos CV (Keras 3 + tf.data)
# - Mantém a versão que funcionava
# - Adiciona métricas: ROC AUC, PR AUC, Precision, Recall
# - Callbacks monitorando val_prauc
# - Plots adicionais (loss/acc/auc/prauc/precision/recall)
# ============================================================

import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
from keras import layers
import tensorflow as tf

# ---------------------------
# Defaults (pode sobrescrever no run)
# ---------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
KFOLDS = 5
SEED = 42

def set_seed(seed=SEED):
    keras.utils.set_random_seed(seed)

# ---------------------------
# Dataset / IO
# ---------------------------
def load_and_preprocess(filepath, label):
    """
    Mais robusto que decode_jpeg:
    - decode_image lida com jpg/png/webp
    """
    img = tf.io.read_file(filepath)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)
    img.set_shape(IMG_SIZE + (3,))
    return img, label

def make_dataset(filepaths, labels, shuffle=False):
    """
    FIX do erro "__array__": força listas Python antes de criar Dataset
    """
    filepaths = [str(f) for f in list(filepaths)]
    labels = [float(l) for l in list(labels)]

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(1024, seed=SEED, reshuffle_each_iteration=True)

    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

def collect_predictions(ds, model):
    y_true, y_prob = [], []
    for x, y in ds:
        p = model.predict(x, verbose=0).reshape(-1)
        y_true.extend(y.numpy().reshape(-1))
        y_prob.extend(p)
    return np.asarray(y_true), np.asarray(y_prob)

# ---------------------------
# Plots
# ---------------------------
def plot_training_history(histories, title="Curvas de treino"):
    """
    Mostra sinais de under/overfitting:
    - Overfitting: train melhora, val piora/estagna
    - Underfitting: ambos ruins e próximos
    """
    keys = [
        ("loss", "Loss"),
        ("accuracy", "Accuracy"),
        ("auc", "ROC AUC"),
        ("prauc", "PR AUC"),
        ("precision", "Precision"),
        ("recall", "Recall"),
    ]

    for k, label in keys:
        has_k = any((k in h.history and f"val_{k}" in h.history) for h in histories)
        if not has_k:
            continue

        plt.figure(figsize=(7, 4))
        for i, h in enumerate(histories):
            if k in h.history and f"val_{k}" in h.history:
                plt.plot(h.history[k], alpha=0.7, label=f"Fold {i+1} Train")
                plt.plot(h.history[f"val_{k}"], "--", alpha=0.7, label=f"Fold {i+1} Val")
        plt.title(f"{label} (train vs val) — {title}")
        plt.xlabel("Época")
        plt.ylabel(k)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.show()

def plot_confusion_matrix(y_true, y_pred, title="Matriz de Confusão"):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()

    plt.xticks([0, 1], ["Bom (0)", "Defeito (1)"])
    plt.yticks([0, 1], ["Bom (0)", "Defeito (1)"])
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.title(title)

    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color=color, fontsize=16, fontweight="bold"
            )

    plt.tight_layout()
    plt.show()
    return cm

# ---------------------------
# Treino do fold
# ---------------------------
def train_fold(build_model_fn, train_paths, train_labels, val_paths, val_labels, fold_num):
    print(f"\n{'='*50}\nFOLD {fold_num}\n{'='*50}")
    print(f"Treino: {len(train_paths)} | Val: {len(val_paths)}")

    ds_train = make_dataset(train_paths, train_labels, shuffle=True)
    ds_val = make_dataset(val_paths, val_labels, shuffle=False)

    model, base = build_model_fn()

    # class weights (desbalanceado)
    n_pos = int(sum(train_labels))
    n_neg = int(len(train_labels) - n_pos)
    class_weight = {
        0: len(train_labels) / (2 * max(1, n_neg)),
        1: len(train_labels) / (2 * max(1, n_pos)),
    }

    # ✅ Callbacks agora monitoram PR AUC no val
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_prauc", mode="max",
            patience=5, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_prauc", mode="max",
            factor=0.5, patience=3, min_lr=1e-6
        ),
    ]

    # ✅ NOVAS MÉTRICAS
    metrics = [
        "accuracy",
        keras.metrics.AUC(curve="ROC", name="auc"),
        keras.metrics.AUC(curve="PR", name="prauc"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
    ]

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=metrics
    )

    history = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )
    return model, history

# ---------------------------
# Pipeline genérico
# ---------------------------
def run_training_generic(train_df, test_df, build_model_fn, title="MODEL", threshold=0.5):
    set_seed(SEED)

    X_train = train_df["filepath"].astype(str).tolist()
    y_train = train_df["defeito"].astype(int).tolist()

    X_test = test_df["filepath"].astype(str).tolist()
    y_test = test_df["defeito"].astype(int).tolist()

    print("="*60)
    print(f"TREINO {title} - {KFOLDS}-FOLD CV")
    print("="*60)
    print(f"Treino: {len(X_train)} imagens")
    print(f"Teste:  {len(X_test)} imagens")
    print(f"Defeitos treino: {sum(y_train)} ({100*sum(y_train)/len(y_train):.1f}%)")
    print(f"Defeitos teste:  {sum(y_test)} ({100*sum(y_test)/len(y_test):.1f}%)")
    print(f"Threshold fixo: {threshold}")

    skf = StratifiedKFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)

    histories = []
    fold_metrics = []

    X_train_arr = np.array(X_train, dtype=object)
    y_train_arr = np.array(y_train, dtype=int)

    model = None

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train_arr, y_train_arr), 1):
        keras.backend.clear_session()
        gc.collect()

        train_paths = [X_train_arr[i] for i in tr_idx]
        train_labels = [int(y_train_arr[i]) for i in tr_idx]
        val_paths = [X_train_arr[i] for i in va_idx]
        val_labels = [int(y_train_arr[i]) for i in va_idx]

        model, history = train_fold(build_model_fn, train_paths, train_labels, val_paths, val_labels, fold)
        histories.append(history)

        ds_val = make_dataset(val_paths, val_labels, shuffle=False)
        y_true, y_prob = collect_predictions(ds_val, model)
        y_pred = (y_prob >= threshold).astype(int)

        # métricas “de classificação” no limiar fixo
        metrics_row = {
            "fold": fold,
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "precision_cls": precision_score(y_true, y_pred, zero_division=0),
            "recall_cls": recall_score(y_true, y_pred, zero_division=0),
            "accuracy_cls": accuracy_score(y_true, y_pred),
            # métricas “de score” (melhor época do treino)
            "val_auc_best": float(np.nanmax(history.history.get("val_auc", [np.nan]))),
            "val_prauc_best": float(np.nanmax(history.history.get("val_prauc", [np.nan]))),
        }
        fold_metrics.append(metrics_row)

        print(
            f"\nFold {fold} | "
            f"F1={metrics_row['f1']:.4f} | "
            f"Prec={metrics_row['precision_cls']:.4f} | "
            f"Rec={metrics_row['recall_cls']:.4f} | "
            f"Acc={metrics_row['accuracy_cls']:.4f} | "
            f"val_auc(best)={metrics_row['val_auc_best']:.4f} | "
            f"val_prauc(best)={metrics_row['val_prauc_best']:.4f}"
        )

    final_model = model  # último fold

    print("\n" + "="*60)
    print("RESULTADOS CROSS-VALIDATION")
    print("="*60)

    df_metrics = pd.DataFrame(fold_metrics)
    print(df_metrics.to_string(index=False))

    print("\nMédia ± Std:")
    for col in ["f1", "precision_cls", "recall_cls", "accuracy_cls", "val_auc_best", "val_prauc_best"]:
        print(f"  {col:14}: {df_metrics[col].mean():.4f} ± {df_metrics[col].std():.4f}")

    print("\n--- Curvas de Treino (under/overfitting) ---")
    plot_training_history(histories, title=f"{title}")

    print("\n" + "="*60)
    print("AVALIAÇÃO NO CONJUNTO DE TESTE")
    print("="*60)

    ds_test = make_dataset(X_test, y_test, shuffle=False)
    y_test_true, y_test_prob = collect_predictions(ds_test, final_model)
    y_test_pred = (y_test_prob >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")
    print(f"F1-Score:  {f1_score(y_test_true, y_test_pred, zero_division=0):.4f}")
    print(f"Precision: {precision_score(y_test_true, y_test_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test_true, y_test_pred, zero_division=0):.4f}")
    print(f"Accuracy:  {accuracy_score(y_test_true, y_test_pred):.4f}")

    print("\n--- Classification Report ---")
    print(classification_report(
        y_test_true, y_test_pred,
        target_names=["Bom", "Defeito"],
        zero_division=0
    ))

    print("\n--- Matriz de Confusão ---")
    cm = plot_confusion_matrix(y_test_true, y_test_pred, title=f"Matriz de Confusão - Teste ({title})")

    return {
        "model": final_model,
        "histories": histories,
        "fold_metrics": df_metrics,
        "test_predictions": {"y_true": y_test_true, "y_prob": y_test_prob, "y_pred": y_test_pred},
        "confusion_matrix": cm
    }









# ============================================================
# Core compartilhado para treinos CV (Keras 3 + tf.data)
# ============================================================

# import os
# import gc
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# from sklearn.model_selection import StratifiedKFold
# from sklearn.metrics import (classification_report, confusion_matrix,
#                              f1_score, precision_score, recall_score, accuracy_score)

# os.environ.setdefault("KERAS_BACKEND", "tensorflow")

# import keras
# from keras import layers
# import tensorflow as tf

# IMG_SIZE = (224, 224)
# BATCH_SIZE = 32
# EPOCHS = 15
# KFOLDS = 5
# SEED = 42

# def set_seed(seed=SEED):
#     keras.utils.set_random_seed(seed)

# def load_and_preprocess(filepath, label):
#     img = tf.io.read_file(filepath)
#     img = tf.image.decode_jpeg(img, channels=3)
#     img = tf.image.resize(img, IMG_SIZE)
#     img = tf.cast(img, tf.float32)
#     return img, label

# def make_dataset(filepaths, labels, shuffle=False):
#     # força listas Python (evita ValueError do __array__)
#     filepaths = [str(f) for f in list(filepaths)]
#     labels = [float(l) for l in list(labels)]

#     ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
#     ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)

#     if shuffle:
#         ds = ds.shuffle(1024, seed=SEED, reshuffle_each_iteration=True)

#     ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
#     return ds

# def collect_predictions(ds, model):
#     y_true, y_prob = [], []
#     for x, y in ds:
#         p = model.predict(x, verbose=0).flatten()
#         y_true.extend(y.numpy().flatten())
#         y_prob.extend(p)
#     return np.array(y_true), np.array(y_prob)

# def plot_training_history(histories, title="Curvas de treino"):
#     fig, axes = plt.subplots(1, 2, figsize=(12, 4))

#     for i, h in enumerate(histories):
#         axes[0].plot(h.history["loss"], label=f"Fold {i+1} Train", alpha=0.7)
#         axes[0].plot(h.history["val_loss"], "--", label=f"Fold {i+1} Val", alpha=0.7)
#     axes[0].set_title("Loss por Época")
#     axes[0].set_xlabel("Época")
#     axes[0].set_ylabel("Loss")
#     axes[0].legend(fontsize=7)
#     axes[0].grid(True, alpha=0.3)

#     for i, h in enumerate(histories):
#         axes[1].plot(h.history["accuracy"], label=f"Fold {i+1} Train", alpha=0.7)
#         axes[1].plot(h.history["val_accuracy"], "--", label=f"Fold {i+1} Val", alpha=0.7)
#     axes[1].set_title("Accuracy por Época")
#     axes[1].set_xlabel("Época")
#     axes[1].set_ylabel("Accuracy")
#     axes[1].legend(fontsize=7)
#     axes[1].grid(True, alpha=0.3)

#     plt.suptitle(title)
#     plt.tight_layout()
#     plt.show()

# def plot_confusion_matrix(y_true, y_pred, title="Matriz de Confusão"):
#     cm = confusion_matrix(y_true, y_pred)

#     plt.figure(figsize=(6, 5))
#     plt.imshow(cm, cmap="Blues")
#     plt.colorbar()

#     plt.xticks([0, 1], ["Bom (0)", "Defeito (1)"])
#     plt.yticks([0, 1], ["Bom (0)", "Defeito (1)"])
#     plt.xlabel("Predito")
#     plt.ylabel("Real")
#     plt.title(title)

#     for i in range(2):
#         for j in range(2):
#             color = "white" if cm[i, j] > cm.max() / 2 else "black"
#             plt.text(j, i, str(cm[i, j]), ha="center", va="center",
#                      color=color, fontsize=16, fontweight="bold")

#     plt.tight_layout()
#     plt.show()
#     return cm

# def train_fold(build_model_fn, train_paths, train_labels, val_paths, val_labels, fold_num):
#     print(f"\n{'='*50}\nFOLD {fold_num}\n{'='*50}")
#     print(f"Treino: {len(train_paths)} | Val: {len(val_paths)}")

#     ds_train = make_dataset(train_paths, train_labels, shuffle=True)
#     ds_val = make_dataset(val_paths, val_labels, shuffle=False)

#     model, base = build_model_fn()

#     n_pos = int(sum(train_labels))
#     n_neg = int(len(train_labels) - n_pos)
#     class_weight = {
#         0: len(train_labels) / (2 * max(1, n_neg)),
#         1: len(train_labels) / (2 * max(1, n_pos)),
#     }

#     callbacks = [
#         keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
#         keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
#     ]

#     model.compile(
#         optimizer=keras.optimizers.Adam(1e-3),
#         loss="binary_crossentropy",
#         metrics=["accuracy"]
#     )

#     history = model.fit(
#         ds_train,
#         validation_data=ds_val,
#         epochs=EPOCHS,
#         class_weight=class_weight,
#         callbacks=callbacks,
#         verbose=1
#     )
#     return model, history

# def run_training_generic(train_df, test_df, build_model_fn, title="MODEL", threshold=0.5):
#     set_seed(SEED)

#     X_train = train_df["filepath"].astype(str).tolist()
#     y_train = train_df["defeito"].astype(int).tolist()

#     X_test = test_df["filepath"].astype(str).tolist()
#     y_test = test_df["defeito"].astype(int).tolist()

#     print("="*60)
#     print(f"TREINO {title} - 5-FOLD CV")
#     print("="*60)
#     print(f"Treino: {len(X_train)} imagens")
#     print(f"Teste:  {len(X_test)} imagens")
#     print(f"Defeitos treino: {sum(y_train)} ({100*sum(y_train)/len(y_train):.1f}%)")
#     print(f"Defeitos teste:  {sum(y_test)} ({100*sum(y_test)/len(y_test):.1f}%)")

#     skf = StratifiedKFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)

#     histories = []
#     fold_metrics = []

#     # para indexação segura sem virar tensor do TF
#     X_train_arr = np.array(X_train, dtype=object)
#     y_train_arr = np.array(y_train, dtype=int)

#     for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train_arr, y_train_arr), 1):
#         keras.backend.clear_session()
#         gc.collect()

#         train_paths = [X_train_arr[i] for i in tr_idx]
#         train_labels = [int(y_train_arr[i]) for i in tr_idx]
#         val_paths = [X_train_arr[i] for i in va_idx]
#         val_labels = [int(y_train_arr[i]) for i in va_idx]

#         model, history = train_fold(build_model_fn, train_paths, train_labels, val_paths, val_labels, fold)
#         histories.append(history)

#         ds_val = make_dataset(val_paths, val_labels, shuffle=False)
#         y_true, y_prob = collect_predictions(ds_val, model)
#         y_pred = (y_prob >= threshold).astype(int)

#         metrics = {
#             "fold": fold,
#             "f1": f1_score(y_true, y_pred),
#             "precision": precision_score(y_true, y_pred, zero_division=0),
#             "recall": recall_score(y_true, y_pred, zero_division=0),
#             "accuracy": accuracy_score(y_true, y_pred)
#         }
#         fold_metrics.append(metrics)
#         print(f"\nFold {fold} - F1: {metrics['f1']:.4f} | Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f}")

#     final_model = model  # último fold

#     print("\n" + "="*60)
#     print("RESULTADOS CROSS-VALIDATION")
#     print("="*60)

#     df_metrics = pd.DataFrame(fold_metrics)
#     print(df_metrics.to_string(index=False))

#     print("\nMédia ± Std:")
#     for col in ["f1", "precision", "recall", "accuracy"]:
#         mean = df_metrics[col].mean()
#         std = df_metrics[col].std()
#         print(f"  {col.upper():12}: {mean:.4f} ± {std:.4f}")

#     print("\n--- Curvas de Treino ---")
#     plot_training_history(histories, title=f"Curvas - {title}")

#     print("\n" + "="*60)
#     print("AVALIAÇÃO NO CONJUNTO DE TESTE")
#     print("="*60)

#     ds_test = make_dataset(X_test, y_test, shuffle=False)
#     y_test_true, y_test_prob = collect_predictions(ds_test, final_model)
#     y_test_pred = (y_test_prob >= threshold).astype(int)

#     print(f"\nThreshold: {threshold}")
#     print(f"F1-Score:  {f1_score(y_test_true, y_test_pred):.4f}")
#     print(f"Precision: {precision_score(y_test_true, y_test_pred, zero_division=0):.4f}")
#     print(f"Recall:    {recall_score(y_test_true, y_test_pred, zero_division=0):.4f}")
#     print(f"Accuracy:  {accuracy_score(y_test_true, y_test_pred):.4f}")

#     print("\n--- Classification Report ---")
#     print(classification_report(
#         y_test_true, y_test_pred,
#         target_names=["Bom", "Defeito"],
#         zero_division=0
#     ))

#     print("\n--- Matriz de Confusão ---")
#     cm = plot_confusion_matrix(y_test_true, y_test_pred, title=f"Matriz de Confusão - Teste ({title})")

#     return {
#         "model": final_model,
#         "histories": histories,
#         "fold_metrics": df_metrics,
#         "test_predictions": {"y_true": y_test_true, "y_prob": y_test_prob, "y_pred": y_test_pred},
#         "confusion_matrix": cm
#     }
