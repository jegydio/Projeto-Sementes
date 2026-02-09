# ============================================================
# Pipeline de Classificação de Defeitos
# - StratifiedGroupKFold (evita vazamento por source_image)
# - Bake-off: EfficientNetV2B0 vs EfficientNetB0 vs ResNet50
# - Tuning: Focal Loss, MixUp, AdamW, TTA, Platt
# - Testes estatísticos completos
# ============================================================

import os
import time
import gc
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import binomtest, wilcoxon
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

# --- Keras/TensorFlow setup ---
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

try:
    keras.config.set_image_data_format("channels_last")
except Exception:
    keras.backend.set_image_data_format("channels_last")


# ==============================================================================
# CONFIGURAÇÕES
# ==============================================================================
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# Paths
BASE_DATA = Path("./projeto_imagens/data")
TRAIN_DIR = BASE_DATA / "img_treino"
TEST_DIR = BASE_DATA / "img_teste"
MODELS_DIR = BASE_DATA / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Modelo
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DROPOUT = 0.25

# Treino
EPOCHS_WARMUP = 6
EPOCHS_FINETUNE = 8
LR_WARMUP = 1e-3
LR_FINETUNE = 1e-5
UNFREEZE_LAST_N = 40

# K-Fold
KFOLDS = 5
INNER_VAL_FRAC_FOR_THR = 0.10
N_BOOT = 2000

# Backbones para comparar
BACKBONES = ["efficientnet_v2_b0", "efficientnet_b0", "resnet50"]

# Tuning do campeão
USE_FOCAL_LOSS = True
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.75

USE_MIXUP = True
MIXUP_ALPHA = 0.2

USE_TTA = True
USE_PLATT_CALIB = True

USE_ADAMW = True
WD_FINETUNE = 1e-5
CLIP_NORM = 1.0


# ==============================================================================
# DATA LOADING (adaptado para DataFrame)
# ==============================================================================
def load_data_from_df(df: pd.DataFrame):
    """
    Carrega paths, labels e groups do DataFrame.
    Espera colunas: filepath, defeito, source_image
    """
    # Converte para listas/arrays Python puros (evita problemas com dtype=object)
    paths = df["filepath"].astype(str).tolist()
    labels = df["defeito"].astype(int).tolist()
    groups = df["source_image"].astype(str).tolist()
    return np.array(paths), np.array(labels, dtype=np.int32), np.array(groups)


def build_ds_from_files(paths, labels, shuffle: bool, augment: bool):
    """Cria tf.data.Dataset a partir de arrays de paths e labels."""
    # Força conversão para lista de strings puras (evita dtype=object do pandas)
    paths_list = [str(p) for p in paths]
    labels_list = [float(l) for l in labels]
    
    # Cria tensores explicitamente
    paths_tensor = tf.constant(paths_list, dtype=tf.string)
    labels_tensor = tf.constant(labels_list, dtype=tf.float32)

    ds = tf.data.Dataset.from_tensor_slices((paths_tensor, labels_tensor))

    def _load(path, y):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img.set_shape(IMG_SIZE + (3,))
        return img, tf.expand_dims(y, -1)

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(1024, seed=SEED, reshuffle_each_iteration=True)

    if augment:
        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# Data augmentation
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="augmentation")


# ==============================================================================
# MIXUP
# ==============================================================================
def _sample_beta(alpha, shape=()):
    if alpha <= 0:
        return tf.constant(1.0, dtype=tf.float32)
    g1 = tf.random.gamma(shape, alpha)
    g2 = tf.random.gamma(shape, alpha)
    return tf.cast(g1 / (g1 + g2), tf.float32)


def _mixup_batch(x, y, alpha):
    bs = tf.shape(x)[0]
    lam = _sample_beta(alpha, ())
    idx = tf.random.shuffle(tf.range(bs))
    x2 = tf.gather(x, idx)
    y2 = tf.gather(y, idx)
    x_mix = lam * x + (1.0 - lam) * x2
    y_mix = lam * y + (1.0 - lam) * y2
    return x_mix, y_mix


def apply_mixup(ds, alpha):
    return ds.map(lambda x, y: _mixup_batch(x, y, alpha),
                  num_parallel_calls=tf.data.AUTOTUNE)


# ==============================================================================
# MÉTRICAS E AVALIAÇÃO
# ==============================================================================
def collect_scores(dataset, model):
    """Coleta labels e probabilidades preditas."""
    ys, ps = [], []
    for x, y in dataset:
        p = model.predict(x, verbose=0).reshape(-1)
        ys.append(y.numpy().reshape(-1))
        ps.append(p)
    return np.concatenate(ys), np.concatenate(ps)


def collect_scores_tta(dataset, model):
    """Coleta scores com TTA (flip horizontal)."""
    ys, ps = [], []
    for x, y in dataset:
        p0 = model.predict(x, verbose=0)
        p1 = model.predict(tf.image.flip_left_right(x), verbose=0)
        p = 0.5 * (p0 + p1)
        ys.append(y.numpy().reshape(-1))
        ps.append(p.reshape(-1))
    return np.concatenate(ys), np.concatenate(ps)


def best_threshold_f1(y_true, y_score):
    """Encontra threshold que maximiza F1."""
    ts = np.linspace(0.01, 0.99, 400)
    best_t, best_f1 = 0.5, -1.0
    eps = 1e-12
    for t in ts:
        pred = (y_score >= t).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        fn = np.sum((y_true == 1) & (pred == 0))
        prec = tp / (tp + fp + eps)
        rec = tp / (tp + fn + eps)
        f1 = 2 * prec * rec / (prec + rec + eps)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t), float(best_f1)


def confusion_matrix_np(y_true, y_pred):
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.array([[tn, fp], [fn, tp]])


def precision_recall_f1_np(y_true, y_pred):
    eps = 1e-12
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)
    return float(precision), float(recall), float(f1), float(acc)


def auc_tf(y_true, y_score, curve="ROC"):
    m = keras.metrics.AUC(curve=curve)
    m.update_state(y_true, y_score)
    return float(m.result().numpy())


# ==============================================================================
# TESTES ESTATÍSTICOS
# ==============================================================================
def mcnemar_test(y_true, y_pred_A, y_pred_B):
    y_true = np.asarray(y_true).astype(int)
    y_pred_A = np.asarray(y_pred_A).astype(int)
    y_pred_B = np.asarray(y_pred_B).astype(int)
    b = int(np.sum((y_pred_A != y_true) & (y_pred_B == y_true)))
    c = int(np.sum((y_pred_A == y_true) & (y_pred_B != y_true)))
    p = binomtest(min(b, c), n=b + c, p=0.5, alternative="two-sided").pvalue if (b + c) > 0 else 1.0
    return {"b": b, "c": c, "p_value": float(p)}


def permutation_pvalue_auc(y_true, y_score, curve="PR", n_perm=2000, seed=SEED):
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    obs = auc_tf(y_true, y_score, curve=curve)
    null = []
    for _ in range(n_perm):
        y_perm = rng.permutation(y_true)
        null.append(auc_tf(y_perm, y_score, curve=curve))
    null = np.array(null)
    p = (np.sum(np.abs(null - null.mean()) >= abs(obs - null.mean())) + 1) / (len(null) + 1)
    return float(obs), float(p)


def brier_score(y_true, y_prob):
    return float(np.mean((np.asarray(y_true) - np.asarray(y_prob)) ** 2))


def calibration_intercept_slope(y_true, y_prob, eps=1e-7):
    from sklearn.linear_model import LogisticRegression
    p = np.clip(np.asarray(y_prob).astype(float), eps, 1 - eps)
    x = np.log(p / (1 - p)).reshape(-1, 1)
    y = np.asarray(y_true).astype(int)
    lr = LogisticRegression(solver="lbfgs")
    lr.fit(x, y)
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def reliability_bins(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(y_prob, bins) - 1
    obs, pred, counts = [], [], []
    N = len(y_true)
    for b in range(n_bins):
        m = (idx == b)
        if m.any():
            obs.append(y_true[m].mean())
            pred.append(y_prob[m].mean())
            counts.append(int(m.sum()))
        else:
            obs.append(np.nan)
            pred.append(np.nan)
            counts.append(0)
    obs = np.array(obs)
    pred = np.array(pred)
    counts = np.array(counts)
    valid = counts > 0
    ece = np.sum((counts[valid] / N) * np.abs(obs[valid] - pred[valid])) if N > 0 else np.nan
    return bins, obs, pred, counts, float(ece)


def decision_curve(y_true, y_prob, thresholds=np.linspace(0.01, 0.99, 99)):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    N = len(y_true)
    prev = y_true.mean()
    out = []
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        TP = np.sum((pred == 1) & (y_true == 1))
        FP = np.sum((pred == 1) & (y_true == 0))
        NB_model = (TP / N) - (FP / N) * (t / (1 - t))
        NB_all = prev - (1 - prev) * (t / (1 - t))
        NB_none = 0.0
        out.append((t, NB_model, NB_all, NB_none))
    return np.array(out)


def wilcoxon_on_folds(sumA, sumB, key="F1_val"):
    a = np.array([fr[key] for fr in sumA["folds"]], dtype=float)
    b = np.array([fr[key] for fr in sumB["folds"]], dtype=float)
    stat, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return {"stat": float(stat), "p_value": float(p), "meanA": float(a.mean()), "meanB": float(b.mean())}


# ==============================================================================
# BOOTSTRAP
# ==============================================================================
def bootstrap_metric_ci(y_true, y_score, metric_fn, n_boot=2000, alpha=0.05, seed=SEED):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        stats.append(metric_fn(y_true[idx], y_score[idx]))
    stats = np.array(stats)
    lo = np.quantile(stats, alpha / 2)
    hi = np.quantile(stats, 1 - alpha / 2)
    return float(stats.mean()), float(lo), float(hi)


def f1_at_fixed_thr(y_true, y_score, thr):
    y_pred = (y_score >= thr).astype(int)
    return precision_recall_f1_np(y_true, y_pred)[2]


def paired_bootstrap_test(y_true, scoreA, scoreB, metric_fn, n_boot=2000, seed=SEED):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    deltas = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        mA = metric_fn(y_true[idx], scoreA[idx])
        mB = metric_fn(y_true[idx], scoreB[idx])
        deltas.append(mA - mB)
    deltas = np.array(deltas)
    delta_mean = float(deltas.mean())
    p = float((np.sum(np.abs(deltas) >= abs(delta_mean)) + 1) / (len(deltas) + 1))
    return delta_mean, p


# ==============================================================================
# PLATT SCALING
# ==============================================================================
def _logit(p, eps=1e-7):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def platt_fit(y_true, p_prob):
    from sklearn.linear_model import LogisticRegression
    X = _logit(p_prob).reshape(-1, 1)
    y = np.asarray(y_true).astype(int)
    lr = LogisticRegression(solver="lbfgs")
    lr.fit(X, y)
    return float(lr.intercept_[0]), float(lr.coef_[0][0])


def platt_apply(p_prob, intercept, slope):
    z = intercept + slope * _logit(p_prob)
    return 1.0 / (1.0 + np.exp(-z))


# ==============================================================================
# PLOTS
# ==============================================================================
def plot_training_curves(histories, model_name):
    keys = ["loss", "val_loss", "pr_auc", "val_pr_auc"]
    merged = {k: [] for k in keys}
    for h in histories:
        for k, v in h.history.items():
            if k in merged:
                merged[k].extend(v)

    if merged["loss"]:
        epochs = range(1, len(merged["loss"]) + 1)
        plt.figure(figsize=(10, 4))

        plt.subplot(1, 2, 1)
        plt.plot(epochs, merged["loss"], label="train")
        plt.plot(epochs, merged["val_loss"], label="val")
        plt.xlabel("Época")
        plt.ylabel("Loss")
        plt.title(f"Loss - {model_name}")
        plt.grid(True)
        plt.legend()

        if merged["pr_auc"]:
            plt.subplot(1, 2, 2)
            plt.plot(epochs, merged["pr_auc"], label="train")
            plt.plot(epochs, merged["val_pr_auc"], label="val")
            plt.xlabel("Época")
            plt.ylabel("PR AUC")
            plt.title(f"PR AUC - {model_name}")
            plt.grid(True)
            plt.legend()

        plt.tight_layout()
        plt.show()


def plot_test_curves(y_test, p_test, cm, model_name, roc_auc, pr_auc):
    def roc_curve_np(y_true, y_score, steps=400):
        eps = 1e-12
        thr = np.linspace(0, 1, steps)
        tpr, fpr = [], []
        for t in thr:
            pred = (y_score >= t).astype(int)
            tp = np.sum((pred == 1) & (y_true == 1))
            fp = np.sum((pred == 1) & (y_true == 0))
            fn = np.sum((y_true == 1) & (pred == 0))
            tn = np.sum((y_true == 0) & (pred == 0))
            tpr.append(tp / (tp + fn + eps))
            fpr.append(fp / (fp + tn + eps))
        return np.array(fpr), np.array(tpr)

    def pr_curve_np(y_true, y_score, steps=400):
        eps = 1e-12
        thr = np.linspace(0, 1, steps)
        prec, rec = [], []
        for t in thr:
            pred = (y_score >= t).astype(int)
            tp = np.sum((pred == 1) & (y_true == 1))
            fp = np.sum((pred == 1) & (y_true == 0))
            fn = np.sum((y_true == 1) & (pred == 0))
            precision = tp / (tp + fp + eps)
            recall = tp / (tp + fn + eps)
            prec.append(precision)
            rec.append(recall)
        return np.array(rec), np.array(prec)

    fpr, tpr = roc_curve_np(y_test, p_test)
    rec, prec = pr_curve_np(y_test, p_test)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], '--')
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].set_title(f"ROC - {model_name}")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(rec, prec, label=f"AUC={pr_auc:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"PR - {model_name}")
    axes[1].grid(True)
    axes[1].legend()

    im = axes[2].imshow(cm, interpolation='nearest', cmap='Blues')
    axes[2].set_title(f"Confusion Matrix - {model_name}")
    plt.colorbar(im, ax=axes[2])
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["bom", "defeito"])
    axes[2].set_yticklabels(["bom", "defeito"])
    thr_viz = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, format(cm[i, j], 'd'),
                         ha="center", va="center",
                         color="white" if cm[i, j] > thr_viz else "black")
    axes[2].set_ylabel("True")
    axes[2].set_xlabel("Pred")

    plt.tight_layout()
    plt.show()


def plot_reliability_curve(y_true, y_prob, n_bins=10, title="Reliability"):
    bins, obs, pred, counts, ece = reliability_bins(y_true, y_prob, n_bins)
    centers = 0.5 * (bins[:-1] + bins[1:])
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], '--', label="Perfeita")
    m = ~np.isnan(obs)
    plt.plot(centers[m], obs[m], marker='o', label="Observado")
    plt.xlabel("Probabilidade prevista")
    plt.ylabel("Frequência observada")
    plt.title(f"{title} | ECE={ece:.3f}")
    plt.grid(True)
    plt.legend()
    plt.show()
    return ece


def plot_decision_curve(y_true, y_prob, title="Decision Curve"):
    dca = decision_curve(y_true, y_prob)
    t = dca[:, 0]
    plt.figure(figsize=(8, 5))
    plt.plot(t, dca[:, 1], label="Modelo")
    plt.plot(t, dca[:, 2], label="Tratar todos")
    plt.plot(t, dca[:, 3], label="Tratar nenhum")
    plt.xlabel("Limiar")
    plt.ylabel("Benefício líquido")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()
    return dca


# ==============================================================================
# BACKBONES
# ==============================================================================
def get_backbone(name, input_shape):
    name = name.lower()
    h, w, c = input_shape
    base_in = keras.Input(shape=(h, w, 3))

    if name == "efficientnet_v2_b0":
        from tensorflow.keras.applications.efficientnet_v2 import EfficientNetV2B0
        base = EfficientNetV2B0(
            include_top=False,
            include_preprocessing=True,
            weights="imagenet",
            input_tensor=base_in,
        )
        return base, "EfficientNetV2B0", True

    if name == "efficientnet_b0":
        from tensorflow.keras.applications.efficientnet import EfficientNetB0
        base = EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_tensor=base_in,
        )
        return base, "EfficientNetB0", False

    if name == "resnet50":
        from tensorflow.keras.applications import ResNet50
        base = ResNet50(
            include_top=False,
            weights="imagenet",
            input_tensor=base_in,
        )
        return base, "ResNet50", False

    raise ValueError(f"Backbone desconhecido: {name}")


def build_model(backbone_key):
    inputs = keras.Input(shape=IMG_SIZE + (3,), name="image")
    x = inputs

    base, nice_name, has_preproc = get_backbone(backbone_key, IMG_SIZE + (3,))

    if not has_preproc:
        x = layers.Rescaling(1. / 255)(x)

    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name=f"clf_{nice_name}")
    return model, base, nice_name


# ==============================================================================
# FOCAL LOSS
# ==============================================================================
def binary_focal_loss(gamma=2.0, alpha=0.25, eps=1e-7):
    def _loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), eps, 1.0 - eps)
        ce_pos = -tf.math.log(y_pred)
        ce_neg = -tf.math.log(1.0 - y_pred)
        pt_pos = y_pred
        pt_neg = 1.0 - y_pred
        loss_pos = alpha * tf.pow(1.0 - pt_pos, gamma) * ce_pos * y_true
        loss_neg = (1 - alpha) * tf.pow(1.0 - pt_neg, gamma) * ce_neg * (1.0 - y_true)
        return tf.reduce_mean(loss_pos + loss_neg)
    return _loss


# ==============================================================================
# CLASS WEIGHTS
# ==============================================================================
def class_weight_from_labels(labels):
    labels = np.array(labels)
    pos = (labels == 1).sum()
    neg = (labels == 0).sum()
    total = pos + neg
    return {0: total / (2.0 * max(1, neg)), 1: total / (2.0 * max(1, pos))}


# ==============================================================================
# STRATIFIED HOLDOUT (para separar threshold selection)
# ==============================================================================
def stratified_holdout(train_idx, labels, val_frac=0.1, seed=SEED):
    labels = np.array(labels)
    rng = np.random.RandomState(seed)
    inner_val = []
    for cls in np.unique(labels[train_idx]):
        cls_idx = train_idx[labels[train_idx] == cls].copy()
        rng.shuffle(cls_idx)
        k = max(1, int(round(len(cls_idx) * val_frac)))
        inner_val.extend(cls_idx[:k].tolist())
    inner_val = np.array(sorted(inner_val))
    inner_train = np.setdiff1d(train_idx, inner_val)
    return inner_train, inner_val


# ==============================================================================
# TREINO BASELINE (para bake-off justo)
# ==============================================================================
def train_baseline(train_ds, val_ds, base, model, nice_name, class_weight):
    metrics = [
        keras.metrics.BinaryAccuracy(name="acc"),
        keras.metrics.AUC(name="roc_auc"),
        keras.metrics.AUC(name="pr_auc", curve="PR"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
    ]

    ckpt = str(MODELS_DIR / f"{nice_name}_tmp.keras")
    cbs = [
        keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_pr_auc", mode="max", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=2, min_lr=1e-6)
    ]

    # Warm-up
    base.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(LR_WARMUP),
                  loss="binary_crossentropy", metrics=metrics)
    h1 = model.fit(train_ds, epochs=EPOCHS_WARMUP, validation_data=val_ds,
                   class_weight=class_weight, callbacks=cbs, verbose=2)

    # Fine-tune
    base.trainable = True
    for layer in base.layers[:-UNFREEZE_LAST_N]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(LR_FINETUNE),
                  loss="binary_crossentropy", metrics=metrics)
    h2 = model.fit(train_ds, epochs=EPOCHS_FINETUNE, validation_data=val_ds,
                   class_weight=class_weight, callbacks=cbs, verbose=2)

    best = keras.models.load_model(ckpt)
    try:
        os.remove(ckpt)
    except:
        pass
    return best, [h1, h2]


# ==============================================================================
# TREINO TUNED (para campeão)
# ==============================================================================
def train_tuned(train_ds, val_ds, base, model, nice_name, class_weight):
    # MixUp
    train_ds_eff = apply_mixup(train_ds, MIXUP_ALPHA) if USE_MIXUP else train_ds

    # Loss
    if USE_FOCAL_LOSS:
        loss_fn = binary_focal_loss(gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA)
        cw_for_fit = None
    else:
        loss_fn = "binary_crossentropy"
        cw_for_fit = class_weight

    metrics = [
        keras.metrics.BinaryAccuracy(name="acc"),
        keras.metrics.AUC(name="roc_auc"),
        keras.metrics.AUC(name="pr_auc", curve="PR"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
    ]

    ckpt = str(MODELS_DIR / f"{nice_name}_tuned_tmp.keras")
    cbs = [
        keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_pr_auc", mode="max", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=2, min_lr=1e-6)
    ]

    # Warm-up
    base.trainable = False
    opt_warm = keras.optimizers.Adam(learning_rate=LR_WARMUP, clipnorm=CLIP_NORM)
    model.compile(optimizer=opt_warm, loss=loss_fn, metrics=metrics)
    h1 = model.fit(train_ds_eff, epochs=EPOCHS_WARMUP, validation_data=val_ds,
                   class_weight=cw_for_fit, callbacks=cbs, verbose=2)

    # Fine-tune
    base.trainable = True
    for layer in base.layers[:-UNFREEZE_LAST_N]:
        layer.trainable = False

    if USE_ADAMW:
        opt_fine = keras.optimizers.AdamW(learning_rate=LR_FINETUNE, weight_decay=WD_FINETUNE, clipnorm=CLIP_NORM)
    else:
        opt_fine = keras.optimizers.Adam(learning_rate=LR_FINETUNE, clipnorm=CLIP_NORM)

    model.compile(optimizer=opt_fine, loss=loss_fn, metrics=metrics)
    h2 = model.fit(train_ds_eff, epochs=EPOCHS_FINETUNE, validation_data=val_ds,
                   class_weight=cw_for_fit, callbacks=cbs, verbose=2)

    best = keras.models.load_model(ckpt, compile=False)
    try:
        os.remove(ckpt)
    except:
        pass
    return best, [h1, h2]


# ==============================================================================
# TREINO/EVAL POR FOLD
# ==============================================================================
def train_eval_fold(backbone_key, x_paths, y_labels, train_idx, val_idx):
    keras.backend.clear_session()
    gc.collect()

    inner_train_idx, thr_idx = stratified_holdout(train_idx, y_labels,
                                                   val_frac=INNER_VAL_FRAC_FOR_THR, seed=SEED)

    ds_train = build_ds_from_files(x_paths[inner_train_idx], y_labels[inner_train_idx],
                                   shuffle=True, augment=True)
    ds_thr = build_ds_from_files(x_paths[thr_idx], y_labels[thr_idx],
                                 shuffle=False, augment=False)
    ds_val = build_ds_from_files(x_paths[val_idx], y_labels[val_idx],
                                 shuffle=False, augment=False)

    class_weight = class_weight_from_labels(y_labels[inner_train_idx])

    try:
        model, base, nice = build_model(backbone_key)
    except Exception as e:
        print(f"[skip] {backbone_key}: {e}")
        return None

    print(f"\n[{nice}] Fold: {len(inner_train_idx)} treino / {len(thr_idx)} thr / {len(val_idx)} val")
    best, histories = train_baseline(ds_train, ds_thr, base, model, nice, class_weight)

    # Threshold no conjunto interno
    y_thr, p_thr = collect_scores(ds_thr, best)
    thr, f1_thr = best_threshold_f1(y_thr, p_thr)

    # Avalia no val
    y_val, p_val = collect_scores(ds_val, best)
    y_pred = (p_val >= thr).astype(int)
    prec, rec, f1, acc = precision_recall_f1_np(y_val, y_pred)
    roc_auc = auc_tf(y_val, p_val, "ROC")
    pr_auc = auc_tf(y_val, p_val, "PR")
    cm = confusion_matrix_np(y_val, y_pred)

    return {
        "backbone": nice,
        "thr_selected": thr,
        "F1_val": f1,
        "Precision_val": prec,
        "Recall_val": rec,
        "Acc_val": acc,
        "ROC_AUC_val": roc_auc,
        "PR_AUC_val": pr_auc,
        "CM_val": cm,
        "y_val": y_val,
        "p_val": p_val
    }


# ==============================================================================
# MAIN
# ==============================================================================
def run_pipeline(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Executa o pipeline completo.

    Args:
        train_df: DataFrame com colunas [filepath, defeito, source_image]
        test_df: DataFrame com colunas [filepath, defeito, source_image]
    """
    print("=" * 60)
    print("PIPELINE DE CLASSIFICAÇÃO DE DEFEITOS")
    print("=" * 60)

    # Carrega dados
    x_train, y_train, groups_train = load_data_from_df(train_df)
    x_test, y_test, _ = load_data_from_df(test_df)

    print(f"\n[Dados] Treino: {len(x_train)} | Teste: {len(x_test)}")
    print(f"[Treino] Defeitos: {y_train.sum()} ({100*y_train.mean():.1f}%)")
    print(f"[Teste]  Defeitos: {y_test.sum()} ({100*y_test.mean():.1f}%)")

    # StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=KFOLDS, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(x_train, y_train, groups_train))

    backbone_cv_summary = {}

    # === BAKE-OFF ===
    print("\n" + "=" * 60)
    print("FASE 1: BAKE-OFF (K-Fold CV)")
    print("=" * 60)

    start_all = time.time()
    for bk in BACKBONES:
        t0 = time.time()
        fold_results = []

        for k, (tr_idx, va_idx) in enumerate(splits, start=1):
            print(f"\n{'='*20} {bk} | Fold {k}/{KFOLDS} {'='*20}")
            res = train_eval_fold(bk, x_train, y_train, tr_idx, va_idx)
            if res is not None:
                fold_results.append(res)

        if not fold_results:
            print(f"[{bk}] Sem resultados.")
            continue

        # Agregação
        def _agg(key):
            return np.array([fr[key] for fr in fold_results], dtype=float)

        agg = {
            "backbone": fold_results[0]["backbone"],
            "F1_val_mean": float(_agg("F1_val").mean()),
            "F1_val_std": float(_agg("F1_val").std()),
            "PR_AUC_val_mean": float(_agg("PR_AUC_val").mean()),
            "PR_AUC_val_std": float(_agg("PR_AUC_val").std()),
            "ROC_AUC_val_mean": float(_agg("ROC_AUC_val").mean()),
            "ROC_AUC_val_std": float(_agg("ROC_AUC_val").std()),
        }
        backbone_cv_summary[bk] = {"folds": fold_results, "agg": agg}

        print(f"\n[{agg['backbone']}] Concluído em {time.time()-t0:.1f}s")
        print(f"  F1: {agg['F1_val_mean']:.4f} ± {agg['F1_val_std']:.4f}")
        print(f"  PR_AUC: {agg['PR_AUC_val_mean']:.4f} ± {agg['PR_AUC_val_std']:.4f}")
        print(f"  ROC_AUC: {agg['ROC_AUC_val_mean']:.4f} ± {agg['ROC_AUC_val_std']:.4f}")

    print(f"\nTempo total CV: {time.time()-start_all:.1f}s")

    # Ranking
    if not backbone_cv_summary:
        raise RuntimeError("Nenhum backbone foi treinado.")

    ranked = sorted(backbone_cv_summary.keys(),
                    key=lambda b: backbone_cv_summary[b]["agg"]["F1_val_mean"], reverse=True)

    print("\n" + "=" * 60)
    print("RESUMO K-FOLD (ordenado por F1)")
    print("=" * 60)
    for b in ranked:
        a = backbone_cv_summary[b]["agg"]
        print(f"{a['backbone']:>18} | F1={a['F1_val_mean']:.4f}±{a['F1_val_std']:.4f} "
              f"| PR={a['PR_AUC_val_mean']:.4f} | ROC={a['ROC_AUC_val_mean']:.4f}")

    BEST_KEY = ranked[0]
    best_nice = backbone_cv_summary[BEST_KEY]["folds"][0]["backbone"]
    print(f"\n>>> CAMPEÃO: {best_nice}")

    # === TREINO FINAL DO CAMPEÃO ===
    print("\n" + "=" * 60)
    print(f"FASE 2: TREINO FINAL DO CAMPEÃO ({best_nice}) COM TUNING")
    print("=" * 60)

    idx_all = np.arange(len(x_train))
    tr_idx, thr_idx = stratified_holdout(idx_all, y_train, val_frac=INNER_VAL_FRAC_FOR_THR, seed=SEED)

    ds_train_full = build_ds_from_files(x_train[tr_idx], y_train[tr_idx], shuffle=True, augment=True)
    ds_thr_full = build_ds_from_files(x_train[thr_idx], y_train[thr_idx], shuffle=False, augment=False)
    ds_test = build_ds_from_files(x_test, y_test, shuffle=False, augment=False)

    cw_full = class_weight_from_labels(y_train[tr_idx])
    model, base, nice = build_model(BEST_KEY)

    print(f"\nTreino: {len(tr_idx)} | Threshold: {len(thr_idx)} | Teste: {len(x_test)}")

    best_final, h_final = train_tuned(ds_train_full, ds_thr_full, base, model, nice, cw_full)

    # Threshold + calibração
    if USE_TTA:
        y_thr, p_thr_raw = collect_scores_tta(ds_thr_full, best_final)
    else:
        y_thr, p_thr_raw = collect_scores(ds_thr_full, best_final)

    pl_interc, pl_slope = None, None
    if USE_PLATT_CALIB:
        try:
            pl_interc, pl_slope = platt_fit(y_thr, p_thr_raw)
            p_thr = platt_apply(p_thr_raw, pl_interc, pl_slope)
            print(f"\n[Platt] intercept={pl_interc:.4f}, slope={pl_slope:.4f}")
        except Exception as e:
            print(f"[warn] Platt não aplicado: {e}")
            p_thr = p_thr_raw
    else:
        p_thr = p_thr_raw

    best_thr, _ = best_threshold_f1(y_thr, p_thr)

    # === AVALIAÇÃO NO TESTE ===
    print("\n" + "=" * 60)
    print("FASE 3: AVALIAÇÃO NO TESTE")
    print("=" * 60)

    if USE_TTA:
        y_te, p_te_raw = collect_scores_tta(ds_test, best_final)
    else:
        y_te, p_te_raw = collect_scores(ds_test, best_final)

    if USE_PLATT_CALIB and pl_interc is not None:
        p_te = platt_apply(p_te_raw, pl_interc, pl_slope)
    else:
        p_te = p_te_raw

    y_pred_te = (p_te >= best_thr).astype(int)
    prec, rec, f1, acc = precision_recall_f1_np(y_te, y_pred_te)
    roc_auc = auc_tf(y_te, p_te, "ROC")
    pr_auc = auc_tf(y_te, p_te, "PR")
    cm = confusion_matrix_np(y_te, y_pred_te)

    print(f"\nModelo: {nice}")
    print(f"Threshold: {best_thr:.3f}")
    print(f"F1: {f1:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")

    # Plots
    plot_test_curves(y_te, p_te, cm, nice, roc_auc, pr_auc)

    # === BOOTSTRAP CI ===
    print("\n" + "-" * 40)
    print("Bootstrap CI (95%)")
    print("-" * 40)

    mean_roc, lo_roc, hi_roc = bootstrap_metric_ci(y_te, p_te,
                                                    lambda y, s: auc_tf(y, s, "ROC"), n_boot=N_BOOT)
    mean_pr, lo_pr, hi_pr = bootstrap_metric_ci(y_te, p_te,
                                                 lambda y, s: auc_tf(y, s, "PR"), n_boot=N_BOOT)
    mean_f1, lo_f1, hi_f1 = bootstrap_metric_ci(y_te, p_te,
                                                 lambda y, s: f1_at_fixed_thr(y, s, best_thr), n_boot=N_BOOT)

    print(f"ROC AUC: {mean_roc:.4f} ({lo_roc:.4f} - {hi_roc:.4f})")
    print(f"PR AUC:  {mean_pr:.4f} ({lo_pr:.4f} - {hi_pr:.4f})")
    print(f"F1:      {mean_f1:.4f} ({lo_f1:.4f} - {hi_f1:.4f})")

    # === PERMUTATION TEST ===
    print("\n" + "-" * 40)
    print("Permutation Test (vs acaso)")
    print("-" * 40)

    obs_pr, p_pr = permutation_pvalue_auc(y_te, p_te, curve="PR", n_perm=2000)
    obs_roc, p_roc = permutation_pvalue_auc(y_te, p_te, curve="ROC", n_perm=2000)
    print(f"PR AUC = {obs_pr:.4f} | p = {p_pr:.4g}")
    print(f"ROC AUC = {obs_roc:.4f} | p = {p_roc:.4g}")

    # === CALIBRAÇÃO ===
    print("\n" + "-" * 40)
    print("Calibração")
    print("-" * 40)

    brier = brier_score(y_te, p_te)
    try:
        interc, slope = calibration_intercept_slope(y_te, p_te)
    except:
        interc, slope = np.nan, np.nan

    ece = plot_reliability_curve(y_te, p_te, title=f"Reliability - {nice}")

    print(f"Brier Score: {brier:.6f}")
    print(f"Intercept: {interc:.4f}")
    print(f"Slope: {slope:.4f}")
    print(f"ECE: {ece:.4f}")

    # === DECISION CURVE ===
    dca = plot_decision_curve(y_te, p_te, title=f"DCA - {nice}")

    # === WILCOXON (se tiver V2B0 e ResNet50) ===
    if "efficientnet_v2_b0" in backbone_cv_summary and "resnet50" in backbone_cv_summary:
        print("\n" + "-" * 40)
        print("Wilcoxon (V2B0 vs ResNet50)")
        print("-" * 40)

        res_f1 = wilcoxon_on_folds(backbone_cv_summary["efficientnet_v2_b0"],
                                   backbone_cv_summary["resnet50"], key="F1_val")
        res_pr = wilcoxon_on_folds(backbone_cv_summary["efficientnet_v2_b0"],
                                   backbone_cv_summary["resnet50"], key="PR_AUC_val")

        print(f"F1: V2B0={res_f1['meanA']:.4f} vs ResNet={res_f1['meanB']:.4f} | p={res_f1['p_value']:.4g}")
        print(f"PR: V2B0={res_pr['meanA']:.4f} vs ResNet={res_pr['meanB']:.4f} | p={res_pr['p_value']:.4g}")

    # === MCNEMAR (campeão vs runner-up) ===
    if len(ranked) > 1:
        print("\n" + "-" * 40)
        print("McNemar (Campeão vs Runner-up)")
        print("-" * 40)

        RUNNER_KEY = ranked[1]
        model_ru, base_ru, nice_ru = build_model(RUNNER_KEY)
        best_ru, _ = train_baseline(ds_train_full, ds_thr_full, base_ru, model_ru, nice_ru, cw_full)

        y_te_ru, p_te_ru = collect_scores(ds_test, best_ru)
        y_pred_ru = (p_te_ru >= best_thr).astype(int)

        res_mcn = mcnemar_test(y_te, y_pred_te, y_pred_ru)
        print(f"Mesmo threshold (t={best_thr:.3f}): b={res_mcn['b']} c={res_mcn['c']} | p={res_mcn['p_value']:.4g}")

    # === SALVAR MODELO ===
    model_path = MODELS_DIR / f"{nice}_final.keras"
    best_final.save(model_path)
    print(f"\n>>> Modelo salvo: {model_path}")

    # === RESUMO FINAL ===
    print("\n" + "=" * 60)
    print("INTERPRETAÇÃO DOS RESULTADOS")
    print("=" * 60)

    def signif(p):
        return "significativa (p<0.05)" if p < 0.05 else "não significativa (p≥0.05)"

    print(f"""
- Bootstrap CI: PR AUC {mean_pr:.3f} ({lo_pr:.3f}-{hi_pr:.3f}), 
  ROC AUC {mean_roc:.3f} ({lo_roc:.3f}-{hi_roc:.3f}), 
  F1 {mean_f1:.3f} ({lo_f1:.3f}-{hi_f1:.3f})

- Permutation test: PR AUC p={p_pr:.3g}, ROC AUC p={p_roc:.3g}
  → Evidência {"contra" if (p_pr < 0.05 and p_roc < 0.05) else "parcial contra"} o acaso

- Calibração: Brier={brier:.4f}, ECE={ece:.3f}
  (intercept≈0 e slope≈1 são desejáveis)

- Threshold ótimo: {best_thr:.3f}
""")

    return {
        "best_model": best_final,
        "best_backbone": nice,
        "threshold": best_thr,
        "metrics": {
            "f1": f1, "precision": prec, "recall": rec,
            "pr_auc": pr_auc, "roc_auc": roc_auc
        },
        "cv_summary": backbone_cv_summary,
        "platt": {"intercept": pl_interc, "slope": pl_slope} if pl_interc else None
    }


# ==============================================================================
# EXECUÇÃO
# ==============================================================================
if __name__ == "__main__":
    # Exemplo de uso:
    # 1. Carregue seu df_data_labels
    # 2. Faça o split train/test
    # 3. Chame run_pipeline(train_df, test_df)

    print("Para executar, use:")
    print("  results = run_pipeline(train_df, test_df)")
