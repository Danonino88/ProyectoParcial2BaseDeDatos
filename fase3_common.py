# -*- coding: utf-8 -*-
"""
fase3_common.py

Utilidades SIN scikit-learn para:
- imputación con mediana aprendida SOLO en train
- estandarización aprendida SOLO en train
- Regresión Logística binaria/multiclase
- Red Neuronal MLP con backpropagation + Adam
- métricas
- PCA manual
- gráficas

XGBoost se utiliza por medio de la librería oficial `xgboost`
en los scripts específicos, SIN usar sklearn.
"""

import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


EPS = 1e-9


# ============================================================
# PREPROCESAMIENTO
# ============================================================

def fit_imputer_scaler(X):
    X = np.asarray(X, dtype=np.float32)
    med = np.nanmedian(X, axis=0)
    med[~np.isfinite(med)] = 0.0

    Xi = np.where(np.isfinite(X), X, med)
    mu = Xi.mean(axis=0)
    sd = Xi.std(axis=0)
    sd[sd < 1e-8] = 1.0

    return med.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def transform_imputer_scaler(X, med, mu, sd):
    X = np.asarray(X, dtype=np.float32)
    X = np.where(np.isfinite(X), X, med)
    return ((X - mu) / sd).astype(np.float32)


# ============================================================
# PCA MANUAL
# ============================================================

def fit_pca(X_train):
    X = np.asarray(X_train, dtype=np.float64)
    cov = np.cov(X, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)

    idx = np.argsort(vals)[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]

    total = vals.sum()
    ratio = vals / total if total > 0 else np.zeros_like(vals)

    return vecs, vals, ratio


def transform_pca(X, components, n_components):
    return np.asarray(X, dtype=np.float64) @ components[:, :n_components]


# ============================================================
# MÉTRICAS
# ============================================================

def confusion_matrix_manual(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for a, p in zip(y_true, y_pred):
        cm[int(a), int(p)] += 1
    return cm


def precision_recall_f1_from_cm(cm):
    n = cm.shape[0]
    precision = []
    recall = []
    f1 = []

    for k in range(n):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp

        p = tp / (tp + fp + EPS)
        r = tp / (tp + fn + EPS)
        f = 2 * p * r / (p + r + EPS)

        precision.append(p)
        recall.append(r)
        f1.append(f)

    return (
        np.asarray(precision),
        np.asarray(recall),
        np.asarray(f1),
    )


def classification_metrics(y_true, y_pred, n_classes):
    cm = confusion_matrix_manual(y_true, y_pred, n_classes)
    p, r, f = precision_recall_f1_from_cm(cm)

    accuracy = np.trace(cm) / max(1, cm.sum())

    return {
        "accuracy": float(accuracy),
        "precision_per_class": p,
        "recall_per_class": r,
        "f1_per_class": f,
        "macro_f1": float(np.mean(f)),
        "cm": cm,
    }


def binary_pr_curve(y_true, prob):
    y_true = np.asarray(y_true, dtype=np.int8)
    prob = np.asarray(prob, dtype=np.float64)

    order = np.argsort(-prob)
    y = y_true[order]

    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)

    total_pos = max(1, int(np.sum(y == 1)))

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / total_pos

    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])

    # AP / PR-AUC por suma escalonada.
    auc = float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))

    return recall, precision, auc


def binary_rates_at_threshold(y_true, prob, threshold):
    pred = (prob >= threshold).astype(np.int8)

    tp = int(np.sum((y_true == 1) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))

    recall = tp / (tp + fn + EPS)
    precision = tp / (tp + fp + EPS)
    fpr = fp / (fp + tn + EPS)

    return {
        "threshold": float(threshold),
        "recall": float(recall),
        "precision": float(precision),
        "fpr": float(fpr),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def choose_operating_threshold(y_val, prob_val, min_recall=0.80, max_fpr=0.015):
    candidates = np.linspace(0.01, 0.99, 197)

    valid = []
    all_rows = []

    for t in candidates:
        row = binary_rates_at_threshold(y_val, prob_val, t)
        all_rows.append(row)

        if row["recall"] >= min_recall and row["fpr"] <= max_fpr:
            valid.append(row)

    if valid:
        # De los que cumplen: mayor precisión, luego menor FPR, luego mayor umbral.
        valid.sort(
            key=lambda r: (
                r["precision"],
                -r["fpr"],
                r["threshold"],
            ),
            reverse=True,
        )
        chosen = valid[0]
        chosen["constraint_met"] = True
    else:
        # Si ninguno cumple, priorizamos Recall>=80 y FPR lo más cercano posible.
        feasible_recall = [r for r in all_rows if r["recall"] >= min_recall]

        if feasible_recall:
            chosen = min(
                feasible_recall,
                key=lambda r: (r["fpr"], -r["precision"]),
            )
        else:
            chosen = max(
                all_rows,
                key=lambda r: (r["recall"], r["precision"]),
            )

        chosen["constraint_met"] = False

    return chosen, all_rows


def binary_auc_rank(y_true, score):
    """ROC-AUC manual por rangos; útil para capacidad discriminante univariada."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(score, dtype=np.float64)

    mask = np.isfinite(s)
    y = y[mask]
    s = s[mask]

    pos = np.sum(y == 1)
    neg = np.sum(y == 0)

    if pos == 0 or neg == 0:
        return float("nan")

    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)

    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[order[j]] == s[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos = ranks[y == 1].sum()
    auc = (sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)

    return float(auc)


# ============================================================
# REGRESIÓN LOGÍSTICA MANUAL
# ============================================================

def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def train_logistic_binary(
    X,
    y,
    max_iter=250,
    lr=0.05,
    l2=1e-4,
    batch_size=65536,
    seed=42,
):
    n, d = X.shape
    rng = np.random.default_rng(seed)

    w = np.zeros(d, dtype=np.float64)
    b = 0.0

    pos = max(1, int(np.sum(y == 1)))
    neg = max(1, int(np.sum(y == 0)))
    w_pos = n / (2.0 * pos)
    w_neg = n / (2.0 * neg)

    losses = []

    for it in range(1, max_iter + 1):
        if n <= batch_size:
            idx = np.arange(n)
        else:
            idx = rng.choice(n, batch_size, replace=False)

        xb = X[idx].astype(np.float64, copy=False)
        yb = y[idx].astype(np.float64, copy=False)

        p = sigmoid(xb @ w + b)

        sw = np.where(yb == 1, w_pos, w_neg)
        err = (p - yb) * sw

        gw = xb.T @ err / len(idx) + l2 * w
        gb = float(np.mean(err))

        w -= lr * gw
        b -= lr * gb

        if it == 1 or it % 10 == 0 or it == max_iter:
            pp = np.clip(p, EPS, 1 - EPS)
            loss = -np.mean(
                sw * (yb * np.log(pp) + (1 - yb) * np.log(1 - pp))
            ) + 0.5 * l2 * np.sum(w * w)
            losses.append((it, float(loss)))

    return {"w": w, "b": b, "losses": losses}


def predict_logistic_binary(model, X):
    return sigmoid(np.asarray(X, dtype=np.float64) @ model["w"] + model["b"])


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -35, 35))
    return e / np.sum(e, axis=1, keepdims=True)


def train_logistic_multiclass(
    X,
    y,
    n_classes=3,
    max_iter=250,
    lr=0.05,
    l2=1e-4,
    batch_size=65536,
    seed=42,
):
    n, d = X.shape
    rng = np.random.default_rng(seed)

    W = np.zeros((d, n_classes), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)

    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    class_w = n / (n_classes * np.maximum(counts, 1))

    losses = []

    for it in range(1, max_iter + 1):
        if n <= batch_size:
            idx = np.arange(n)
        else:
            idx = rng.choice(n, batch_size, replace=False)

        xb = X[idx].astype(np.float64, copy=False)
        yb = y[idx]

        probs = softmax(xb @ W + b)
        Y = np.eye(n_classes)[yb]

        sw = class_w[yb][:, None]
        err = (probs - Y) * sw

        gW = xb.T @ err / len(idx) + l2 * W
        gb = np.mean(err, axis=0)

        W -= lr * gW
        b -= lr * gb

        if it == 1 or it % 10 == 0 or it == max_iter:
            picked = np.clip(probs[np.arange(len(yb)), yb], EPS, 1)
            loss = -np.mean(class_w[yb] * np.log(picked))
            loss += 0.5 * l2 * np.sum(W * W)
            losses.append((it, float(loss)))

    return {"W": W, "b": b, "losses": losses}


def predict_logistic_multiclass(model, X):
    return softmax(np.asarray(X, dtype=np.float64) @ model["W"] + model["b"])


# ============================================================
# RED NEURONAL MLP MANUAL
# ============================================================

def relu(x):
    return np.maximum(x, 0)


def relu_grad(x):
    return (x > 0).astype(np.float64)


def xavier(rng, fan_in, fan_out):
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


def _adam_update(param, grad, m, v, t, lr, beta1=.9, beta2=.999):
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * (grad * grad)

    mh = m / (1 - beta1 ** t)
    vh = v / (1 - beta2 ** t)

    param -= lr * mh / (np.sqrt(vh) + 1e-8)

    return param, m, v


def nn_predict_binary(model, X, batch_size=131072):
    out = np.empty(len(X), dtype=np.float64)

    for start in range(0, len(X), batch_size):
        xb = X[start:start + batch_size].astype(np.float64, copy=False)

        z1 = xb @ model["W1"] + model["b1"]
        a1 = relu(z1)
        z2 = a1 @ model["W2"] + model["b2"]
        a2 = relu(z2)
        z3 = a2 @ model["W3"] + model["b3"]

        out[start:start + len(xb)] = sigmoid(z3[:, 0])

    return out


def nn_predict_multiclass(model, X, batch_size=131072):
    out = np.empty((len(X), model["W3"].shape[1]), dtype=np.float64)

    for start in range(0, len(X), batch_size):
        xb = X[start:start + batch_size].astype(np.float64, copy=False)

        z1 = xb @ model["W1"] + model["b1"]
        a1 = relu(z1)
        z2 = a1 @ model["W2"] + model["b2"]
        a2 = relu(z2)
        z3 = a2 @ model["W3"] + model["b3"]

        out[start:start + len(xb)] = softmax(z3)

    return out


def _binary_loss(y, p, class_w):
    p = np.clip(p, EPS, 1 - EPS)
    sw = class_w[y.astype(int)]
    return float(
        -np.mean(sw * (y * np.log(p) + (1 - y) * np.log(1 - p)))
    )


def _multiclass_loss(y, probs, class_w):
    picked = np.clip(probs[np.arange(len(y)), y], EPS, 1)
    return float(-np.mean(class_w[y] * np.log(picked)))


def detect_overfit_epoch(train_losses, val_losses, patience=3):
    """
    Inicio de sobreajuste:
    primera época de una secuencia >= patience en la que:
    - train_loss sigue disminuyendo
    - val_loss permanece por encima del mejor valor previo
    """
    best_val = float("inf")

    for i in range(len(val_losses)):
        if val_losses[i] < best_val:
            best_val = val_losses[i]

        if i + 1 >= patience:
            start = i - patience + 1

            train_decreasing = all(
                train_losses[j] < train_losses[j - 1]
                for j in range(start + 1, i + 1)
            )

            val_above_best = all(
                val_losses[j] > min(val_losses[:j])
                for j in range(start, i + 1)
                if j > 0
            )

            if train_decreasing and val_above_best:
                return start + 1  # épocas empiezan en 1

    return None


def train_mlp_binary(
    X_train,
    y_train,
    X_val,
    y_val,
    hidden1=32,
    hidden2=16,
    lr=0.001,
    batch_size=8192,
    min_epochs=50,
    max_epochs=150,
    patience=12,
    seed=42,
):
    rng = np.random.default_rng(seed)

    n, d = X_train.shape

    model = {
        "W1": xavier(rng, d, hidden1),
        "b1": np.zeros(hidden1),
        "W2": xavier(rng, hidden1, hidden2),
        "b2": np.zeros(hidden2),
        "W3": xavier(rng, hidden2, 1),
        "b3": np.zeros(1),
    }

    m = {k: np.zeros_like(v) for k, v in model.items()}
    v = {k: np.zeros_like(vv) for k, vv in model.items()}

    counts = np.bincount(y_train.astype(int), minlength=2).astype(float)
    class_w = n / (2 * np.maximum(counts, 1))

    train_losses = []
    val_losses = []

    best_val = float("inf")
    no_improve = 0
    step = 0

    # Para millones de filas no barajamos una copia gigante:
    # usamos índices permutados reproducibles por época.
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(n)

        epoch_loss_sum = 0.0
        epoch_rows = 0

        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]

            xb = X_train[idx].astype(np.float64, copy=False)
            yb = y_train[idx].astype(np.float64, copy=False)

            z1 = xb @ model["W1"] + model["b1"]
            a1 = relu(z1)
            z2 = a1 @ model["W2"] + model["b2"]
            a2 = relu(z2)
            z3 = a2 @ model["W3"] + model["b3"]
            p = sigmoid(z3[:, 0])

            sw = class_w[yb.astype(int)]
            dz3 = ((p - yb) * sw / len(yb))[:, None]

            gW3 = a2.T @ dz3
            gb3 = dz3.sum(axis=0)

            da2 = dz3 @ model["W3"].T
            dz2 = da2 * relu_grad(z2)

            gW2 = a1.T @ dz2
            gb2 = dz2.sum(axis=0)

            da1 = dz2 @ model["W2"].T
            dz1 = da1 * relu_grad(z1)

            gW1 = xb.T @ dz1
            gb1 = dz1.sum(axis=0)

            grads = {
                "W1": gW1, "b1": gb1,
                "W2": gW2, "b2": gb2,
                "W3": gW3, "b3": gb3,
            }

            step += 1

            for k in model:
                model[k], m[k], v[k] = _adam_update(
                    model[k], grads[k], m[k], v[k], step, lr
                )

            batch_loss = _binary_loss(yb, p, class_w)
            epoch_loss_sum += batch_loss * len(yb)
            epoch_rows += len(yb)

        train_loss = epoch_loss_sum / max(1, epoch_rows)
        val_prob = nn_predict_binary(model, X_val)
        val_loss = _binary_loss(y_val.astype(float), val_prob, class_w)

        train_losses.append(float(train_loss))
        val_losses.append(float(val_loss))

        print(
            f"Época {epoch:3d} | train_loss={train_loss:.6f} "
            f"| val_loss={val_loss:.6f}"
        )

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= min_epochs and no_improve >= patience:
            break

    best_epoch = int(np.argmin(val_losses) + 1)
    overfit_epoch = detect_overfit_epoch(train_losses, val_losses, patience=3)

    return model, {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "best_epoch": best_epoch,
        "overfit_epoch": overfit_epoch,
    }


def train_mlp_multiclass(
    X_train,
    y_train,
    X_val,
    y_val,
    n_classes=3,
    hidden1=48,
    hidden2=24,
    lr=0.001,
    batch_size=8192,
    min_epochs=50,
    max_epochs=150,
    patience=12,
    seed=42,
):
    rng = np.random.default_rng(seed)

    n, d = X_train.shape

    model = {
        "W1": xavier(rng, d, hidden1),
        "b1": np.zeros(hidden1),
        "W2": xavier(rng, hidden1, hidden2),
        "b2": np.zeros(hidden2),
        "W3": xavier(rng, hidden2, n_classes),
        "b3": np.zeros(n_classes),
    }

    m = {k: np.zeros_like(v) for k, v in model.items()}
    v = {k: np.zeros_like(vv) for k, vv in model.items()}

    counts = np.bincount(y_train, minlength=n_classes).astype(float)
    class_w = n / (n_classes * np.maximum(counts, 1))

    train_losses = []
    val_losses = []

    best_val = float("inf")
    no_improve = 0
    step = 0

    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(n)

        epoch_loss_sum = 0.0
        epoch_rows = 0

        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]

            xb = X_train[idx].astype(np.float64, copy=False)
            yb = y_train[idx]

            z1 = xb @ model["W1"] + model["b1"]
            a1 = relu(z1)
            z2 = a1 @ model["W2"] + model["b2"]
            a2 = relu(z2)
            z3 = a2 @ model["W3"] + model["b3"]
            probs = softmax(z3)

            Y = np.eye(n_classes)[yb]
            sw = class_w[yb][:, None]

            dz3 = (probs - Y) * sw / len(yb)

            gW3 = a2.T @ dz3
            gb3 = dz3.sum(axis=0)

            da2 = dz3 @ model["W3"].T
            dz2 = da2 * relu_grad(z2)

            gW2 = a1.T @ dz2
            gb2 = dz2.sum(axis=0)

            da1 = dz2 @ model["W2"].T
            dz1 = da1 * relu_grad(z1)

            gW1 = xb.T @ dz1
            gb1 = dz1.sum(axis=0)

            grads = {
                "W1": gW1, "b1": gb1,
                "W2": gW2, "b2": gb2,
                "W3": gW3, "b3": gb3,
            }

            step += 1

            for k in model:
                model[k], m[k], v[k] = _adam_update(
                    model[k], grads[k], m[k], v[k], step, lr
                )

            batch_loss = _multiclass_loss(yb, probs, class_w)
            epoch_loss_sum += batch_loss * len(yb)
            epoch_rows += len(yb)

        train_loss = epoch_loss_sum / max(1, epoch_rows)

        val_prob = nn_predict_multiclass(model, X_val)
        val_loss = _multiclass_loss(y_val, val_prob, class_w)

        train_losses.append(float(train_loss))
        val_losses.append(float(val_loss))

        print(
            f"Época {epoch:3d} | train_loss={train_loss:.6f} "
            f"| val_loss={val_loss:.6f}"
        )

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            no_improve = 0
        else:
            no_improve += 1

        if epoch >= min_epochs and no_improve >= patience:
            break

    best_epoch = int(np.argmin(val_losses) + 1)
    overfit_epoch = detect_overfit_epoch(train_losses, val_losses, patience=3)

    return model, {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "best_epoch": best_epoch,
        "overfit_epoch": overfit_epoch,
    }


# ============================================================
# GRÁFICAS
# ============================================================

def plot_confusion_matrix(cm, labels, title, output):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels)
    plt.yticks(ticks, labels)

    threshold = cm.max() / 2.0 if cm.size else 0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
            )

    plt.ylabel("Clase real")
    plt.xlabel("Clase predicha")
    plt.tight_layout()
    plt.savefig(output, dpi=170, bbox_inches="tight")
    plt.close()


def plot_losses(history, title, output):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")

    if history.get("best_epoch") is not None:
        plt.axvline(
            history["best_epoch"],
            linestyle="--",
            label=f"Mejor época: {history['best_epoch']}",
        )

    if history.get("overfit_epoch") is not None:
        plt.axvline(
            history["overfit_epoch"],
            linestyle=":",
            label=f"Inicio sobreajuste: {history['overfit_epoch']}",
        )

    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=.25)
    plt.tight_layout()
    plt.savefig(output, dpi=170, bbox_inches="tight")
    plt.close()


def plot_pr_curves(curves, output):
    plt.figure(figsize=(8, 6))

    for name, (recall, precision, auc) in curves.items():
        plt.plot(recall, precision, label=f"{name} (PR-AUC={auc:.4f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Curvas Precision-Recall")
    plt.legend()
    plt.grid(alpha=.25)
    plt.tight_layout()
    plt.savefig(output, dpi=170, bbox_inches="tight")
    plt.close()
