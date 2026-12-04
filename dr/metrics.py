import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)

CLASS_NAMES = ["anoDR", "bmildDR", "cmoderateDR", "dsevereDR", "eproDR"]


def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(5))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred) * 100),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred) * 100),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0) * 100),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0) * 100),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "per_class": {CLASS_NAMES[i]: {"precision": float(p[i]), "recall(=per-class acc)": float(r[i]),
                                       "f1": float(f[i]), "support": int(s[i])} for i in labels},
        "confusion_matrix": cm.tolist(),
    }
