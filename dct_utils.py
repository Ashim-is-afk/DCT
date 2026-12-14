"""Metrics (numpy only; label 1 = AI-generated = positive) and the shared prediction loop."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from dct_config import DCTConfig
from dct_preprocessing import Degradation, PathDataset, path_collate


def _prep(y_true, scores) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same length")
    return y, s


def roc_auc(y_true, scores) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    y, s = _prep(y_true, scores)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)                  # 1-based rank of last member of each tie group
    avg_rank = upper - (counts - 1) / 2.0
    ranks = avg_rank[inverse]
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true, scores) -> float:
    y, s = _prep(y_true, scores)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y_sorted).sum() / n_pos)


def classification_report(y_true, scores, threshold: float) -> Dict[str, float]:
    """Decision rule: AI (1) if score >= threshold."""
    y, s = _prep(y_true, scores)
    pred = (s >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def div(a, b):
        return float(a) / b if b else float("nan")

    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    precision = div(tp, tp + fp)
    f1 = div(2 * precision * recall, precision + recall) if tp else (0.0 if (tp + fp + fn) else float("nan"))
    return {
        "threshold": float(threshold),
        "n": int(len(y)),
        "accuracy": div(tp + tn, len(y)),
        "balanced_accuracy": float(np.nanmean([recall, specificity])),
        "precision": precision,
        "recall_ai": recall,
        "specificity_real": specificity,
        "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def best_threshold_youden(y_true, scores) -> float:
    """Threshold maximising TPR - FPR (rule: AI if score >= t).  Ties -> closest to 0.5.

    The returned value is the midpoint between the chosen score and the next
    lower distinct score, so it is robust to tiny float differences.
    """
    y, s = _prep(y_true, scores)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    u = np.unique(s)                                   # ascending
    pos_sorted = np.sort(s[y == 1])
    neg_sorted = np.sort(s[y == 0])
    # counts of samples with score >= u[k]
    tpr = (n_pos - np.searchsorted(pos_sorted, u, side="left")) / n_pos
    fpr = (n_neg - np.searchsorted(neg_sorted, u, side="left")) / n_neg
    j = tpr - fpr
    best = np.flatnonzero(j >= j.max() - 1e-12)
    k = int(best[np.argmin(np.abs(u[best] - 0.5))])
    return float(u[k]) if k == 0 else float((u[k] + u[k - 1]) / 2.0)



def roc_curve(y_true, scores):
    """Returns (fpr, tpr, thresholds); a point means 'AI if score >= threshold'."""
    y, s = _prep(y_true, scores)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC curve needs both classes to be present")
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    last_of_group = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]   # ties -> one point
    fpr = np.r_[0.0, fps[last_of_group] / n_neg]
    tpr = np.r_[0.0, tps[last_of_group] / n_pos]
    thr = np.r_[np.inf, s_sorted[last_of_group]]
    return fpr, tpr, thr


def per_class_metrics(rep: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    """Precision / recall / F1 / support for BOTH classes (like sklearn's classification_report)."""
    tp, tn, fp, fn = rep["tp"], rep["tn"], rep["fp"], rep["fn"]

    def div(a, b):
        return a / b if b else float("nan")

    def prf(true_pos, false_pos, false_neg):
        pr, rc = div(true_pos, true_pos + false_pos), div(true_pos, true_pos + false_neg)
        f1 = div(2 * pr * rc, pr + rc) if (pr == pr and rc == rc) else float("nan")
        return {"precision": pr, "recall": rc, "f1": f1, "support": true_pos + false_neg}

    out = {"real": prf(tn, fn, fp), "ai": prf(tp, fp, fn)}
    f1s = [out["real"]["f1"], out["ai"]["f1"]]
    out["macro_avg"] = {
        "precision": float(np.nanmean([out["real"]["precision"], out["ai"]["precision"]])),
        "recall": float(np.nanmean([out["real"]["recall"], out["ai"]["recall"]])),
        "f1": float(np.nanmean(f1s)),
        "support": out["real"]["support"] + out["ai"]["support"],
    }
    return out


def plot_roc(fpr, tpr, auc: float, path, operating_point=None, threshold=None, title="ROC curve"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot(fpr, tpr, lw=2, color="#1f77b4", label=f"DCT branch (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance (AUC = 0.500)")
    if operating_point is not None:
        label = "Operating point" + (f" (threshold {threshold:.2f})" if threshold is not None else "")
        ax.scatter([operating_point[0]], [operating_point[1]], marker="*", s=180, color="red", zorder=5, label=label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate (real images flagged as AI)")
    ax.set_ylabel("True positive rate (AI images detected)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(tn, fp, fn, tp, path, title="Confusion matrix"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    row = cm.sum(axis=1, keepdims=True)
    frac = np.divide(cm, row, out=np.zeros(cm.shape, dtype=np.float64), where=row > 0)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({frac[i, j]:.1%} of row)", ha="center", va="center",
                    color="white" if frac[i, j] > 0.5 else "black", fontsize=11)
    labels = ["Real", "AI-generated"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="fraction of actual class")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


@torch.inference_mode()
def predict_paths(
    model,
    device: torch.device,
    config: DCTConfig,
    paths: Sequence[Path],
    threshold: float = 0.5,
    degradation: Optional[Degradation] = None,
    batch_size: int = 16,
    num_workers: int = 0,
    return_tokens: bool = False,
) -> Tuple[List[Dict], Optional[np.ndarray], List[Tuple[str, str]]]:
    """Rule: AI-generated if P(AI) >= threshold, else Real.

    Returns (predictions, tokens or None, errors). predictions[i] <-> tokens[i]; unreadable images
    are skipped and listed in `errors` as (path, message) - never silently.
    `margin` = P(AI) - threshold (NOT a calibrated confidence); `resized_up` = image was smaller
    than the crop and had to be up-scaled (score less trustworthy).
    """
    model.eval()
    paths = list(paths)
    loader = DataLoader(
        PathDataset(paths, config.crop_size, degradation), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=path_collate, pin_memory=device.type == "cuda",
    )
    preds: List[Dict] = []
    tokens: List[np.ndarray] = []
    errors: List[Tuple[str, str]] = []
    for batch in loader:
        errors.extend((str(paths[i]), msg) for i, msg in batch["bad"])
        if batch["x"] is None:
            continue
        logits, tok = model.forward_with_token(batch["x"].to(device, non_blocking=True))
        logits = logits.float().cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -500, 500)))
        if return_tokens:
            tokens.append(tok.float().cpu().numpy())
        for i, resized, logit, prob in zip(batch["index"], batch["resized_up"], logits, probs):
            preds.append({
                "image": str(paths[i]),
                "probability_ai": float(prob),
                "logit": float(logit),
                "threshold": float(threshold),
                "prediction": "AI-generated" if prob >= threshold else "Real",
                "margin": float(prob - threshold),
                "resized_up": bool(resized),
            })
    tok_arr = np.concatenate(tokens, axis=0) if (return_tokens and tokens) else None
    return preds, tok_arr, errors
