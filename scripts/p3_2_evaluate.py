# [MOD] New file. Step 3-2: evaluate a trained model once on train / val / test.
#
# Saves to results/:
#   confusion_matrix_{exp}.png        rows = true, columns = predicted
#   classification_report_{exp}.txt   per-class precision / recall / F1 (test)
#   curves_{exp}.png                  train / val loss and accuracy per epoch
#   errors_{exp}.csv                  misclassified test windows (video_id, time, true, pred, probs)
#   history_{exp}.csv                 raw numbers behind the curves
#
# Usage: python scripts/p3_2_evaluate.py --exp-id E0 --model mlp --tag default

from pathlib import Path
import sys
import json
import argparse

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C
from p3_train_mlp import build_model

RESULTS = C.RESULTS_DIR
RESULTS.mkdir(parents=True, exist_ok=True)


def predict(model, X, batch=256):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logits = model(torch.from_numpy(X[i:i + batch]).float())
            probs.append(torch.softmax(logits, dim=1).numpy())   # softmax only for reporting
    return np.concatenate(probs) if probs else np.zeros((0, len(C.CLASSES)), dtype=np.float32)


def acc(y, p):
    return float((y == p).mean()) if len(y) else float("nan")


def plot_confusion(y, p, path, title):
    labels = list(range(len(C.CLASSES)))
    cm = confusion_matrix(y, p, labels=labels)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(C.CLASSES)
    ax.set_yticklabels(C.CLASSES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    thr = cm.max() / 2 if cm.max() else 0.5
    for i in labels:
        for j in labels:
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm


def plot_curves(history, path, title):
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(h["epoch"], h["train_loss"], label="train")
    axes[0].plot(h["epoch"], h["val_loss"], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Loss")
    axes[1].plot(h["epoch"], h["train_acc"], label="train (augmented)")
    axes[1].plot(h["epoch"], h["val_acc"], label="val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Accuracy")
    for a in axes:
        a.grid(alpha=0.3)
        a.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(exp_id, model_type, tag, history=None, verbose=True):
    data_dir = C.DATASET_DIR / tag
    with open(C.MODEL_DIR / f"{exp_id}_{model_type}.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    model = build_model(model_type, cfg["seq_length"], cfg["n_features"])
    model.load_state_dict(torch.load(C.MODEL_DIR / f"{exp_id}_{model_type}.pth",
                                     map_location="cpu", weights_only=True))

    out = {}
    for s in ["train", "val", "test"]:
        X, y = np.load(data_dir / f"X_{s}.npy"), np.load(data_dir / f"y_{s}.npy")
        pr = predict(model, X)
        out[s] = (y, pr.argmax(1) if len(pr) else np.zeros(0, int), pr)

    y_te, p_te, pr_te = out["test"]
    meta_te = pd.read_csv(data_dir / "meta_test.csv")
    src = meta_te["source"].values if len(meta_te) else np.array([])

    m = {
        "train_acc": acc(out["train"][0], out["train"][1]),   # clean (no augmentation), best checkpoint
        "val_acc": acc(out["val"][0], out["val"][1]),
        "test_acc": acc(y_te, p_te),
        "test_acc_youtube": acc(y_te[src == "youtube"], p_te[src == "youtube"]) if len(src) else float("nan"),
        "test_acc_self": acc(y_te[src == "self_s2"], p_te[src == "self_s2"]) if len(src) else float("nan"),
        # macro F1 over the classes that appear in the test labels or predictions
        "macro_f1": float(f1_score(y_te, p_te, labels=sorted(set(y_te) | set(p_te)), average="macro",
                                   zero_division=0)) if len(y_te) else float("nan"),
        "n_test": int(len(y_te)),
        "n_test_youtube": int((src == "youtube").sum()) if len(src) else 0,
        "n_test_self": int((src == "self_s2").sum()) if len(src) else 0,
    }

    if len(y_te):
        plot_confusion(y_te, p_te, RESULTS / f"confusion_matrix_{exp_id}.png",
                       f"{exp_id} ({model_type.upper()}) - test set")
        for name, mask in [("youtube", src == "youtube"), ("self", src == "self_s2")]:
            if mask.any():
                plot_confusion(y_te[mask], p_te[mask], RESULTS / f"confusion_matrix_{exp_id}_{name}.png",
                               f"{exp_id} - test ({'YouTube, unseen people' if name == 'youtube' else 'self, session 2'})")
        present = sorted(set(y_te) | set(p_te))        # classes that occur in this test set
        rep = classification_report(y_te, p_te, labels=present,
                                    target_names=[C.CLASSES[i] for i in present], digits=3, zero_division=0)
        header = (f"{exp_id} ({model_type}) - test set classification report\n"
                  f"test windows: {m['n_test']} (youtube {m['n_test_youtube']}, self_s2 {m['n_test_self']})\n"
                  f"accuracy all={m['test_acc']:.4f} youtube={m['test_acc_youtube']:.4f} "
                  f"self={m['test_acc_self']:.4f} macro_f1={m['macro_f1']:.4f}\n\n")
        (RESULTS / f"classification_report_{exp_id}.txt").write_text(header + rep, encoding="utf-8")

        wrong = p_te != y_te
        err = meta_te.loc[wrong, ["video_id", "source", "start_sec", "end_sec"]].copy()
        err["true"] = [C.CLASSES[i] for i in y_te[wrong]]
        err["pred"] = [C.CLASSES[i] for i in p_te[wrong]]
        err["p_pred"] = pr_te[wrong].max(1).round(4)
        for k, c in enumerate(C.CLASSES):
            err[f"p_{c}"] = pr_te[wrong, k].round(4)
        err.to_csv(RESULTS / f"errors_{exp_id}.csv", index=False)

    if history:
        pd.DataFrame(history).to_csv(RESULTS / f"history_{exp_id}.csv", index=False)
        plot_curves(history, RESULTS / f"curves_{exp_id}.png", f"{exp_id} ({model_type.upper()})")

    if verbose:
        print(f"[{exp_id}] " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                         for k, v in m.items()))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", default="E0")
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--tag", default="default")
    a = ap.parse_args()
    hist_path = RESULTS / f"history_{a.exp_id}.csv"
    hist = pd.read_csv(hist_path).to_dict("records") if hist_path.exists() else None
    evaluate(a.exp_id, a.model, a.tag, hist)
