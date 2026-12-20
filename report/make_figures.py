# Builds the report figures from saved results and checkpoints (no training).
from pathlib import Path
import sys, json, shutil
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import config as C
from p3_train_mlp import build_model
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#222222", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

# Figure: test accuracy per experiment (YouTube vs me)
d = pd.read_csv(C.RESULTS_DIR / "experiments.csv")
order = ["E0", "E1", "E2", "E3a", "E3b", "E4", "E5", "E6", "E7", "E8", "E9", "E10"]
short = {"E0": "E0 baseline (MLP)", "E1": "E1 no normalization", "E2": "E2 LSTM", "E3a": "E3a T = 10",
         "E3b": "E3b T = 20", "E4": "E4 full body 33 pts", "E5": "E5 no mirroring", "E6": "E6 25 pts with hips",
         "E7": "E7 no webcam crop", "E8": "E8 1D CNN", "E9": "E9 no z (x, y only) - final", "E10": "E10 E9 + verse-2 DEVIL"}
d = d.set_index("exp_id").loc[order]
y = np.arange(len(order))[::-1]
fig, ax = plt.subplots(figsize=(7.2, 4.9))
h = 0.36
ax.barh(y + h / 2, d.test_acc_youtube * 100, h - 0.04, color=BLUE, label="Test (YouTube, unseen people)")
ax.barh(y - h / 2, d.test_acc_self * 100, h - 0.04, color=ORANGE, label="Test (me, session 2)")
for yi, (a, b) in zip(y, zip(d.test_acc_youtube, d.test_acc_self)):
    ax.text(a * 100 + 0.8, yi + h / 2, f"{a*100:.1f}", va="center", fontsize=7.5, color=INK)
    ax.text(b * 100 + 0.8, yi - h / 2, f"{b*100:.1f}", va="center", fontsize=7.5, color=INK)
ax.axvline(d.loc["E0", "test_acc_self"] * 100, color=ORANGE, lw=0.8, ls=":")
ax.axvline(d.loc["E0", "test_acc_youtube"] * 100, color=BLUE, lw=0.8, ls=":")
ax.set_yticks(y); ax.set_yticklabels([short[e] for e in order], color=INK)
ax.set_xlim(40, 95); ax.set_xlabel("Test accuracy (%)")
ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
ax.set_title("Test accuracy of every experiment (dotted lines: E0)", color=INK, fontsize=10, loc="left", pad=22)
fig.tight_layout(); fig.savefig(FIG / "experiments_test_acc.png", dpi=200); plt.close(fig)

# Figure: confusion matrices E0 vs E9, split by test source
def predict(exp, model_type="mlp"):
    cfg = json.load(open(C.MODEL_DIR / f"{exp}_{model_type}.json"))
    m = build_model(model_type, cfg["seq_length"], cfg["n_features"])
    m.load_state_dict(torch.load(C.MODEL_DIR / f"{exp}_{model_type}.pth", map_location="cpu", weights_only=True)); m.eval()
    dd = C.DATASET_DIR / cfg["dataset_tag"]
    X, yt = np.load(dd / "X_test.npy"), np.load(dd / "y_test.npy")
    src = pd.read_csv(dd / "meta_test.csv")["source"].values
    with torch.no_grad():
        p = m(torch.from_numpy(X).float()).argmax(1).numpy()
    return yt, p, src
fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.6))
for col, exp in enumerate(["E0", "E9"]):
    yt, p, src = predict(exp)
    for row, (sname, lab) in enumerate([("youtube", "YouTube"), ("self_s2", "me")]):
        mk = src == sname
        cm = confusion_matrix(yt[mk], p[mk], labels=range(4))
        ax = axes[row, col]
        ax.imshow(cm, cmap="Blues", vmin=0)
        thr = cm.max() / 2
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > thr else INK)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(C.CLASSES, fontsize=7.5); ax.set_yticklabels(C.CLASSES, fontsize=7.5)
        acc = (yt[mk] == p[mk]).mean() * 100
        ax.set_title(f"{exp} {'(x, y, z)' if exp == 'E0' else '(x, y only)'} - Test ({lab}): {acc:.1f}%", fontsize=9, color=INK)
        if col == 0: ax.set_ylabel("True class")
        if row == 1: ax.set_xlabel("Predicted class")
fig.tight_layout(); fig.savefig(FIG / "confusion_E0_vs_E9.png", dpi=200); plt.close(fig)

for e in ["E0", "E9"]:
    shutil.copy(C.RESULTS_DIR / f"curves_{e}.png", FIG / f"curves_{e}.png")
print("figures ->", FIG)
