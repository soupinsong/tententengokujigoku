# [MOD] New file. Runs the experiments E0-E10. Each experiment
# changes exactly ONE condition from E0; split and seed are the same for all.
#
#   python scripts/run_experiments.py              # E0..E5
#   python scripts/run_experiments.py --only E0 E1 E2
#
# Every run writes/replaces one row in results/experiments.csv (numbers come
# straight from p3_2_evaluate.py, nothing is typed by hand).

from pathlib import Path
import sys
import time
import shutil
import argparse

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C
from p2_create_dataset import build_dataset
from p3_train_mlp import train
from p3_2_evaluate import evaluate

BASE = dict(model="mlp", points=C.DEFAULT_POINTS, normalize=True, T=C.SEQ_LENGTH, stride=C.STRIDE,
            augment=True, flip=True, crop=True, epochs=C.EPOCHS, lr=C.LEARNING_RATE, batch=C.BATCH_SIZE,
            seed=C.SEED, use_z=C.USE_Z, extra_labels=None, idle_hands_hidden=False)

EXPERIMENTS = [
    ("E0", "Baseline: professor MLP, 4 classes, upper body 23 pts (no hips), normalized, "
           "off-screen points masked, webcam-crop aug", {}),
    ("E1", "No normalization (raw MediaPipe image coords)", {"normalize": False}),
    ("E2", "LSTM instead of MLP", {"model": "lstm"}),
    ("E3a", "Window length T=10 (0.33 s)", {"T": 10}),
    ("E3b", "Window length T=20 (0.67 s)", {"T": 20}),
    ("E4", "Full body 33 points", {"points": "full"}),
    ("E5", "No horizontal-flip augmentation (other augmentations on)", {"flip": False}),
    ("E6", "Upper body 25 pts incl. hips (exam plan)", {"points": "upper"}),
    ("E7", "No webcam-crop augmentation", {"crop": False}),
    ("E8", "1D CNN over the time axis instead of MLP (exam answer)", {"model": "cnn"}),
    ("E9", "No z coordinate: x, y only (exam answer added z for BETWEEN vs IDLE)", {"use_z": False}),
    # E10 builds on E9 (the best so far), not on E0
    ("E10", "E9 + second DEVIL move (verse 2, hands low) added to training labels",
     {"use_z": False, "extra_labels": "data/labels_extra_devil_verse2.csv"}),
    # E11 builds on E10: the demo showed IDLE with my hands on a DJ controller (below the frame)
    # predicted as ANGEL, because no IDLE training window had the hands out of the frame.
    ("E11", "E10 + IDLE with hands out of the frame (session-1 rest poses + IDLE copies with hidden hands)",
     {"use_z": False, "extra_labels": "data/labels_extra_devil_verse2.csv;data/labels_extra_idle_rest.csv",
      "idle_hands_hidden": True}),
]

COLUMNS = ["exp_id", "description", "model", "n_params", "input_points", "normalize", "T", "stride",
           "augment", "epochs", "lr", "batch", "seed", "train_acc", "val_acc", "test_acc",
           "test_acc_youtube", "test_acc_self", "macro_f1", "notes"]


def data_tag(cfg):
    return (f"{cfg['points']}_{'norm' if cfg['normalize'] else 'raw'}_T{cfg['T']}_s{cfg['stride']}"
            + ("" if cfg["use_z"] else "_noz") + ("_devil2" if cfg["extra_labels"] else "")
            + ("_rest" if cfg["extra_labels"] and "idle_rest" in cfg["extra_labels"] else ""))


def aug_string(cfg):
    if not cfg["augment"]:
        return "none"
    parts = (["flip"] if cfg["flip"] else []) + ["jitter", "rot", "scale"] + (["crop"] if cfg["crop"] else [])
    return "+".join(parts)


def append_row(row):
    path = C.RESULTS_DIR / "experiments.csv"
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    df = df[df["exp_id"] != row["exp_id"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)[COLUMNS]
    order = {e[0]: i for i, e in enumerate(EXPERIMENTS)}
    df = df.sort_values("exp_id", key=lambda s: s.map(lambda x: order.get(x, 99)))
    df.to_csv(path, index=False)


def run(exp_id, desc, change):
    cfg = {**BASE, **change}
    tag = data_tag(cfg)
    print(f"\n{'=' * 70}\n{exp_id}: {desc}\n  {cfg}\n{'=' * 70}")
    t0 = time.time()

    stats_path = C.RESULTS_DIR / "dataset_stats.txt" if exp_id == "E0" else None
    build_dataset(cfg["points"], cfg["normalize"], cfg["T"], cfg["stride"], tag,
                  stats_path=stats_path, verbose=(exp_id == "E0"), use_z=cfg["use_z"],
                  extra_labels=[C.ROOT / x for x in cfg["extra_labels"].split(";")] if cfg["extra_labels"] else None)
    tr = train(tag, cfg["model"], exp_id, cfg["augment"], cfg["flip"], cfg["crop"], cfg["epochs"],
               cfg["lr"], cfg["batch"], cfg["seed"], verbose=False, idle_hands_hidden=cfg["idle_hands_hidden"])
    m = evaluate(exp_id, cfg["model"], tag, tr["history"])

    if exp_id == "E0":   # the demo uses the E0 model by default
        shutil.copy(tr["ckpt"], C.MODEL_DIR / "best_mlp.pth")

    notes = (f"windows test={m['n_test']} (yt={m['n_test_youtube']}, self={m['n_test_self']}); "
             f"best_epoch={tr['best_epoch']}/{tr['epochs_run']}; "
             f"class_weight={'yes' if tr['class_weight'] else 'no'}; "
             f"window latency={cfg['T'] / C.TARGET_FPS:.2f}s; "
             f"time={time.time() - t0:.0f}s")
    append_row({
        "exp_id": exp_id, "description": desc, "model": cfg["model"], "n_params": tr["n_params"],
        "input_points": len(C.POINT_SETS[cfg["points"]]), "normalize": cfg["normalize"],
        "T": cfg["T"], "stride": cfg["stride"], "augment": aug_string(cfg),
        "epochs": tr["epochs_run"], "lr": cfg["lr"], "batch": cfg["batch"], "seed": cfg["seed"],
        **{k: round(m[k], 4) for k in ["train_acc", "val_acc", "test_acc", "test_acc_youtube",
                                        "test_acc_self", "macro_f1"]},
        "notes": notes,
    })


def update_readme():
    """Copy results/experiments.csv into the README table (between the markers)."""
    readme = ROOT / "README.md"
    path = C.RESULTS_DIR / "experiments.csv"
    if not readme.exists() or not path.exists():
        return
    df = pd.read_csv(path)
    cols = ["exp_id", "description", "model", "n_params", "T", "val_acc", "test_acc",
            "test_acc_youtube", "test_acc_self", "macro_f1"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(
            f"{r[c]:.3f}" if isinstance(r[c], float) and c not in ("lr",) else str(r[c]) for c in cols) + " |")
    table = "\n".join(lines)
    text = readme.read_text(encoding="utf-8")
    a, b = "<!-- RESULTS_TABLE_START -->", "<!-- RESULTS_TABLE_END -->"
    if a in text and b in text:
        text = text.split(a)[0] + a + "\n" + table + "\n" + b + text.split(b)[1]
        readme.write_text(text, encoding="utf-8")
        print("README results table updated.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="experiment ids, e.g. E0 E1 E2")
    a = ap.parse_args()
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    todo = [e for e in EXPERIMENTS if not a.only or e[0] in a.only]
    for exp_id, desc, change in todo:
        run(exp_id, desc, change)
    print(f"\nSaved: {C.RESULTS_DIR / 'experiments.csv'}")
    print(pd.read_csv(C.RESULTS_DIR / "experiments.csv").drop(columns=["description", "notes"]).to_string(index=False))
    update_readme()


if __name__ == "__main__":
    main()
