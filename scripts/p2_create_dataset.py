
# Step 2: keypoints + segment labels -> windowed dataset.
#
# [MOD] The original version used one class per folder and a random
# per-class video split. YouTube challenge videos contain the whole dance, so
# one video has several classes. We now read:
#   data/labels.csv  video_id,source,person,start_sec,end_sec,label
#   data/split.csv   video_id,split          (train / val / test, per video)
# and cut windows only inside labelled segments.
#
# Output (data/dataset/<tag>/):
#   X_{train,val,test}.npy  (N, SEQ_LENGTH, P*C) float32   (same layout as the original (N, 30, 99))
#   y_{train,val,test}.npy  (N,) int64
#   meta_{split}.csv        one row per window (video_id, source, person, start_sec, ...)
#   labels.json, dataset_info.json, dataset_stats.txt
#
# Usage:  python scripts/p2_create_dataset.py [--points upper|full] [--no-normalize] [--T 30] [--stride 5]

from pathlib import Path
import sys
import json
import math
import argparse
from collections import Counter

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C
from utils.pose_features import load_keypoints, build_features, count_low_visibility, resample

INPUT_DIR = C.RAW_KEYPOINT_DIR
OUTPUT_DIR = C.DATASET_DIR

SEQ_LENGTH = C.SEQ_LENGTH     # professor default 30
STRIDE = C.STRIDE             # [MOD] 15 -> 2 (moves last 0.5-1.5 s; more windows per segment)
VAL_RATIO = C.VAL_RATIO
SEED = C.SEED

VALID_SOURCES = {"youtube", "self_s1", "self_s2"}
VALID_SPLITS = {"train", "val", "test"}


# ---------------------------------------------------------------
# CSV loading and checks
# ---------------------------------------------------------------
def load_tables(extra_labels=None):
    labels = pd.read_csv(C.LABELS_CSV, comment="#", skipinitialspace=True)
    if extra_labels:   # [MOD] extra label rows for one experiment (E10, E11)
        files = extra_labels if isinstance(extra_labels, (list, tuple)) else [extra_labels]
        labels = pd.concat([labels] + [pd.read_csv(f, comment="#", skipinitialspace=True) for f in files],
                           ignore_index=True)
    split = pd.read_csv(C.SPLIT_CSV, comment="#", skipinitialspace=True)
    for col in ["video_id", "source", "person", "label"]:
        labels[col] = labels[col].astype(str).str.strip()
    split["video_id"] = split["video_id"].astype(str).str.strip()
    split["split"] = split["split"].astype(str).str.strip().str.lower()

    bad_lbl = set(labels["label"]) - set(C.CLASSES)
    assert not bad_lbl, f"Unknown labels in labels.csv: {bad_lbl}"
    bad_src = set(labels["source"]) - VALID_SOURCES
    assert not bad_src, f"Unknown source in labels.csv: {bad_src} (use {VALID_SOURCES})"
    bad_split = set(split["split"]) - VALID_SPLITS
    assert not bad_split, f"Unknown split in split.csv: {bad_split}"
    assert split["video_id"].is_unique, "split.csv: a video_id appears twice"
    assert (labels["end_sec"] > labels["start_sec"]).all(), "labels.csv: end_sec must be > start_sec"

    missing = sorted(set(labels["video_id"]) - set(split["video_id"]))
    assert not missing, f"Videos in labels.csv but not in split.csv: {missing}"

    # Segments of one video must not overlap (otherwise a window gets two labels)
    for vid, g in labels.groupby("video_id"):
        g = g.sort_values("start_sec")
        overlap = (g["start_sec"].values[1:] < g["end_sec"].values[:-1])
        assert not overlap.any(), f"labels.csv: overlapping segments in {vid}"
        assert g["person"].nunique() == 1 and g["source"].nunique() == 1, \
            f"labels.csv: {vid} has more than one person/source"
    return labels, split


def choose_val(split, labels, rng):
    """[MOD] If split.csv has no 'val' rows, move ~VAL_RATIO of the train videos
    to val (video-level), trying seeded shuffles until val and train both
    contain every class (like the original split_video_paths, but across classes)."""
    if (split["split"] == "val").any():
        return split
    train_ids = sorted(split.loc[split["split"] == "train", "video_id"])
    if len(train_ids) < 2:
        raise ValueError("Need at least two train videos to make a validation split.")
    cls_of = labels.groupby("video_id")["label"].apply(set).to_dict()
    all_cls = set().union(*[cls_of.get(v, set()) for v in train_ids])
    n_val = min(max(1, round(len(train_ids) * VAL_RATIO)), len(train_ids) - 1)

    best, best_score = None, -1
    for _ in range(500):
        ids = list(train_ids)
        rng.shuffle(ids)
        val, tr = ids[:n_val], ids[n_val:]
        val_cls = set().union(*[cls_of.get(v, set()) for v in val])
        tr_cls = set().union(*[cls_of.get(v, set()) for v in tr])
        score = len(val_cls) + (len(tr_cls) == len(all_cls)) * 100
        if score > best_score:
            best, best_score = val, score
        if val_cls == all_cls and tr_cls == all_cls:
            break
    split = split.copy()
    split.loc[split["video_id"].isin(best), "split"] = "val"
    return split


def check_leakage(split, labels):
    """Video-level and person-level separation (no leakage between splits)."""
    info = labels.drop_duplicates("video_id").set_index("video_id")[["source", "person"]]
    df = split.join(info, on="video_id").dropna(subset=["person"])

    ids = {s: set(df.loc[df["split"] == s, "video_id"]) for s in VALID_SPLITS}
    assert not (ids["train"] & ids["val"]), "Leak: video in train and val"
    assert not (ids["train"] & ids["test"]), "Leak: video in train and test"
    assert not (ids["val"] & ids["test"]), "Leak: video in val and test"

    trainval_people = set(df.loc[df["split"].isin(["train", "val"]), "person"]) - {"me"}
    test_people = set(df.loc[df["split"] == "test", "person"]) - {"me"}
    assert not (trainval_people & test_people), \
        f"Leak: same person in train/val and test: {trainval_people & test_people}"

    # My own videos: session 1 only in train/val, session 2 only in test
    bad_s1 = df[(df["source"] == "self_s1") & (df["split"] == "test")]
    bad_s2 = df[(df["source"] == "self_s2") & (df["split"] != "test")]
    assert bad_s1.empty, f"Leak: self_s1 videos in test: {list(bad_s1['video_id'])}"
    assert bad_s2.empty, f"Leak: self_s2 videos outside test: {list(bad_s2['video_id'])}"


# ---------------------------------------------------------------
# Windows
# ---------------------------------------------------------------
def create_sequences(feats, miss, fps, start_sec, end_sec, seq_length, stride):
    """[MOD] Cut windows fully inside one labelled segment [start_sec, end_sec).
    Windows crossing a segment boundary are never created. Windows with more
    than MAX_MISSING_RATIO missing frames are dropped.
    feats: (T, P, C) -> list of (start_frame, window (seq_length, P, C)), n_dropped"""
    f0 = int(math.ceil(start_sec * fps))
    f1 = min(int(math.floor(end_sec * fps)), len(feats))   # exclusive
    out, dropped = [], 0
    for start in range(f0, f1 - seq_length + 1, stride):
        if miss[start:start + seq_length].mean() > C.MAX_MISSING_RATIO:
            dropped += 1
            continue
        win = feats[start:start + seq_length]
        if not np.isfinite(win).all():      # whole video undetected -> cannot fill
            dropped += 1
            continue
        out.append((start, win))
    return out, dropped


def build_dataset(points=C.DEFAULT_POINTS, normalize=True, seq_length=SEQ_LENGTH, stride=STRIDE,
                  tag="default", stats_path=None, verbose=True, use_z=None, extra_labels=None):
    # [MOD] use_z can be switched off for experiment E9 (x, y only)
    use_z = C.USE_Z if use_z is None else use_z
    rng = np.random.default_rng(SEED)
    pts = C.POINT_SETS[points]

    labels, split = load_tables(extra_labels)
    split = choose_val(split, labels, rng)
    check_leakage(split, labels)
    split_of = dict(zip(split["video_id"], split["split"]))

    out_dir = OUTPUT_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    data = {s: {"X": [], "y": [], "meta": []} for s in VALID_SPLITS}
    stats = {"videos": [], "skipped_videos": [], "dropped_windows": 0,
             "frames": Counter(), "missing": Counter(), "lowvis": Counter(), "points_total": Counter()}

    for vid, segs in labels.groupby("video_id", sort=True):
        kp = INPUT_DIR / f"{vid}.npy"
        if not kp.exists():
            stats["skipped_videos"].append(vid)
            print(f"  [WARN] no keypoints for {vid} (run p1) -> skipped")
            continue
        raw, meta = load_keypoints(INPUT_DIR, vid)
        feats, miss = build_features(raw, meta, pts, normalize=normalize, use_z=use_z,
                                     min_scale=C.MIN_SHOULDER_WIDTH_PX,
                                     mask_unreliable=C.MASK_UNRELIABLE, vis_threshold=C.VIS_THRESHOLD)
        # [MOD] common frame rate, so a window of T frames is the same duration for every video
        feats, miss = resample(feats, miss, meta["fps"], C.TARGET_FPS)
        if C.MASK_UNRELIABLE:
            feats[:, :, -1] = (feats[:, :, -1] >= 0.5)
            feats[:, :, :-1] *= feats[:, :, -1:]
        fps = C.TARGET_FPS
        src = segs["source"].iloc[0]
        person = segs["person"].iloc[0]
        s = split_of[vid]
        low, tot = count_low_visibility(raw[:, pts], C.VIS_THRESHOLD)
        stats["videos"].append((vid, src, person, s, len(segs)))
        stats["frames"][src] += len(raw)
        stats["missing"][src] += int(miss.sum())
        stats["lowvis"][src] += low
        stats["points_total"][src] += tot

        for _, seg in segs.iterrows():
            wins, dropped = create_sequences(feats, miss, fps, seg["start_sec"],
                                             seg["end_sec"], seq_length, stride)
            stats["dropped_windows"] += dropped
            for start, win in wins:
                data[s]["X"].append(win.reshape(seq_length, -1))
                data[s]["y"].append(C.LABEL_TO_ID[seg["label"]])
                data[s]["meta"].append({
                    "video_id": vid, "source": src, "person": person,
                    "start_frame": start, "start_sec": round(start / fps, 3),
                    "end_sec": round((start + seq_length) / fps, 3),
                    "label": seg["label"],
                })

    n_coords = (3 if use_z else 2) + (1 if C.MASK_UNRELIABLE else 0)
    n_feat = len(pts) * n_coords
    for s in VALID_SPLITS:
        X = np.asarray(data[s]["X"], dtype=np.float32).reshape(-1, seq_length, n_feat)
        y = np.asarray(data[s]["y"], dtype=np.int64)
        np.save(out_dir / f"X_{s}.npy", X)
        np.save(out_dir / f"y_{s}.npy", y)
        pd.DataFrame(data[s]["meta"], columns=["video_id", "source", "person", "start_frame",
                                               "start_sec", "end_sec", "label"]
                     ).to_csv(out_dir / f"meta_{s}.csv", index=False)

    # Window-level leakage check: one video never appears in two splits
    vids = {s: {m["video_id"] for m in data[s]["meta"]} for s in VALID_SPLITS}
    assert not (vids["train"] & vids["val"]) and not (vids["train"] & vids["test"]) \
        and not (vids["val"] & vids["test"]), "Leak at window level"

    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(C.LABEL_TO_ID, f, indent=2, ensure_ascii=False)
    info = {"points": points, "point_ids": pts, "normalize": normalize, "use_z": use_z,
            "seq_length": seq_length, "stride": stride, "n_points": len(pts),
            "n_coords": n_coords, "mask": C.MASK_UNRELIABLE,
            "vis_threshold": C.VIS_THRESHOLD, "seed": SEED}
    with open(out_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    split.to_csv(out_dir / "split_used.csv", index=False)

    text = format_stats(stats, data, split, labels, info)
    (out_dir / "dataset_stats.txt").write_text(text, encoding="utf-8")
    if stats_path is not None:
        Path(stats_path).parent.mkdir(parents=True, exist_ok=True)
        Path(stats_path).write_text(text, encoding="utf-8")
    if verbose:
        print(text)
    if not data["train"]["X"] or not data["val"]["X"]:
        raise RuntimeError("No valid training or validation sequences were created.")
    return out_dir


def format_stats(stats, data, split, labels, info):
    L = []
    L.append("DATASET STATISTICS")
    L.append(f"settings: points={info['points']} ({info['n_points']}), normalize={info['normalize']}, "
             f"T={info['seq_length']}, stride={info['stride']}, use_z={info['use_z']}, "
             f"mask_unreliable={info['mask']}")
    L.append("")
    used = pd.DataFrame(stats["videos"], columns=["video_id", "source", "person", "split", "n_segments"])
    L.append(f"videos used: {len(used)}   skipped (no keypoints): {len(stats['skipped_videos'])} "
             f"{stats['skipped_videos'] if stats['skipped_videos'] else ''}")
    if len(used):
        L.append(f"people: {used['person'].nunique()} -> {sorted(used['person'].unique())}")
        L.append("videos per split x source:")
        L.append(pd.crosstab(used["split"], used["source"]).to_string())
        L.append("")
        L.append("people per split: " + ", ".join(
            f"{s}={sorted(used.loc[used['split'] == s, 'person'].unique())}" for s in ["train", "val", "test"]))
    seg = labels[labels["video_id"].isin(used["video_id"])] if len(used) else labels.iloc[0:0]
    L.append(f"segments: {len(seg)}")
    if len(seg):
        L.append("segments per label: " + ", ".join(f"{k}={v}" for k, v in seg["label"].value_counts().items()))
    L.append("")
    L.append("windows per class and split:")
    rows = []
    for s in ["train", "val", "test"]:
        cnt = Counter(data[s]["y"])
        rows.append([s] + [cnt.get(i, 0) for i in range(len(C.CLASSES))] + [len(data[s]["y"])])
    L.append(pd.DataFrame(rows, columns=["split"] + C.CLASSES + ["total"]).to_string(index=False))
    tm = [m for m in data["test"]["meta"]]
    if tm:
        L.append("test windows per source: " + ", ".join(
            f"{k}={v}" for k, v in Counter(m["source"] for m in tm).items()))
    L.append(f"windows dropped (> {int(C.MAX_MISSING_RATIO * 100)}% missing frames): {stats['dropped_windows']}")
    L.append("")
    L.append("missing frames (no person detected) and low-visibility points (< "
             f"{C.VIS_THRESHOLD}):")
    for src in sorted(stats["frames"]):
        fr, ms = stats["frames"][src], stats["missing"][src]
        lv, pt = stats["lowvis"][src], stats["points_total"][src]
        L.append(f"  {src:8s} frames={fr:6d}  missing={ms:5d} ({100 * ms / max(fr, 1):.2f}%)  "
                 f"low-vis points={lv} ({100 * lv / max(pt, 1):.2f}% of selected points)")
    tf, tmiss = sum(stats["frames"].values()), sum(stats["missing"].values())
    L.append(f"  {'all':8s} frames={tf:6d}  missing={tmiss:5d} ({100 * tmiss / max(tf, 1):.2f}%)")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=C.DEFAULT_POINTS, choices=list(C.POINT_SETS))
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--T", type=int, default=SEQ_LENGTH)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--tag", default="default")
    a = ap.parse_args()
    build_dataset(a.points, not a.no_normalize, a.T, a.stride, a.tag,
                  stats_path=C.RESULTS_DIR / "dataset_stats.txt")
