# [MOD] New file. Step 0 (helper): list the videos in data/raw_videos/ and
# pre-fill the easy rows of data/labels.csv and data/split.csv.
#
# - me_s1_{angle}_{class}[_{tag}]_{num}.mp4 : one class per clip -> one segment row
#   covering the whole clip (0 .. duration), split = train
# - me_s2_*.mp4 : split = test (segments must be labelled by hand)
# - yt_p*.mp4   : listed with duration; segments and split are labelled by hand
#
# Only rows for video_ids that are NOT already in the CSVs are appended, so
# hand-made rows are never changed.
#
# Usage: python scripts/p0_prepare_labels.py [--dry-run]

import os
import re
import sys
import argparse

import cv2
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import config as C

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
# me_s1_{angle}_{class}[_{tag}]_{num}, e.g. me_s1_front_idle_headphone_01 -> IDLE
S1 = re.compile(r"^me_s1_(?P<angle>[a-z0-9]+)_(?P<cls>angel|devil|between|idle)(_[a-z0-9]+)?_\d+$", re.I)


def read_existing(path):
    if not path.exists():
        return set()
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    return set(df["video_id"].astype(str).str.strip()) if "video_id" in df else set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    vids = sorted(f for f in os.listdir(C.RAW_VIDEO_DIR) if f.lower().endswith(VIDEO_EXTS))
    have_lbl, have_split = read_existing(C.LABELS_CSV), read_existing(C.SPLIT_CSV)
    new_lbl, new_split, todo = [], [], []

    print(f"{'video_id':32s} {'res':>10s} {'fps':>6s} {'sec':>7s}  status")
    for f in vids:
        vid = os.path.splitext(f)[0]
        cap = cv2.VideoCapture(str(C.RAW_VIDEO_DIR / f))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        dur = n / fps if fps else 0
        status = []
        m = S1.match(vid)
        if m and vid not in have_lbl:
            new_lbl.append([vid, "self_s1", "me", 0.0, round(dur - 0.01, 2), m["cls"].upper()])
            status.append("label auto")
        elif vid not in have_lbl:
            todo.append(vid)
            status.append("LABEL BY HAND")
        if vid not in have_split:
            if vid.startswith("me_s1_"):
                new_split.append([vid, "train"])
                status.append("split=train")
            elif vid.startswith("me_s2_"):
                new_split.append([vid, "test"])
                status.append("split=test")
            else:
                status.append("SPLIT BY HAND")
        print(f"{vid:32s} {f'{w}x{h}':>10s} {fps:6.2f} {dur:7.2f}  {', '.join(status) or 'ok'}")

    if not a.dry_run:
        if new_lbl:
            with open(C.LABELS_CSV, "a", encoding="utf-8", newline="") as fh:
                for r in new_lbl:
                    fh.write(",".join(str(x) for x in r) + "\n")
        if new_split:
            with open(C.SPLIT_CSV, "a", encoding="utf-8", newline="") as fh:
                for r in new_split:
                    fh.write(",".join(str(x) for x in r) + "\n")
    print(f"\nappended {len(new_lbl)} label rows, {len(new_split)} split rows"
          f"{' (dry run, nothing written)' if a.dry_run else ''}")
    if todo:
        print("Still to label by hand (segments in labels.csv):", ", ".join(todo))


if __name__ == "__main__":
    main()
