# [MOD] New file. Step 0-3: render a small preview video to CHECK labels by eye
# (hand-made or audio-synced). Shows the skeleton (if keypoints exist), the
# current label in big letters, and a timeline bar of all segments.
# Watch it at 2x speed; fix wrong segments in labels.csv.
#
# Usage:
#   python scripts/p0_3_preview_labels.py yt_p02 yt_p03            # rows from labels.csv
#   python scripts/p0_3_preview_labels.py yt_p02 --auto            # rows from labels_auto.csv
# Output: results/label_preview/<video_id>.mp4  (git-ignored)

import os
import sys
import argparse

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import config as C
from utils.graphics import CLASS_COLORS

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22), (0, 7), (0, 8)]
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def render(vid, segs, out_dir, height=480):
    path = next((C.RAW_VIDEO_DIR / f"{vid}{e}" for e in VIDEO_EXTS
                 if (C.RAW_VIDEO_DIR / f"{vid}{e}").exists()), None)
    if path is None:
        print(f"{vid}: no video file")
        return
    kp_path = C.RAW_KEYPOINT_DIR / f"{vid}.npy"
    kp = np.load(kp_path) if kp_path.exists() else None

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(W * height / H) // 2 * 2
    bar_h = 40
    dur = n / fps
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{vid}.mp4"
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, height + bar_h))

    # static timeline bar
    bar = np.full((bar_h, w, 3), 40, np.uint8)
    for _, s in segs.iterrows():
        x0, x1 = int(s.start_sec / dur * w), int(s.end_sec / dur * w)
        cv2.rectangle(bar, (x0, 4), (max(x1, x0 + 1), bar_h - 4), CLASS_COLORS[s.label], -1)
        cv2.putText(bar, s.label[0], (x0 + 2, bar_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        img = cv2.resize(frame, (w, height))
        if kp is not None and i < len(kp) and np.isfinite(kp[i, :, 0]).all():
            p = (kp[i, :, :2] * [w, height]).astype(int)
            for a, b in BONES:
                cv2.line(img, tuple(p[a]), tuple(p[b]), (0, 255, 0), 2, cv2.LINE_AA)
        cur = segs[(segs.start_sec <= t) & (t < segs.end_sec)]
        lab = cur.label.iloc[0] if len(cur) else "-"
        col = CLASS_COLORS.get(lab, (160, 160, 160))
        cv2.putText(img, lab, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, lab, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 2, cv2.LINE_AA)
        cv2.putText(img, f"{t:6.2f}s", (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        b = bar.copy()
        x = int(t / dur * w)
        cv2.line(b, (x, 0), (x, bar_h), (255, 255, 255), 2)
        vw.write(np.vstack([img, b]))
        i += 1
    cap.release()
    vw.release()
    print(f"{vid}: {len(segs)} segments -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--auto", action="store_true", help="use data/labels_auto.csv")
    a = ap.parse_args()
    src = C.ROOT / "data" / ("labels_auto.csv" if a.auto else "labels.csv")
    df = pd.read_csv(src, comment="#", skipinitialspace=True)
    for vid in a.videos:
        render(vid, df[df["video_id"] == vid], C.RESULTS_DIR / "label_preview")


if __name__ == "__main__":
    main()
