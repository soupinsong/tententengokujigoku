
# Step 4: inference + demo video.
#
# [MOD] The original script averaged the probabilities of all windows of one
# keypoint file and showed one label in viser. For the stage demo we need a
# label for every moment of a continuous video, so this version:
#   video (or webcam) -> MediaPipe Pose per frame -> last T frames -> same
#   preprocessing as training -> model -> post-processing (threshold + majority
#   vote over the last N predictions) -> OpenCV graphics -> MP4 (mp4v)
#
# Usage:
#   python scripts/p4_predict.py --video data/raw_videos/me_s2_01.mp4
#   python scripts/p4_predict.py --video data/raw_videos/me_s2_01.mp4 --use-keypoints   # reuse p1 output
#   python scripts/p4_predict.py --webcam 0 --show
#
# Output: results/demo_<name>.mp4, results/demo_predictions_<name>.csv, results/demo_fps.txt

from pathlib import Path
import sys
import json
import time
import argparse
from collections import deque, Counter

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C
from p3_train_mlp import build_model                    # same model classes as training
from utils.pose_features import build_features, load_keypoints, resample
from utils.pose_estimator import PoseEstimator
from utils.graphics import StageGraphics, draw_hud
from utils.stage_fx import StageFX

SEQ_LENGTH = C.SEQ_LENGTH


def load_model(exp_id, model_type):
    # [MOD] model shape and preprocessing settings are read from the training config
    with open(C.MODEL_DIR / f"{exp_id}_{model_type}.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    model = build_model(model_type, cfg["seq_length"], cfg["n_features"])
    model.load_state_dict(torch.load(C.MODEL_DIR / f"{exp_id}_{model_type}.pth",
                                     map_location="cpu", weights_only=True))
    model.eval()
    return model, cfg


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    output: Unity-compatible CSV   (kept from the original script)
    """
    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, x, y, z, 1.0])

    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


class PostProcessor:
    """[MOD] max prob < threshold -> IDLE, then majority vote over the last N labels."""

    def __init__(self, n=C.SMOOTH_N, threshold=C.CONF_THRESHOLD):
        self.hist = deque(maxlen=n)
        self.threshold = threshold

    def __call__(self, probs):
        if probs is None:
            lab = C.IDLE_ID
        else:
            lab = int(np.argmax(probs))
            if probs[lab] < self.threshold:
                lab = C.IDLE_ID
        self.hist.append(lab)
        cnt = Counter(self.hist)
        best = max(cnt.values())
        # tie -> the most recent label among the tied ones
        for l in reversed(self.hist):
            if cnt[l] == best:
                return l, lab
        return lab, lab


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="input video path")
    src.add_argument("--webcam", type=int, help="webcam index (optional real-time mode)")
    ap.add_argument("--exp-id", default="E9")   # [MOD] final model
    ap.add_argument("--model", default="mlp", choices=["mlp", "lstm", "cnn"])
    ap.add_argument("--out", help="output mp4 (default results/demo_<name>.mp4)")
    ap.add_argument("--use-keypoints", action="store_true",
                    help="reuse data/raw_keypoints/<name>.npy instead of running MediaPipe again")
    ap.add_argument("--smooth", type=int, default=C.SMOOTH_N)
    ap.add_argument("--threshold", type=float, default=C.CONF_THRESHOLD)
    ap.add_argument("--pose-model", default=C.POSE_MODEL, choices=["lite", "full", "heavy"])
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--fx", default="stage", choices=["stage", "classic"],
                    help="[MOD] stage = bloom/particle effects (utils/stage_fx.py), classic = flat shapes")
    ap.add_argument("--show", action="store_true", help="show a preview window (q to quit)")
    ap.add_argument("--unity-csv", action="store_true", help="also export world keypoints for Unity")
    ap.add_argument("--gt", action="store_true",
                    help="[MOD] also show the true label from data/labels.csv and mark wrong frames in red")
    a = ap.parse_args()

    model, cfg = load_model(a.exp_id, a.model)
    info = cfg["dataset_info"]
    T = cfg["seq_length"]
    pts = info["point_ids"]
    print(f"Model {a.exp_id}/{a.model}: T={T}, points={len(pts)}, normalize={info['normalize']}")

    if a.video:
        cap = cv2.VideoCapture(a.video)
        name = Path(a.video).stem
    else:
        cap = cv2.VideoCapture(a.webcam)
        name = f"webcam{a.webcam}"
    if not cap.isOpened():
        raise RuntimeError("Cannot open video source")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    meta = {"width": W, "height": H, "fps": fps_in}

    pre = None
    estimator = None
    if a.use_keypoints and a.video:
        pre, _ = load_keypoints(C.RAW_KEYPOINT_DIR, name)
        print(f"Using precomputed keypoints: {pre.shape}")
    else:
        estimator = PoseEstimator(C.POSE_MODEL_DIR, model=a.pose_model)

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out) if a.out else C.RESULTS_DIR / f"demo_{name}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))

    gt_rows = None
    if a.gt and a.video:
        lab = pd.read_csv(C.LABELS_CSV, comment="#")
        gt_rows = lab[lab.video_id == name][["start_sec", "end_sec", "label"]].values

    gfx = StageFX() if a.fx == "stage" else StageGraphics(ROOT / "assets")
    post = PostProcessor(a.smooth, a.threshold)
    T_src = max(2, int(round(T * fps_in / C.TARGET_FPS)))   # source frames covering T target frames
    buf = deque(maxlen=T_src)
    world = []
    rows = []
    last_kp = None
    last_vis = None
    probs = None
    t_start = time.time()
    t_model = 0.0
    frame_idx = 0
    fps_disp = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_frame = time.time()

        # 1) keypoints
        if pre is not None:
            kp = pre[frame_idx] if frame_idx < len(pre) else np.full((33, 4), np.nan, np.float32)
        else:
            img, wld = estimator.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), frame_idx * 1000.0 / fps_in)
            kp = img if img is not None else np.full((33, 4), np.nan, np.float32)
            if a.unity_csv:
                world.append(wld if wld is not None else np.full((33, 3), np.nan, np.float32))
        buf.append(kp)
        if np.isfinite(kp[:, :2]).all():
            last_kp = kp[:, :2] * np.array([W, H], np.float32)
            last_vis = kp[:, 3]

        # 2) window -> model (same preprocessing as training)
        probs = None
        if len(buf) == T_src:
            raw = np.stack(buf)
            feats, miss = build_features(raw, meta, pts, normalize=info["normalize"],
                                         use_z=info["use_z"], min_scale=C.MIN_SHOULDER_WIDTH_PX,
                                         mask_unreliable=info.get("mask", False),
                                         vis_threshold=info.get("vis_threshold", C.VIS_THRESHOLD))
            # [MOD] same frame rate as training (TARGET_FPS): T frames = same duration
            feats, miss = resample(feats, miss, fps_in, C.TARGET_FPS)
            if info.get("mask", False):
                feats[:, :, -1] = (feats[:, :, -1] >= 0.5)
                feats[:, :, :-1] *= feats[:, :, -1:]
            if len(feats) < T:
                feats = np.concatenate([np.repeat(feats[:1], T - len(feats), 0), feats])
                miss = np.concatenate([np.repeat(miss[:1], T - len(miss)), miss])
            feats, miss = feats[-T:], miss[-T:]
            if miss.mean() <= C.MAX_MISSING_RATIO and np.isfinite(feats).all():
                tm = time.time()
                with torch.no_grad():
                    x = torch.from_numpy(feats.reshape(1, T, -1))
                    probs = torch.softmax(model(x), dim=1)[0].numpy()
                t_model += time.time() - tm

        # 3) post-processing (+ [MOD] desk-level IDLE rule, see config.DESK_LEVEL)
        if probs is not None and len(buf) == T_src:
            xy = np.stack(buf)[:, :, :2] * np.array([W, H], np.float32)
            sh = (xy[:, 11] + xy[:, 12]) / 2
            sw = np.linalg.norm(xy[:, 11] - xy[:, 12], axis=1)
            low = np.nanmedian((xy[:, [15, 16], 1] - sh[:, None, 1]) / sw[:, None], axis=0)
            if np.isfinite(low).all() and (low > C.DESK_LEVEL).all():
                probs = np.eye(len(C.CLASSES), dtype=np.float32)[C.IDLE_ID]
        lab_id, raw_id = post(probs)
        label = C.CLASSES[lab_id]

        # 4) graphics
        out = gfx.draw(frame, label, last_kp, last_vis)
        prob_show = float(probs[lab_id]) if probs is not None else 0.0
        out = draw_hud(out, label, prob_show, probs, C.CLASSES, fps_disp, C.CLASSES[raw_id])
        gt = ""
        if gt_rows is not None:
            ts = frame_idx / fps_in
            hit = [r[2] for r in gt_rows if r[0] <= ts < r[1]]
            gt = hit[0] if hit else ""
            txt = f"TRUE: {gt if gt else '- (not labelled)'}"
            y0 = H - 30
            cv2.putText(out, txt, (20, y0), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(out, txt, (20, y0), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
            if gt and gt != label:   # wrong moment: red frame + text
                cv2.rectangle(out, (0, 0), (W - 1, H - 1), (0, 0, 255), 14)
                cv2.putText(out, "WRONG", (W - 230, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 4, cv2.LINE_AA)
        writer.write(out)

        dt = time.time() - t_frame
        fps_disp = 1.0 / dt if fps_disp is None else 0.9 * fps_disp + 0.1 / max(dt, 1e-6)
        rows.append({"frame": frame_idx, "time_sec": round(frame_idx / fps_in, 3), "true": gt,
                     "raw_pred": C.CLASSES[raw_id] if probs is not None else "",
                     "smoothed": label,
                     **{f"p_{c}": (round(float(probs[i]), 4) if probs is not None else "")
                        for i, c in enumerate(C.CLASSES)}})

        if a.show:
            cv2.imshow("Ten Ten Tengoku Jigokukoku", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_idx += 1
        if a.max_frames and frame_idx >= a.max_frames:
            break

    total = time.time() - t_start
    cap.release()
    writer.release()
    if estimator is not None:
        estimator.close()
    if a.show:
        cv2.destroyAllWindows()

    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / f"demo_predictions_{name}.csv", index=False)
    n_pred = sum(1 for r in rows if r["raw_pred"])
    line = (f"{time.strftime('%Y-%m-%d %H:%M:%S')}  source={name}  {W}x{H}@{fps_in:.2f}  "
            f"frames={frame_idx}  model={a.exp_id}/{a.model}  "
            f"pose={'precomputed' if pre is not None else estimator.backend + ':' + a.pose_model}  "
            f"end_to_end_fps={frame_idx / max(total, 1e-6):.2f}  "
            f"classifier_ms_per_window={1000 * t_model / max(n_pred, 1):.3f}  "
            f"smooth_N={a.smooth}  threshold={a.threshold}\n")
    with open(C.RESULTS_DIR / "demo_fps.txt", "a", encoding="utf-8") as f:
        f.write(line)
    print(line.strip())
    print(f"Saved demo video -> {out_path}")

    if a.unity_csv and world:
        export_unity_csv(np.nan_to_num(np.stack(world)), ROOT / "data" / "output" / f"{name}_unity.csv")


if __name__ == "__main__":
    main()
