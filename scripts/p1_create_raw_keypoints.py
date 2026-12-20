# scripts/download_and_extract.py
#
# Step 1: video -> MediaPipe Pose keypoints.
#
# Output per video (data/raw_keypoints/):
#   {video_id}.npy        (T, 33, 4)  image landmarks x, y (normalized 0..1), z, visibility
#                                     frames with no person = NaN
#   {video_id}_world.npy  (T, 33, 3)  world landmarks (professor's original output, y flipped)
#   {video_id}_meta.json  width, height, fps, n_frames, n_missing, backend
#
# Usage:
#   python scripts/p1_create_raw_keypoints.py                 # all videos in data/raw_videos/
#   python scripts/p1_create_raw_keypoints.py --only yt_p01    # one video
#   python scripts/p1_create_raw_keypoints.py --url <URL> --name yt_p01   # download then extract

import os
import sys
import json
import argparse
import time

import cv2
import numpy as np
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import config as C                                    # [MOD] shared config
from utils.pose_estimator import PoseEstimator       # [MOD] legacy API or Tasks API fallback

RAW_VIDEO_DIR = str(C.RAW_VIDEO_DIR)
RAW_KEYPOINT_DIR = str(C.RAW_KEYPOINT_DIR)
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

# [MOD] mp_pose.Pose(...) creation moved into utils/pose_estimator.py (same
# settings). mediapipe 1.0.1 in the course env has no mp.solutions, so the
# wrapper falls back to the Tasks API PoseLandmarker.


def download_youtube(url, name=None):
    # [MOD] pytubefix imported lazily (not installed in the course env) and the
    # file can be saved under our naming rule (yt_p01.mp4) instead of the title.
    from pytubefix import YouTube
    yt = YouTube(url)
    if name is None:
        name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"Downloaded -> {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data", pose_model="full"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # [MOD] keep width/height/fps: needed to convert normalized x, y to pixels
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0

    estimator = PoseEstimator(C.POSE_MODEL_DIR, model=pose_model)

    pbar = tqdm(total=total_frames, desc=f"Pose {name}",
                ascii=True,           # ASCII bar (Windows console)
                dynamic_ncols=False,
                )
    # [MOD] store image landmarks as a dense (T, 33, 4) array with NaN for frames
    # where no person is found (the original DataFrame silently dropped them,
    # which shifts time and breaks the segment labels).
    image_seq, world_seq = [], []
    frame_idx = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img, wld = estimator.process(rgb, frame_idx * 1000.0 / fps)

        if img is not None:
            image_seq.append(img)
            wld = wld.copy()
            wld[:, 1] = -wld[:, 1]       # flip for unity-like coords (as in the original)
            world_seq.append(wld)
        else:
            image_seq.append(np.full((33, 4), np.nan, dtype=np.float32))
            world_seq.append(np.full((33, 3), np.nan, dtype=np.float32))

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()
    estimator.close()

    image_arr = np.asarray(image_seq, dtype=np.float32).reshape(-1, 33, 4)
    world_arr = np.asarray(world_seq, dtype=np.float32).reshape(-1, 33, 3)
    n_missing = int((~np.isfinite(image_arr[:, :, 0]).all(axis=1)).sum()) if len(image_arr) else 0

    np.save(f"{dir_path}/{name}.npy", image_arr)
    np.save(f"{dir_path}/{name}_world.npy", world_arr)
    meta = {
        "video_id": name,
        "width": width,
        "height": height,
        "fps": fps,
        "n_frames": int(len(image_arr)),
        "n_missing": n_missing,
        "backend": estimator.backend,
        "pose_model": pose_model if estimator.backend == "tasks" else "legacy_complexity2",
        "extract_fps": round(len(image_arr) / max(time.time() - t0, 1e-6), 2),
    }
    with open(f"{dir_path}/{name}_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved keypoints -> {dir_path}/{name}.npy  shape={image_arr.shape}  "
          f"missing={n_missing}/{len(image_arr)}  {width}x{height}@{fps:.2f}")
    return meta


def main():
    # [MOD] The original hard-coded a YouTube URL list. We now process the videos
    # in data/raw_videos/ (YouTube and my own recordings, named by our rule:
    # yt_p01.mp4, me_s1_front_angel_01.mp4, me_s2_01.mp4). YouTube URLs are kept
    # in data/sources.csv, not in code.
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="video_ids to process (default: all)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--url", help="optional: download a YouTube video first")
    parser.add_argument("--name", help="video_id for --url (e.g. yt_p01)")
    parser.add_argument("--pose-model", default=C.POSE_MODEL, choices=["lite", "full", "heavy"])
    args = parser.parse_args()

    if args.url:
        download_youtube(args.url, args.name)

    videos = sorted(f for f in os.listdir(RAW_VIDEO_DIR) if f.lower().endswith(VIDEO_EXTS))
    if args.only:
        videos = [v for v in videos if os.path.splitext(v)[0] in set(args.only)]
    if not videos:
        print(f"No videos found in {RAW_VIDEO_DIR}")
        return

    for v in videos:
        name = os.path.splitext(v)[0]
        if not args.overwrite and os.path.exists(f"{RAW_KEYPOINT_DIR}/{name}.npy"):
            print(f"Skip (exists): {name}")
            continue
        extract_3d_keypoints(os.path.join(RAW_VIDEO_DIR, v), RAW_KEYPOINT_DIR, name, args.pose_model)
        # Optional : Diverse Types of Data


if __name__ == "__main__":
    main()
