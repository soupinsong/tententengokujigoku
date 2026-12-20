# [MOD] New file: thin wrapper around MediaPipe Pose used by p1 (extraction) and
# p4 (demo). It uses the professor's legacy API (mp.solutions.pose, same
# settings as p1_create_raw_keypoints.py) when it exists. The installed
# mediapipe 1.0.1 no longer ships mp.solutions, so in that case it falls back to
# the Tasks API PoseLandmarker in VIDEO mode, which returns the same 33 points.
import urllib.request
from pathlib import Path

import numpy as np
import mediapipe as mp

TASK_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_{m}/float16/latest/pose_landmarker_{m}.task")


class PoseEstimator:
    def __init__(self, model_dir, model="full", min_conf=0.5):
        self.backend = "legacy" if hasattr(mp, "solutions") else "tasks"
        if self.backend == "legacy":
            # Same settings as the professor's p1_create_raw_keypoints.py
            self.pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=2,
                smooth_landmarks=True,
                enable_segmentation=False,
                min_detection_confidence=min_conf,
                min_tracking_confidence=min_conf,
            )
        else:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            path = Path(model_dir) / f"pose_landmarker_{model}.task"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                print(f"Downloading MediaPipe model -> {path}")
                urllib.request.urlretrieve(TASK_URL.format(m=model), path)
            opts = vision.PoseLandmarkerOptions(
                # model passed as bytes: MediaPipe's C loader cannot open
                # paths with non-ASCII characters (e.g. a Korean user name)
                base_options=mp_tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=min_conf,
                min_pose_presence_confidence=min_conf,
                min_tracking_confidence=min_conf,
            )
            self.pose = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1

    def process(self, frame_rgb, timestamp_ms):
        """frame_rgb: (H, W, 3) uint8 RGB.
        Returns (image (33,4) x,y,z,visibility, world (33,3)) or (None, None)."""
        if self.backend == "legacy":
            res = self.pose.process(frame_rgb)
            if not res.pose_landmarks:
                return None, None
            img = np.array([[l.x, l.y, l.z, l.visibility] for l in res.pose_landmarks.landmark],
                           dtype=np.float32)
            wld = np.array([[l.x, l.y, l.z] for l in res.pose_world_landmarks.landmark],
                           dtype=np.float32)
            return img, wld

        ts = int(timestamp_ms)
        if ts <= self._last_ts:          # Tasks API needs strictly increasing timestamps
            ts = self._last_ts + 1
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        res = self.pose.detect_for_video(image, ts)
        if not res.pose_landmarks:
            return None, None
        lms = res.pose_landmarks[0]
        img = np.array([[l.x, l.y, l.z, l.visibility if l.visibility is not None else 1.0]
                        for l in lms], dtype=np.float32)
        wld = np.array([[l.x, l.y, l.z] for l in res.pose_world_landmarks[0]], dtype=np.float32)
        return img, wld

    def close(self):
        try:
            self.pose.close()
        except Exception:
            pass
