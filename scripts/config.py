# [MOD] New file: one place for every path and hyper-parameter, so experiments
# and the demo can change values without editing the pipeline code.
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------
# Paths
# ---------------------------------------------------------------
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"        # raw videos (git-ignored, DO NOT COMMIT)
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"  # (T, 33, 4) .npy + _meta.json (committed)
DATASET_DIR = ROOT / "data" / "dataset"             # windowed arrays per experiment
LABELS_CSV = ROOT / "data" / "labels.csv"
SPLIT_CSV = ROOT / "data" / "split.csv"
SOURCES_CSV = ROOT / "data" / "sources.csv"
MODEL_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
POSE_MODEL_DIR = ROOT / "models"                    # MediaPipe Tasks .task files (git-ignored)

# ---------------------------------------------------------------
# Classes
# ---------------------------------------------------------------
CLASSES = ["ANGEL", "DEVIL", "BETWEEN", "IDLE"]
LABEL_TO_ID = {c: i for i, c in enumerate(CLASSES)}
IDLE_ID = LABEL_TO_ID["IDLE"]

# ---------------------------------------------------------------
# Keypoints / preprocessing
# ---------------------------------------------------------------
UPPER_BODY = list(range(25))   # 0..24: face, shoulders, arms, hands, hips
UPPER_NO_HIPS = list(range(23))  # 0..22: no hips. In the seated webcam setup the hips are
                                 # out of frame (MediaPipe visibility ~0.03), so their coordinates are guesses
FULL_BODY = list(range(33))
POINT_SETS = {"upper": UPPER_BODY, "upper23": UPPER_NO_HIPS, "full": FULL_BODY}
# Left/right pairs of MediaPipe Pose (used by the horizontal-flip augmentation)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
            (15, 16), (17, 18), (19, 20), (21, 22), (23, 24),
            (25, 26), (27, 28), (29, 30), (31, 32)]
VIS_THRESHOLD = 0.5            # points below this are counted and logged
USE_Z = True                   # use (x, y, z) like the professor's 99-dim input
MIN_SHOULDER_WIDTH_PX = 1e-3   # below this, reuse the previous frame's scale
DEFAULT_POINTS = "upper23"     # final setting: upper body without hips (see CHANGES_AFTER_EXAM.md)
MASK_UNRELIABLE = True         # off-screen / visibility < VIS_THRESHOLD points -> 0 + flag channel

# ---------------------------------------------------------------
# Windows (professor default SEQ_LENGTH = 30, stride 15)
# [MOD] T = 15 frames (0.5 s), stride 2: the choreography changes move every
# 0.5-1.5 s (DEVIL segments: mean 0.75 s, max 1.0 s). With T = 30 no DEVIL
# window fits inside a segment. All videos are resampled to TARGET_FPS first,
# so 15 frames = 0.5 s for every video (yt_p04 is 24 fps).
# ---------------------------------------------------------------
TARGET_FPS = 30.0
SEQ_LENGTH = 15
STRIDE = 2
MAX_MISSING_RATIO = 0.5        # drop a window if more than half its frames are missing

# ---------------------------------------------------------------
# Training (professor defaults: batch 16, 30 epochs, lr 1e-3)
# ---------------------------------------------------------------
SEED = 42
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-3
EARLY_STOP_PATIENCE = 8        # epochs without val improvement
VAL_RATIO = 0.2                # used only when split.csv has no "val" rows
CLASS_WEIGHT_RATIO = 1.5       # use weighted CE if max/min class count exceeds this

# Augmentation (train only)
AUG_FLIP_P = 0.5
AUG_JITTER_STD = 0.02          # in shoulder-width units
AUG_ROT_DEG = 10.0
AUG_SCALE = (0.9, 1.1)
# Webcam-crop augmentation: virtual close-up frame, edges in shoulder widths from
# the shoulder centre. Measured on my webcam test recording (5-95th percentile):
# bottom 0.58-0.81, top 1.33-1.52, left 1.85-2.22, right 1.57-1.91.
AUG_CROP_P = 0.5
AUG_CROP_BOTTOM = (0.5, 0.9)
AUG_CROP_TOP = (1.2, 1.6)
AUG_CROP_SIDE = (1.5, 2.3)

# ---------------------------------------------------------------
# Inference / demo
# ---------------------------------------------------------------
SMOOTH_N = 5                   # majority vote over the last N predictions
CONF_THRESHOLD = 0.6           # max prob below this -> IDLE
# [MOD] IDLE rule from the class definition ("both wrists at waist / desk height, in front of the
# body"): if the median height of BOTH wrists in the window is more than DESK_LEVEL shoulder widths
# below the shoulders, the demo shows IDLE. On the labelled test set it fired only on IDLE windows.
DESK_LEVEL = 0.6               # in shoulder widths (pixel units); chosen on train + val windows
POSE_MODEL = "full"            # Tasks API model: "lite" | "full" | "heavy"
