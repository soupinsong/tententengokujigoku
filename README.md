# Ten Ten Tengoku Jigokukoku: Action Recognition for a DJ Stage Visual

AI & ML final project. The system recognises arm and wrist moves from the choreography of
"天天天国地獄国 (Ten Ten Tengoku Jigokukoku)" in video and overlays an angel, devil or
half‑and‑half graphic. This lets a DJ control stage visuals by dancing, without a VJ.

```
video -> MediaPipe Pose (33 pts/frame) -> upper body 23 pts, shoulder normalization, 0.5 s windows
      -> PyTorch MLP (4 classes) -> smoothing + threshold -> OpenCV graphic overlay
```

This project is built on the professor's course code (`scripts/p1`–`p4`). Every modified line
is marked `# [MOD]`. The full list of changes is in [CHANGES.md](CHANGES.md), and the original
files are kept in [`_original/`](_original/).

## Quick start (reproduce the results; no videos needed)

The extracted keypoints and labels are in the repository, so training and evaluation run
without any video.

```bash
# Python 3.9 (tested: conda env with Python 3.9.25, CPU only)
pip install -r requirements.txt
python scripts/run_experiments.py                 # builds datasets, trains E0..E10, writes results/
python scripts/run_experiments.py --only E9       # only the final model
python scripts/p4_predict.py --video your_video.mp4 --exp-id E9      # demo on any video
python scripts/p4_predict.py --webcam 0 --show --exp-id E9            # live webcam
```

**Final model: E9** (the course MLP with x, y + reliability flag per point, no z). It was
chosen by validation accuracy (98.1%). E10 (E9 + the verse-2 DEVIL move in the training labels,
`data/labels_extra_devil_verse2.csv`) scores higher on the test set but lower on validation, and
its problem was found by watching the test video, so it is reported but not selected. Test: 77.3% overall, 67.3% on 2 unseen YouTube people,
85.4% on my own session-2 video. See [Results](#results).

## Classes

| id | label | move | cue in keypoints | graphic |
|---|---|---|---|---|
| 0 | `ANGEL` | both arms spread like wings or raised above the head (symmetric) | both wrists above shoulders/nose, similar height | halo + wings |
| 1 | `DEVIL` | both hands at the top/side of the head making horns | wrists next to the ears, elbows bent outward | horns + tail |
| 2 | `BETWEEN` | one hand half-covers the face / one side only (asymmetric) | one wrist in front of the face, large left/right wrist height difference | half angel, half devil |
| 3 | `IDLE` | normal DJing: mixer, controller, holding headphones | wrists at waist height, in front of the body | none |

The classes are defined by arm and wrist position, because MediaPipe Pose has almost no
finger information. Holding the headphones is included in IDLE on purpose as a hard
negative, because it is easy to confuse with BETWEEN.

## Installation

```bash
conda create -n ai_ml python=3.9 && conda activate ai_ml   # Python 3.9, PyTorch 2.8.0+cpu
pip install -r requirements.txt
```

The pipeline uses MediaPipe's legacy `mp.solutions.pose` API (as in the course code) when it
exists. Otherwise it uses the Tasks API `PoseLandmarker`. The `.task` model file is downloaded
to `models/` on first use.

## How to run

```bash
# 0) videos -> data/raw_videos/  (yt_p01.mp4, me_s1_front_angel_01.mp4, me_s2_01.mp4, ...)
python scripts/p0_1_download_youtube.py      # YouTube URLs from data/sources.csv (yt-dlp)
python scripts/p0_prepare_labels.py          # lists videos, pre-fills labels.csv / split.csv for my session-1 clips
#    label ONE challenge video by hand (e.g. yt_p01) in data/labels.csv, then:
python scripts/p0_2_sync_labels.py --ref-video yt_p01 --margin 0 --min-len 0.25   # audio + pose sync -> data/labels_auto.csv
python scripts/p0_3_preview_labels.py yt_p02 yt_p03 --auto     # check drafts by eye (results/label_preview/)
python scripts/p0_2_sync_labels.py --ref-video yt_p01 --margin 0 --min-len 0.25 --apply   # append "ok" rows
#    set train/test per video in data/split.csv

# 1) keypoints: data/raw_keypoints/<video_id>.npy (T, 33, 4) + _meta.json
python scripts/p1_create_raw_keypoints.py

# 2+3) dataset, training, evaluation for all experiments (E0..E10) -> results/
python scripts/run_experiments.py            # or: --only E0 E1 E2

# 4) demo video with graphics -> results/demo_<name>.mp4
python scripts/p4_predict.py --video data/raw_videos/me_s2_01.mp4 --exp-id E9 --gt   # --gt: show the true label, red frame when wrong
python scripts/p4_predict.py --webcam 0 --show --exp-id E9          # optional real-time mode
```

Individual steps can also be run separately: `p2_create_dataset.py`, `p3_train_mlp.py`, and
`p3_2_evaluate.py`. Parameters (window length, stride, threshold, smoothing N, and so on) are
set in [`scripts/config.py`](scripts/config.py).

## Data

* `data/labels.csv`: segment labels (`video_id,source,person,start_sec,end_sec,label`).
  `source` is `youtube`, `self_s1` (my training session) or `self_s2` (my test session).
* `data/split.csv`: split per **original video** (`train` / `val` / `test`). If no video is
  marked `val`, about 20% of the train videos are moved to val, chosen by video.
* `data/sources.csv`: URLs of the YouTube videos.
* **Labelling challenge videos by audio sync.** Every challenge video uses the same
  song and choreography, so the choreography is labelled once on a reference video.
  `p0_2_sync_labels.py` finds each video's playback speed (0.85–1.35×, for sped-up edits)
  and offset against the reference by cross-correlating audio onset envelopes, then maps
  the segments over (`video_time = (ref_time - offset) / rate`).
  The song repeats the same bar many times, so the audio offset is then refined with the
  choreography itself: the offset (±2.5 s, normal or mirrored) whose wrist trajectories best
  match the reference is chosen. Videos with a weak sync peak, jump cuts, or replaced audio are marked
  `CHECK` and labelled by hand. Every draft is checked by eye with `p0_3_preview_labels.py`
  before it is used.
* `data/raw_keypoints/`: extracted keypoints (committed).
* **Raw videos are not included** in this repository, because of their size and YouTube
  copyright (`data/raw_videos/` is git-ignored).

Leakage rules are checked with `assert` in `p2_create_dataset.py`:
* one video's windows go to only one split;
* a person never appears in both train/val and test, except `me`;
* my session 1 videos are used only in train/val, and session 2 only in test.

The test set has two parts: YouTube videos of 2 people not seen in training, and my session 2.
Accuracy is reported for each part separately.

## Preprocessing

1. Normalized MediaPipe x, y are converted to pixels (x·width, y·height), because 9:16
   Shorts and 16:9 recordings have different aspect ratios.
2. The upper body is selected: points 0–22 (face, shoulders, arms, hands). The performance
   camera is a close-up webcam where the hips and legs are never in the frame. Point sets
   with 25 points (with hips) and 33 points are kept for comparison (E6, E4).
3. Each frame is normalized: subtract the shoulder centre (p11+p12)/2 and divide by the
   shoulder width ‖p11−p12‖. If the width is about 0, the previous frame's value is used.
4. Missing frames are filled by linear interpolation. A window is dropped if more than half
   of its frames are missing.
5. Every video is resampled to 30 fps. Windows have T = 15 frames (0.5 s) and stride 2,
   because the moves change every 0.5–1.5 s. Windows that cross a segment boundary are dropped.
6. Off-screen and low-visibility points (outside the image, or visibility < 0.5) are set to
   0 and get a reliability flag channel, so the model sees "unknown" instead of a guess.
7. Augmentation is applied to train only:
   * horizontal flip (x → −x, with left/right joints swapped);
   * jitter, rotation ±10°, and scale 0.9–1.1;
   * **webcam crop**: a virtual close-up frame around the shoulders, with edges measured on
     my webcam recording. It masks points the way a desk webcam cuts the arms.

## Results

All numbers come from `results/experiments.csv`, written by `run_experiments.py`.

<!-- RESULTS_TABLE_START -->
| exp_id | description | model | n_params | T | val_acc | test_acc | test_acc_youtube | test_acc_self | macro_f1 |
|---|---|---|---|---|---|---|---|---|---|
| E0 | Baseline: professor MLP, 4 classes, upper body 23 pts (no hips), normalized, off-screen points masked, webcam-crop aug | mlp | 185284 | 15 | 0.924 | 0.754 | 0.687 | 0.808 | 0.723 |
| E1 | No normalization (raw MediaPipe image coords) | mlp | 185284 | 15 | 0.838 | 0.662 | 0.483 | 0.808 | 0.616 |
| E2 | LSTM instead of MLP | lstm | 40708 | 15 | 0.886 | 0.637 | 0.626 | 0.646 | 0.615 |
| E3a | Window length T=10 (0.33 s) | mlp | 126404 | 10 | 0.884 | 0.665 | 0.640 | 0.689 | 0.663 |
| E3b | Window length T=20 (0.67 s) | mlp | 244164 | 20 | 0.919 | 0.598 | 0.613 | 0.589 | 0.595 |
| E4 | Full body 33 points | mlp | 262084 | 15 | 0.924 | 0.716 | 0.678 | 0.746 | 0.682 |
| E5 | No horizontal-flip augmentation (other augmentations on) | mlp | 185284 | 15 | 0.867 | 0.586 | 0.597 | 0.577 | 0.584 |
| E6 | Upper body 25 pts incl. hips (exam plan) | mlp | 200644 | 15 | 0.924 | 0.730 | 0.673 | 0.777 | 0.697 |
| E7 | No webcam-crop augmentation | mlp | 185284 | 15 | 0.924 | 0.735 | 0.692 | 0.769 | 0.700 |
| E8 | 1D CNN over the time axis instead of MLP (exam answer) | cnn | 30340 | 15 | 0.867 | 0.779 | 0.706 | 0.839 | 0.757 |
| E9 | No z coordinate: x, y only (exam answer added z for BETWEEN vs IDLE) | mlp | 141124 | 15 | 0.981 | 0.773 | 0.673 | 0.854 | 0.746 |
| E10 | E9 + second DEVIL move (verse 2, hands low) added to training labels | mlp | 141124 | 15 | 0.924 | 0.813 | 0.725 | 0.885 | 0.773 |
| E11 | E10 + IDLE with hands out of the frame (session-1 rest poses + IDLE copies with hidden hands) | mlp | 141124 | 15 | 0.952 | 0.828 | 0.768 | 0.877 | 0.798 |
<!-- RESULTS_TABLE_END -->

Every experiment changes one condition from E0 (same split, same seed 42).
The validation set is one YouTube video (yt_p03) and has no IDLE windows, so the
validation accuracy is noisy. The final model (E9) was still chosen by validation, not by test.

Per experiment: `results/confusion_matrix_<exp>.png` (also `_youtube` / `_self`),
`classification_report_<exp>.txt`, `curves_<exp>.png`, `errors_<exp>.csv` (wrong test windows),
`history_<exp>.csv`. Also `dataset_stats.txt` and `demo_fps.txt`.

## Demo video

Submitted as an MP4 on E-class (videos are not stored in this repository).
It runs E9 on my session-2 recordings, which were never used for training or validation.

## Repository layout

```
├── README.md, CHANGES.md, CHANGES_AFTER_EXAM.md, requirements.txt
├── scripts/
│   ├── config.py                    all paths and hyper-parameters
│   ├── p0_1_download_youtube.py     download sources.csv URLs (yt-dlp)
│   ├── p0_prepare_labels.py         list videos, pre-fill CSVs (helper)
│   ├── p0_2_sync_labels.py          audio-sync labels from one reference video
│   ├── p0_3_preview_labels.py       preview video to check labels
│   ├── p1_create_raw_keypoints.py   video -> (T,33,4) keypoints        [professor, modified]
│   ├── p1_2_post_processing.py      Unity export                      [professor, unchanged]
│   ├── p2_create_dataset.py         CSV labels -> windows, leakage checks [professor, modified]
│   ├── p3_train_mlp.py              MLP (+ LSTM, 1D CNN) training       [professor, modified]
│   ├── p3_2_evaluate.py             metrics, confusion matrix, errors
│   ├── run_experiments.py           E0..E10
│   └── p4_predict.py                video/webcam -> graphics MP4        [professor, modified]
├── utils/  pose_features.py (preprocessing), pose_estimator.py, stage_fx.py (stage effects), graphics.py (old flat graphics), media.py (audio), viser_test.py
├── data/   labels.csv, split.csv, sources.csv, raw_keypoints/   (raw_videos/ is git-ignored)
├── checkpoints/, results/, assets/ (optional own PNGs), _original/ (professor's code)
```
