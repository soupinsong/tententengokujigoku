# Changes from the professor's code

The original files are kept unchanged in `_original/scripts/` for comparison.
Modified lines in the code are marked with `# [MOD]`.

## p1_create_raw_keypoints.py (keypoint extraction)
- MediaPipe Pose creation moved to `utils/pose_estimator.py` with the same settings (`model_complexity=2`, confidence 0.5). The course env has mediapipe 1.0.1, which has no `mp.solutions`, so the code falls back to the Tasks API `PoseLandmarker` (VIDEO mode, `full` model). The model is loaded from bytes, because MediaPipe cannot open file paths with non-ASCII characters.
- The output is now **image landmarks** as a dense `(T, 33, 4)` array (x, y, z, visibility) with NaN for frames where no person is found. The original stored world landmarks and dropped those frames, which shifts time and breaks the segment labels. World landmarks are still saved in `_world.npy`.
- Video width, height and fps are saved in `_meta.json`. They are needed for the pixel conversion and for converting segment times to frames.
- The hard-coded YouTube URL list was replaced by processing all videos in `data/raw_videos/`. URLs are kept in `data/sources.csv`. `--url/--name` still downloads with pytubefix, which is now imported lazily.

## p2_create_dataset.py (dataset)
- One class per folder was replaced by **segment labels** (`data/labels.csv`), because one YouTube video contains several classes.
- The random per-class split was replaced by a **video-level split** from `data/split.csv`. If no video is marked `val`, about 20% of the train videos go to val, using seeded shuffles until every class is in both train and val.
- Added leakage `assert`s: video-level separation, person-level separation (except `me`), self_s1 only in train/val, self_s2 only in test, and a window-level check.
- Windows are cut only inside one labelled segment. Windows crossing a boundary are not created. Windows with more than 50% missing frames are dropped.
- Added preprocessing (`utils/pose_features.py`): pixel conversion, upper body 25 points, shoulder-centre / shoulder-width normalization with previous-frame fallback, and linear interpolation of missing frames.
- `SEQ_LENGTH` changed from 30 to 15 and `STRIDE` from 15 to 2, because the moves last 0.5-1.5 s. Every video is resampled to 30 fps before windowing (`resample` in `utils/pose_features.py`). The demo uses the same resampling.
- Added outputs: `meta_{split}.csv` (one row per window), `dataset_info.json`, `split_used.csv`, `dataset_stats.txt`.

## Upper body only, off-screen points masked (added after looking at the webcam setup)
- `config.DEFAULT_POINTS = "upper23"`: points 0-22, without the hips. The hips are never in the frame of the close-up webcam.
- `build_features(mask_unreliable=True)`: a point outside the image or with visibility < 0.5 becomes 0, and a 4th channel holds a reliability flag (input per point: x, y, z, flag).
- Webcam-crop augmentation (`augment_window`, p = 0.5): a virtual close-up frame around the shoulders. The edges in shoulder widths were measured on the webcam recording. Points outside the frame are masked.
- The demo skips the devil tail when the hips are not visible.

## p3_train_mlp.py (training)
- `ActionMLP` layers are unchanged. `input_size` is now T × points × 3 and `num_classes` is 4. There is no softmax at the end, because `CrossEntropyLoss` includes it.
- Added `ActionLSTM` (1 layer, hidden 64) for experiment E2.
- Seeds fixed for `random`, `numpy` and `torch`, plus a seeded DataLoader generator.
- Train-only on-the-fly augmentation: flip with left/right swap, jitter, rotation ±10°, scale 0.9–1.1.
- Class counts are printed. Weighted `CrossEntropyLoss` is used when max/min > 1.5.
- Early stopping on val (patience 8). The checkpoint is saved per experiment together with a JSON of its settings.

## p3_2_evaluate.py (new)
- One-time test evaluation: overall, YouTube and self-session-2 accuracy, and macro F1.
- Saves a confusion matrix (rows = true), a classification report, an error list and learning curves.

## run_experiments.py (new)
- E0–E9, changing one condition from E0 each time (E8: 1D CNN over the time axis, `ActionCNN1D` in `p3_train_mlp.py`; E9: no z, `use_z` option in `build_dataset`). Each run writes one row to `results/experiments.csv`.

## p4_predict.py (inference / demo)
- Averaging over a whole file was replaced by **continuous per-frame inference** on a sliding window of the last T frames, using the same preprocessing as training.
- Post-processing: if the max probability is below 0.6 the label is IDLE, then a majority vote over the last 5 labels. Both values are configurable.
- OpenCV graphics (`utils/graphics.py`): halo and wings, horns and tail, half and half. A HUD shows the label and probabilities.
- Writes an MP4 (`mp4v`), per-frame predictions as CSV, and processing fps to `results/demo_fps.txt`.
- Optional webcam input. The viser viewer is no longer used here. `export_unity_csv` was kept (`--unity-csv`).

## Labelling tools (new: p0_1, p0_2, p0_3, utils/media.py)
- `p0_1_download_youtube.py`: downloads the URLs in `sources.csv` with yt-dlp, keeping the audio. It falls back to the professor's pytubefix `download_youtube()`.
- `p0_2_sync_labels.py`: the choreography is labelled once, and the labels are moved to other challenge videos by audio sync. It cross-correlates onset envelopes with a search over playback speed, checks each 4 s chunk for jump cuts, and writes draft rows with sync quality to `data/labels_auto.csv`. `--apply` adds only the rows with status `ok`.
- Pose refinement in `p0_2`: around the audio offset (±2.5 s), the offset with the best wrist-trajectory correlation with the reference is chosen (normal or mirrored). This fixes the cases where the audio locked onto a repeated bar.
- `p0_3_preview_labels.py`: renders a preview with the skeleton, the current label and a timeline bar, used to check labels by eye.

- `p4_predict.py --gt`: shows the true label from `labels.csv` and a red frame when the prediction is wrong (for the demo video). Default model is now E9 (the final model).

## Unchanged
- `p1_2_post_processing.py`, `utils/viser_test.py` and `ex2_mnist.py` are unchanged and not used by the pipeline.
