# [MOD] New file: preprocessing shared by dataset creation (p2), training
# augmentation (p3) and inference (p4), so train and demo use the exact same
# feature pipeline.
#
# Raw keypoint file (from p1): (T, 33, 4) = MediaPipe image landmarks
#   x, y in [0, 1] (normalized by image width / height), z (same scale as x),
#   visibility. Frames without a detected person are all-NaN.
import json
from pathlib import Path

import numpy as np

L_SHOULDER, R_SHOULDER = 11, 12


# ---------------------------------------------------------------
# Loading
# ---------------------------------------------------------------
def load_keypoints(keypoint_dir, video_id):
    """Return (raw (T,33,4) float32 with NaN for missing frames, meta dict)."""
    keypoint_dir = Path(keypoint_dir)
    raw = np.load(keypoint_dir / f"{video_id}.npy").astype(np.float32)
    with open(keypoint_dir / f"{video_id}_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    if raw.ndim != 3 or raw.shape[1:] != (33, 4):
        raise ValueError(f"{video_id}: expected (T, 33, 4), got {raw.shape}")
    return raw, meta


def missing_mask(raw):
    """(T,) bool: True where MediaPipe found no person in that frame."""
    return ~np.isfinite(raw[:, :, :3]).all(axis=(1, 2))


def count_low_visibility(raw, threshold):
    """Number of (frame, point) pairs with visibility < threshold (detected frames only)."""
    vis = raw[:, :, 3]
    detected = ~missing_mask(raw)
    return int((vis[detected] < threshold).sum()), int(detected.sum() * raw.shape[1])


# ---------------------------------------------------------------
# Missing frames
# ---------------------------------------------------------------
def fill_missing(xyz):
    """Linear interpolation over time for all-NaN frames; edges use the nearest
    valid frame (forward/backward fill). xyz: (T, P, C). Returns a copy."""
    out = xyz.copy()
    miss = ~np.isfinite(out).all(axis=(1, 2))
    if miss.all() or not miss.any():
        return out
    t = np.arange(len(out))
    valid = ~miss
    flat = out.reshape(len(out), -1)
    for k in range(flat.shape[1]):
        flat[miss, k] = np.interp(t[miss], t[valid], flat[valid, k])
    return flat.reshape(out.shape)


# ---------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------
def to_pixels(raw, width, height):
    """(T,33,4) normalized -> (T,33,3) pixel coordinates.
    x * width, y * height; MediaPipe z uses roughly the same scale as x, so z * width.
    Needed because YouTube Shorts (9:16) and my own videos (16:9) have different
    aspect ratios: in normalized units one unit of x != one unit of y."""
    xyz = raw[:, :, :3].copy()
    xyz[:, :, 0] *= width
    xyz[:, :, 1] *= height
    xyz[:, :, 2] *= width
    return xyz


def normalize_body(xyz_px, min_scale=1e-3):
    """Subtract the shoulder centre c = (p11 + p12) / 2 and divide by the shoulder
    width s = ||p11 - p12|| (2D, in pixels). If s is ~0 the previous frame's s is
    used. xyz_px: (T, 33, 3) with no NaN. Returns (T, 33, 3)."""
    c = (xyz_px[:, L_SHOULDER] + xyz_px[:, R_SHOULDER]) / 2.0          # (T, 3)
    s = np.linalg.norm(xyz_px[:, L_SHOULDER, :2] - xyz_px[:, R_SHOULDER, :2], axis=1)  # (T,)
    s = s.copy()
    last = None
    for t in range(len(s)):
        if s[t] > min_scale and np.isfinite(s[t]):
            last = s[t]
        else:
            s[t] = last if last is not None else np.nan
    if last is None:                      # never a valid scale
        s[:] = 1.0
    else:                                 # leading frames before the first valid scale
        first_valid = s[np.isfinite(s)][0]
        s[~np.isfinite(s)] = first_valid
    return (xyz_px - c[:, None, :]) / s[:, None, None]


def reliable_mask(raw, vis_threshold=0.5):
    """(T, 33) bool: point detected, visibility >= threshold and inside the image.
    Points outside the frame (e.g. hips / elbows below a close-up webcam) get a
    position guessed by MediaPipe; these guesses carry no information."""
    x, y, v = raw[:, :, 0], raw[:, :, 1], raw[:, :, 3]
    with np.errstate(invalid="ignore"):
        return (np.isfinite(x) & (v >= vis_threshold) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1))


def build_features(raw, meta, points, normalize=True, use_z=True, min_scale=1e-3,
                   mask_unreliable=False, vis_threshold=0.5):
    """Full per-video preprocessing.
    raw: (T,33,4)  ->  feats: (T, len(points), C), miss: (T,) bool
    C = 3 (x, y, z) [+1 reliability flag if mask_unreliable] (z dropped if use_z=False)

    normalize=True : pixel coords -> shoulder-centre / shoulder-width normalization
    normalize=False: MediaPipe's raw normalized image coords as they are (E1 baseline)
    mask_unreliable: points that are off-screen or low-visibility are set to 0 and
                     flagged 0 in an extra channel, so the model can ignore them.
    The point subset is chosen here, at load time, so the saved files always keep
    all 33 points."""
    miss = missing_mask(raw)
    if normalize:
        xyz = to_pixels(raw, meta["width"], meta["height"])
        xyz = fill_missing(xyz)
        if np.isfinite(xyz).all():
            xyz = normalize_body(xyz, min_scale)
    else:
        xyz = fill_missing(raw[:, :, :3].copy())
    xyz = xyz[:, points, :]
    if not use_z:
        xyz = xyz[:, :, :2]
    if mask_unreliable:
        rel = reliable_mask(raw, vis_threshold)[:, points].astype(np.float32)
        if miss.any() and not miss.all():          # missing frames: take the flag from the nearest frames
            r = rel[:, :, None].copy()
            r[miss] = np.nan
            rel = (fill_missing(r)[:, :, 0] >= 0.5).astype(np.float32)
        xyz = np.where(rel[:, :, None] > 0, xyz, 0.0)
        xyz = np.concatenate([xyz, rel[:, :, None]], axis=2)
    return xyz.astype(np.float32), miss


# ---------------------------------------------------------------
# Augmentation (train only)
# ---------------------------------------------------------------
def flip_permutation(points, lr_pairs):
    """Index permutation inside the selected `points` list that swaps left/right."""
    pos = {p: i for i, p in enumerate(points)}
    perm = list(range(len(points)))
    for a, b in lr_pairs:
        if a in pos and b in pos:
            perm[pos[a]], perm[pos[b]] = pos[b], pos[a]
    return np.array(perm)


def augment_window(win, rng, perm, normalized, flip_p=0.5, jitter_std=0.02,
                   rot_deg=10.0, scale_range=(0.9, 1.1), do_flip=True,
                   has_mask=False, shoulder_idx=None, crop_p=0.0, crop_bottom=(0.5, 1.2),
                   crop_top=(1.2, 1.8), crop_side=(1.5, 2.5)):
    """win: (T, P, C). Returns an augmented copy.
    - horizontal flip: x -> -x (normalized) or x -> 1 - x (raw image coords),
      and left/right joints are swapped. The label is kept (BETWEEN stays BETWEEN).
    - small rotation (+-rot_deg) and scale around the window centre (x, y only)
    - Gaussian jitter (std in shoulder-width units)
    - webcam-crop (needs has_mask): a virtual close-up frame around the shoulders
      (edges in shoulder widths, measured on my webcam video); points outside
      it are masked, like hips/arms that leave a close-up webcam image.
    If has_mask, the last channel is the reliability flag; it is never jittered."""
    w = win.copy()
    if has_mask:
        m = w[:, :, -1].copy()
        w = w[:, :, :-1]
    else:
        m = np.ones(w.shape[:2], np.float32)

    if do_flip and rng.random() < flip_p:
        w[:, :, 0] = -w[:, :, 0] if normalized else 1.0 - w[:, :, 0]
        w = w[:, perm, :]
        m = m[:, perm]

    valid = m > 0
    pts = w[:, :, :2][valid] if valid.any() else w[:, :, :2].reshape(-1, 2)
    centre = pts.mean(axis=0)
    # Unit of "one shoulder width": 1 when normalized, image-relative otherwise.
    unit = 1.0 if normalized else max(float(np.std(pts[:, 0])), 1e-3)

    theta = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    scale = rng.uniform(*scale_range)
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]], dtype=np.float32) * scale
    w[:, :, :2] = (w[:, :, :2] - centre) @ R.T + centre
    if w.shape[2] > 2:
        w[:, :, 2] *= scale
    w += rng.normal(0.0, jitter_std * unit, size=w.shape).astype(np.float32)

    if has_mask and shoulder_idx is not None and rng.random() < crop_p:
        ls, rs = shoulder_idx
        c = (w[:, ls, :2] + w[:, rs, :2]) / 2                         # (T, 2), per frame
        sw = np.linalg.norm(w[:, ls, :2] - w[:, rs, :2], axis=1)      # (T,)
        sw = np.where(sw > 1e-6, sw, np.median(sw) + 1e-6)[:, None]
        b, t = rng.uniform(*crop_bottom), rng.uniform(*crop_top)      # image y grows downward
        l, r = rng.uniform(*crop_side), rng.uniform(*crop_side)
        rel = (w[:, :, :2] - c[:, None, :]) / sw[:, :, None]
        inside = (rel[:, :, 1] <= b) & (rel[:, :, 1] >= -t) & (rel[:, :, 0] >= -l) & (rel[:, :, 0] <= r)
        m = m * inside

    if has_mask:
        w = np.where(m[:, :, None] > 0, w, 0.0)
        w = np.concatenate([w, m[:, :, None]], axis=2)
    return w.astype(np.float32)


def resample(feats, miss, fps, target_fps):
    """Linear resampling of (T, P, C) features to target_fps (the reliability
    channel, if any, is re-thresholded by the caller via rounding). miss uses the
    nearest source frame. Returns feats, miss."""
    if abs(fps - target_fps) < 0.5 or len(feats) < 2:
        return feats, miss
    t_src = np.arange(len(feats)) / fps
    t_dst = np.arange(0, t_src[-1] + 1e-9, 1.0 / target_fps)
    flat = feats.reshape(len(feats), -1)
    out = np.stack([np.interp(t_dst, t_src, flat[:, k]) for k in range(flat.shape[1])], 1)
    near = np.clip(np.round(t_dst * fps).astype(int), 0, len(feats) - 1)
    return out.reshape((len(t_dst),) + feats.shape[1:]).astype(np.float32), miss[near]
