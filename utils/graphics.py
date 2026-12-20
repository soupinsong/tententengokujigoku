# [MOD] New file: stage graphics drawn only with OpenCV shapes (no copyrighted
# images). Optional: put your own transparent PNGs in assets/ (angel.png,
# devil.png, between.png); they are alpha-blended over the head.
from pathlib import Path

import cv2
import numpy as np

NOSE, L_EAR, R_EAR = 0, 7, 8
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24

GOLD = (60, 210, 255)      # BGR
WHITE = (250, 250, 255)
RED = (40, 40, 230)
DARK_RED = (20, 0, 150)
CLASS_COLORS = {"ANGEL": (255, 230, 150), "DEVIL": (60, 60, 235),
                "BETWEEN": (230, 120, 230), "IDLE": (180, 180, 180)}


def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def _anchors(kp_px):
    """kp_px: (33, 2) pixel coords. Returns head centre, head top, shoulder
    centre, hip centre, shoulder width."""
    sh_l, sh_r = kp_px[L_SH], kp_px[R_SH]
    s = max(float(np.linalg.norm(sh_l - sh_r)), 20.0)
    sh_c = (sh_l + sh_r) / 2
    head = (kp_px[NOSE] + (kp_px[L_EAR] + kp_px[R_EAR]) / 2) / 2
    up = head - sh_c
    up = up / (np.linalg.norm(up) + 1e-6)
    head_top = head + up * 0.45 * s
    hip_c = (kp_px[L_HIP] + kp_px[R_HIP]) / 2
    return head, head_top, sh_c, hip_c, s, up


def _glow(frame, layer, mask, alpha=0.8, blur=15):
    """Blend `layer` where `mask` is set, plus a soft glow around it.
    Only the bounding box of the mask is processed (keeps the demo fast)."""
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        return frame
    H, W = mask.shape
    pad = 2 * blur
    x0, x1 = max(x - pad, 0), min(x + w + pad, W)
    y0, y1 = max(y - pad, 0), min(y + h + pad, H)
    m = mask[y0:y1, x0:x1]
    g = cv2.GaussianBlur(m, (0, 0), blur / 3)
    a = cv2.addWeighted(m, alpha, g, 0.35, 0)
    a3 = cv2.merge([a, a, a])
    roi = frame[y0:y1, x0:x1]
    lay = np.ascontiguousarray(layer[y0:y1, x0:x1])
    # roi * (1 - a) + layer * a, done in uint8 (much faster than float numpy)
    blended = cv2.add(cv2.multiply(lay, a3, scale=1 / 255),
                      cv2.multiply(np.ascontiguousarray(roi), cv2.bitwise_not(a3), scale=1 / 255))
    out = frame.copy()
    out[y0:y1, x0:x1] = blended
    return out


def _draw_halo(layer, mask, head_top, s, up):
    c = head_top + up * 0.18 * s
    axes = (int(0.38 * s), int(0.11 * s))
    th = max(3, int(0.06 * s))
    cv2.ellipse(layer, _pt(c), axes, 0, 0, 360, GOLD, th, cv2.LINE_AA)
    cv2.ellipse(mask, _pt(c), axes, 0, 0, 360, 255, th, cv2.LINE_AA)


def _wing(sh, side, s, up):
    """Polygon for one wing starting just outside shoulder `sh`; side = -1 (image left) or +1."""
    right = np.array([-up[1], up[0]]) * side
    root = sh + right * 0.1 * s
    shape = [(0.0, 0.0), (0.35, 0.55), (0.8, 0.85), (1.25, 0.8), (1.15, 0.45),
             (1.05, 0.15), (0.85, -0.15), (0.55, -0.35), (0.25, -0.3)]
    return np.array([root + right * r * s + up * h * s for r, h in shape], dtype=np.int32)


def _draw_wings(layer, mask, kp_px, s, up, sides=(-1, 1)):
    left_first = kp_px[L_SH][0] < kp_px[R_SH][0]
    sh_pts = {-1: kp_px[L_SH] if left_first else kp_px[R_SH],
              1: kp_px[R_SH] if left_first else kp_px[L_SH]}
    for side in sides:
        poly = _wing(sh_pts[side], side, s, up)
        cv2.fillPoly(layer, [poly], WHITE, cv2.LINE_AA)
        cv2.fillPoly(mask, [poly], 190, cv2.LINE_AA)
        for k in range(2, len(poly) - 1, 2):     # feather lines
            cv2.line(layer, tuple(int(v) for v in poly[0]), tuple(int(v) for v in poly[k]),
                     (215, 205, 190), 2, cv2.LINE_AA)


def _draw_horns(layer, mask, head, head_top, s, up, sides=(-1, 1)):
    right = np.array([-up[1], up[0]])
    for side in sides:
        base = head_top + right * side * 0.2 * s - up * 0.2 * s
        tip = base + up * 0.38 * s + right * side * 0.14 * s
        w = right * 0.09 * s
        poly = np.array([base - w, base + w, tip], dtype=np.int32)
        cv2.fillPoly(layer, [poly], RED, cv2.LINE_AA)
        cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA)
        cv2.polylines(layer, [poly], True, DARK_RED, 2, cv2.LINE_AA)


def _draw_tail(layer, mask, hip_c, s, up, side=1):
    """S-shaped tail from the hip centre, hanging out to one side, arrow tip."""
    right = np.array([-up[1], up[0]]) * side
    u = np.linspace(0, 1, 30)
    curve = np.array([hip_c + right * (0.1 + 0.8 * t) * s
                      - up * (0.35 * np.sin(np.pi * t)) * s
                      + up * (0.25 * t * t) * s for t in u], dtype=np.int32)
    th = max(3, int(0.06 * s))
    cv2.polylines(layer, [curve], False, RED, th, cv2.LINE_AA)
    cv2.polylines(mask, [curve], False, 255, th, cv2.LINE_AA)
    tip = curve[-1].astype(np.float32)
    d = (curve[-1] - curve[-4]).astype(np.float32)
    d /= np.linalg.norm(d) + 1e-6
    n = np.array([-d[1], d[0]])
    tri = np.array([tip + d * 0.18 * s, tip + n * 0.1 * s, tip - n * 0.1 * s], dtype=np.int32)
    cv2.fillPoly(layer, [tri], RED, cv2.LINE_AA)
    cv2.fillPoly(mask, [tri], 255, cv2.LINE_AA)


_SOLID_CACHE = {}


def _tint(frame, color, strength, x0=0, x1=None):
    x1 = frame.shape[1] if x1 is None else x1
    if x1 <= x0:
        return frame
    key = (frame.shape, color)
    if key not in _SOLID_CACHE:
        solid = np.empty_like(frame)
        solid[:] = color
        _SOLID_CACHE[key] = solid
    solid = _SOLID_CACHE[key]
    if x0 == 0 and x1 == frame.shape[1]:
        return cv2.addWeighted(frame, 1 - strength, solid, strength, 0)
    frame[:, x0:x1] = cv2.addWeighted(np.ascontiguousarray(frame[:, x0:x1]), 1 - strength,
                                      np.ascontiguousarray(solid[:, x0:x1]), strength, 0)
    return frame


def overlay_png(frame, png_rgba, centre, width):
    """Alpha-blend a transparent PNG (H, W, 4) centred at `centre` with given width."""
    h0, w0 = png_rgba.shape[:2]
    width = max(int(width), 8)
    height = int(h0 * width / w0)
    img = cv2.resize(png_rgba, (width, height), interpolation=cv2.INTER_AREA)
    x0, y0 = int(centre[0] - width / 2), int(centre[1] - height / 2)
    H, W = frame.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + width, W), min(y0 + height, H)
    if xa >= xb or ya >= yb:
        return frame
    crop = img[ya - y0:yb - y0, xa - x0:xb - x0]
    a = crop[:, :, 3:4].astype(np.float32) / 255.0
    roi = frame[ya:yb, xa:xb].astype(np.float32)
    frame[ya:yb, xa:xb] = (roi * (1 - a) + crop[:, :, :3].astype(np.float32) * a).astype(np.uint8)
    return frame


class StageGraphics:
    def __init__(self, asset_dir=None):
        self.pngs = {}
        if asset_dir is not None:
            for name in ["angel", "devil", "between"]:
                p = Path(asset_dir) / f"{name}.png"
                if p.exists():
                    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                    if img is not None and img.shape[2] == 4:
                        self.pngs[name.upper()] = img

    def draw(self, frame, label, kp_px, vis=None):
        """frame: BGR image, label: class name, kp_px: (33, 2) pixel coords or None,
        vis: (33,) visibility (optional; the tail is skipped when hips are off-screen)."""
        if label == "IDLE" or kp_px is None or not np.isfinite(kp_px).all():
            return frame
        head, head_top, sh_c, hip_c, s, up = _anchors(kp_px)
        out = frame.copy()
        layer = np.zeros_like(frame)
        mask = np.zeros(frame.shape[:2], np.uint8)
        W = frame.shape[1]
        mid = int(np.clip(sh_c[0], 0, W))
        hips_seen = (vis is None or min(vis[L_HIP], vis[R_HIP]) >= 0.5) and hip_c[1] < frame.shape[0]

        if label == "ANGEL":
            out = _tint(out, (255, 240, 210), 0.12)
            _draw_wings(layer, mask, kp_px, s, up)
            _draw_halo(layer, mask, head_top, s, up)
        elif label == "DEVIL":
            out = _tint(out, (30, 20, 140), 0.18)
            _draw_horns(layer, mask, head, head_top, s, up)
            if hips_seen:
                _draw_tail(layer, mask, hip_c, s, up)
        elif label == "BETWEEN":
            out = _tint(out, (255, 240, 210), 0.12, 0, mid)
            out = _tint(out, (30, 20, 140), 0.18, mid, W)
            _draw_wings(layer, mask, kp_px, s, up, sides=(-1,))
            _draw_halo(layer, mask, head_top, s, up)
            mask[:, mid:] = 0                   # halo only on the angel half
            _draw_horns(layer, mask, head, head_top, s, up, sides=(1,))
            if hips_seen:
                _draw_tail(layer, mask, hip_c, s, up, side=1)
            cv2.line(out, (mid, 0), (mid, frame.shape[0]), (200, 200, 200), 1, cv2.LINE_AA)
        out = _glow(out, layer, mask)

        if label in self.pngs:
            out = overlay_png(out, self.pngs[label], head_top, 1.6 * s)
        return out


def draw_hud(frame, label, prob, probs, classes, fps=None, raw_label=None):
    """Top-left box: smoothed label, its probability, per-class bars, fps."""
    x, y, w = 12, 12, 260
    h = 58 + 20 * len(classes) + (18 if fps is not None else 0)
    over = frame.copy()
    cv2.rectangle(over, (x, y), (x + w, y + h), (20, 20, 20), -1)
    frame = cv2.addWeighted(over, 0.55, frame, 0.45, 0)
    col = CLASS_COLORS.get(label, (255, 255, 255))
    cv2.putText(frame, f"{label}", (x + 10, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    cv2.putText(frame, f"p={prob:.2f}", (x + 170, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (230, 230, 230), 1, cv2.LINE_AA)
    for i, c in enumerate(classes):
        yy = y + 50 + 20 * i
        p = float(probs[i]) if probs is not None else 0.0
        cv2.putText(frame, c[:7], (x + 10, yy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (220, 220, 220), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (x + 80, yy + 2), (x + 80 + int(160 * p), yy + 14),
                      CLASS_COLORS.get(c, (200, 200, 200)), -1)
        cv2.rectangle(frame, (x + 80, yy + 2), (x + 240, yy + 14), (120, 120, 120), 1)
    if fps is not None:
        txt = f"{fps:.1f} fps" + (f"  raw: {raw_label}" if raw_label else "")
        cv2.putText(frame, txt, (x + 10, y + h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (200, 200, 200), 1, cv2.LINE_AA)
    return frame
