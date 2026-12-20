# [MOD] New file. Stage visual effects for the demo (replaces the flat shapes of graphics.py
# by default; `p4_predict.py --fx classic` keeps the old ones).
#
# Everything is drawn by code (no copyrighted images). Effects are rendered on a half-size
# layer, blurred for bloom and added on top of the frame, like an additive "glow" TOP chain.
#   ANGEL   : warm golden light from above, slowly turning light rays, glowing halo,
#             light-line wings from the shoulders, sparkles rising from the hands
#   DEVIL   : red / magenta grade, pulsing dark vignette, glowing horns, embers rising,
#             chromatic aberration
#   BETWEEN : the frame is split at the body centre - angel light on one side, devil grade
#             on the other - with a glowing glitch seam
#   IDLE    : no effect
# Each class has an intensity that fades in / out over a few frames, so changes are smooth.

import numpy as np
import cv2

CLASSES = ["ANGEL", "DEVIL", "BETWEEN", "IDLE"]
GOLD = np.array([120, 215, 255], np.float32)      # BGR
WHITE_GOLD = (200, 240, 255)
RED = np.array([60, 20, 235], np.float32)
MAGENTA = np.array([170, 40, 200], np.float32)


class Particles:
    def __init__(self, rng, n_max=260):
        self.rng = rng
        self.p = np.zeros((0, 7), np.float32)       # x, y, vx, vy, life, max_life, size
        self.n_max = n_max

    def spawn(self, n, x, y, spread, vy, vx_spread, life, size):
        if n <= 0:
            return
        r = self.rng
        new = np.stack([x + r.normal(0, spread, n), y + r.normal(0, spread * 0.5, n),
                        r.normal(0, vx_spread, n), vy * r.uniform(0.6, 1.4, n),
                        np.zeros(n), life * r.uniform(0.6, 1.3, n), size * r.uniform(0.6, 1.4, n)], 1)
        self.p = np.concatenate([self.p, new.astype(np.float32)])[-self.n_max:]

    def step(self):
        if len(self.p):
            self.p[:, 0] += self.p[:, 2] + 0.6 * np.sin(self.p[:, 4] * 0.3 + self.p[:, 1] * 0.02)
            self.p[:, 1] += self.p[:, 3]
            self.p[:, 4] += 1
            self.p = self.p[self.p[:, 4] < self.p[:, 5]]

    def draw(self, layer, color_a, color_b=None):
        for x, y, _, _, life, ml, sz in self.p:
            f = 1.0 - life / ml
            c = color_a if color_b is None else tuple(int(a * f + b * (1 - f)) for a, b in zip(color_a, color_b))
            c = tuple(int(v * min(1.0, 1.6 * f)) for v in c)
            cv2.circle(layer, (int(x), int(y)), max(1, int(sz * (0.5 + f))), c, -1, cv2.LINE_AA)


class StageFX:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.inten = {c: 0.0 for c in CLASSES}
        self.t = 0
        self.sparks = Particles(self.rng)
        self.embers = Particles(self.rng)
        self.cache = {}

    # ---------- helpers
    def _grad(self, h, w):
        key = ("grad", h, w)
        if key not in self.cache:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            top = np.clip(1.0 - yy / (0.75 * h), 0, 1) ** 1.6
            r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
            vign = np.clip(1.0 - 0.75 * np.clip(r - 0.35, 0, None) ** 1.4, 0, 1)
            self.cache[key] = (top[..., None], vign[..., None])
        return self.cache[key]

    @staticmethod
    def _bloom(layer, k1=9, k2=41):
        # wide glow computed at quarter size (fast), narrow glow at full size
        h, w = layer.shape[:2]
        q = cv2.resize(layer, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        q = cv2.GaussianBlur(q, (k2 // 4 * 2 + 1, k2 // 4 * 2 + 1), 0)
        wide = cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.add(cv2.add(layer, cv2.GaussianBlur(layer, (k1, k1), 0)), cv2.add(wide, wide))

    def _anchors(self, kp, sc):
        if kp is None or not np.isfinite(kp[[0, 11, 12]]).all():
            return None
        k = kp * sc
        sh_l, sh_r = k[11], k[12]
        s = max(8.0, float(np.linalg.norm(sh_l - sh_r)))
        nose = k[0]
        up = np.array([0, -1], np.float32)
        return dict(s=s, nose=nose, head_top=nose + up * 0.75 * s, sh_l=sh_l, sh_r=sh_r,
                    sh_c=(sh_l + sh_r) / 2, wr_l=k[15], wr_r=k[16], ear_l=k[7], ear_r=k[8])

    # ---------- per-class layers (half resolution)
    def _angel_layer(self, L, a, i):
        h, w = L.shape[:2]
        t = self.t
        if a is not None:
            src = a["head_top"] - np.array([0, 1.2 * a["s"]])
            n_rays = 7
            for r in range(n_rays):
                ang = np.deg2rad(90 + (r - (n_rays - 1) / 2) * 13 + 6 * np.sin(t * 0.04 + r))
                length = 1.6 * h
                d1 = np.array([np.cos(ang - 0.035), np.sin(ang - 0.035)]) * length
                d2 = np.array([np.cos(ang + 0.035), np.sin(ang + 0.035)]) * length
                pts = np.array([src, src + d1, src + d2], np.int32)
                v = 0.07 + 0.05 * np.sin(t * 0.09 + r * 1.7)
                cv2.fillConvexPoly(L, pts, tuple(int(c * v) for c in WHITE_GOLD), cv2.LINE_AA)
            L[:] = cv2.resize(cv2.GaussianBlur(cv2.resize(L, (w // 4, h // 4)), (0, 0), 2), (w, h))
            # halo
            ht = a["head_top"]; s = a["s"]
            bob = 3 * np.sin(t * 0.12)
            cv2.ellipse(L, (int(ht[0]), int(ht[1] - 0.25 * s + bob)), (int(0.42 * s), int(0.11 * s)), 0, 0, 360,
                        (210, 245, 255), max(2, int(s * 0.05)), cv2.LINE_AA)
            # light-line wings
            for side, sh in ((1, a["sh_l"]), (-1, a["sh_r"])):
                for k in range(6):
                    ax = (int(s * (0.9 + 0.22 * k)), int(s * (0.45 + 0.1 * k)))
                    cx = int(sh[0] + side * s * (0.55 + 0.18 * k)); cy = int(sh[1] - s * 0.25)
                    flap = 6 * np.sin(t * 0.15 + k * 0.4)
                    start, end = (180, 330) if side < 0 else (210, 360)
                    cv2.ellipse(L, (cx, cy), ax, side * (-12 + flap), start, end,
                                (160, 225, 255), 2, cv2.LINE_AA)
            for wr in (a["wr_l"], a["wr_r"]):
                if np.isfinite(wr).all() and 0 <= wr[1] < h:
                    self.sparks.spawn(int(3 * i), wr[0], wr[1], s * 0.15, -2.2, 0.6, 45, 2.2)
            self.sparks.spawn(int(2 * i), a["sh_c"][0], a["head_top"][1], s * 0.9, -1.5, 0.5, 60, 1.8)

    def _devil_layer(self, L, a, i):
        h, w = L.shape[:2]
        t = self.t
        self.embers.spawn(int(4 * i), w / 2, h + 5, w * 0.35, -3.0, 0.9, 70, 2.4)
        if a is not None:
            s = a["s"]
            flick = 1.0 + 0.08 * np.sin(t * 0.7)
            for side, ear in ((1, a["ear_l"]), (-1, a["ear_r"])):
                base = (a["head_top"] * 0.5 + ear * 0.5) if np.isfinite(ear).all() else a["head_top"]
                base = a["head_top"] + np.array([side * 0.22 * a["s"], 0.12 * a["s"]])
                b1 = base + np.array([-side * 0.07 * s, 0.03 * s]); b2 = base + np.array([side * 0.07 * s, 0.0])
                tip = base + np.array([side * 0.20 * s, -0.42 * s * flick])
                mid = base + np.array([side * 0.17 * s, -0.17 * s])
                pts = np.array([b1, mid * 0.9 + b1 * 0.1, tip, mid, b2], np.int32)
                cv2.fillPoly(L, [pts], (40, 30, 255), cv2.LINE_AA)
                cv2.polylines(L, [pts], True, (120, 160, 255), 2, cv2.LINE_AA)
            for wr in (a["wr_l"], a["wr_r"]):
                if np.isfinite(wr).all() and 0 <= wr[1] < h:
                    self.embers.spawn(int(2 * i), wr[0], wr[1], s * 0.12, -2.5, 0.7, 35, 2.6)

    # ---------- main
    def draw(self, frame, label, kp_px, vis=None):
        """Large frames are processed at half size (speed), then scaled back."""
        H, W = frame.shape[:2]
        if W > 1000:
            small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            out = self._draw(small, label, None if kp_px is None else kp_px * 0.5)
            return frame if out is small else cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)
        return self._draw(frame, label, kp_px)

    def _draw(self, frame, label, kp_px):
        self.t += 1
        for c in CLASSES:
            target = 1.0 if c == label else 0.0
            self.inten[c] += (target - self.inten[c]) * 0.22
        ia, idv, ib = self.inten["ANGEL"], self.inten["DEVIL"], self.inten["BETWEEN"]
        self.sparks.step(); self.embers.step()
        if ia + idv + ib < 0.02 and not len(self.sparks.p) and not len(self.embers.p):
            return frame

        H, W = frame.shape[:2]
        sc = 1.0
        h, w = int(H * sc), int(W * sc)
        a = self._anchors(kp_px, sc)
        top, vign = self._grad(H, W)
        f = frame.astype(np.float32)

        # where BETWEEN splits the frame (body centre)
        split = int(a["sh_c"][0] / sc) if a is not None else W // 2
        ramp = np.clip((np.arange(W, dtype=np.float32) - split) / (0.04 * W) + 0.5, 0, 1)[None, :, None]
        # side weights: angel on the left half of the image, devil on the right
        wa = ia + ib * (1 - ramp)
        wd = idv + ib * ramp

        # colour grade
        lum = f.mean(axis=2, keepdims=True)
        angel_g = f * 1.0 + top * GOLD * 0.30 + 8
        devil_g = (0.65 * f + 0.35 * lum) * (RED / 255.0 * 1.1 + 0.45)
        pulse = 0.85 + 0.15 * np.sin(self.t * 0.42)
        devil_g = devil_g * (vign * pulse + (1 - pulse) * 0.6)
        f = f * (1 - np.clip(wa + wd, 0, 1)) + angel_g * wa + devil_g * wd

        # effect layers
        L = np.zeros((h, w, 3), np.uint8)
        if ia > 0.02 or ib > 0.02:
            La = np.zeros_like(L)
            self._angel_layer(La, a, max(ia, ib))
            self.sparks.draw(La, (230, 250, 255), (120, 200, 255))
            La = self._bloom(La)
            wl = cv2.resize(wa[0, :, 0], (w, 1))[0][None, :, None] if ib > 0.02 else ia
            L = cv2.add(L, (La.astype(np.float32) * wl).astype(np.uint8))
        if idv > 0.02 or ib > 0.02:
            Ld = np.zeros_like(L)
            self._devil_layer(Ld, a, max(idv, ib))
            self.embers.draw(Ld, (90, 200, 255), (30, 30, 200))
            Ld = self._bloom(Ld)
            wl = cv2.resize(wd[0, :, 0], (w, 1))[0][None, :, None] if ib > 0.02 else idv
            L = cv2.add(L, (Ld.astype(np.float32) * wl).astype(np.uint8))
        else:
            # embers still alive after DEVIL ended
            if len(self.embers.p):
                Ld = np.zeros_like(L); self.embers.draw(Ld, (90, 200, 255), (30, 30, 200))
                L = cv2.add(L, self._bloom(Ld))
        if ia <= 0.02 and ib <= 0.02 and len(self.sparks.p):
            La = np.zeros_like(L); self.sparks.draw(La, (230, 250, 255), (120, 200, 255))
            L = cv2.add(L, self._bloom(La))

        out = np.clip(f + cv2.resize(L, (W, H)).astype(np.float32), 0, 255).astype(np.uint8)

        # chromatic aberration (DEVIL) and glitch seam (BETWEEN)
        ca = int(round(6 * max(idv, 0.6 * ib)))
        if ca > 0:
            b, g, r = cv2.split(out)
            out = cv2.merge([np.roll(b, -ca, axis=1), g, np.roll(r, ca, axis=1)])
        if ib > 0.05:
            seam = np.zeros((H, W, 3), np.uint8)
            cv2.line(seam, (split, 0), (split, H), (255, 220, 255), 3, cv2.LINE_AA)
            out = cv2.add(out, (self._bloom(seam, 9, 31).astype(np.float32) * ib).astype(np.uint8))
            if self.rng.random() < 0.35 * ib:
                for _ in range(int(self.rng.integers(2, 6))):
                    y0 = int(self.rng.integers(0, H - 20)); hh = int(self.rng.integers(6, 40))
                    out[y0:y0 + hh] = np.roll(out[y0:y0 + hh], int(self.rng.integers(-40, 40)), axis=1)
        return out
