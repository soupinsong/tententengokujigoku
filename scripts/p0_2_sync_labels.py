# [MOD] New file. Step 0-2: label YouTube challenge videos by AUDIO SYNC.
#
# Every challenge video dances the same choreography to the same song. So the
# choreography only has to be labelled ONCE on a reference timeline; for every
# other video we find where its audio sits in the reference (offset) and at
# what speed (sped-up TikTok edits), and map the segments over.
#
#   ref_time = rate * video_time + offset   ->   video_time = (ref_time - offset) / rate
#
# Reference = either
#   (a) one hand-labelled video:   --ref-video yt_p01          (its rows in labels.csv)
#   (b) the song file + timeline:  --ref-audio song.mp3 --timeline data/choreo_timeline.csv
#       (choreo_timeline.csv: start_sec,end_sec,label in song time)
#
# Output: data/labels_auto.csv (draft + sync quality per video). Check the drafts
# with p0_3_preview_labels.py, then `--apply` appends the rows of videos with
# status=ok that have no rows in labels.csv yet. Hand-made rows are never changed.
#
# Usage:
#   python scripts/p0_2_sync_labels.py --ref-video yt_p01
#   python scripts/p0_2_sync_labels.py --ref-video yt_p01 --apply
#   python scripts/p0_2_sync_labels.py --ref-audio D:/music/tententen.mp3 --timeline data/choreo_timeline.csv --videos me_s2_01

import os
import sys
import argparse

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import config as C
from utils.media import load_audio, onset_envelope, stretch, best_offset, ENV_RATE
from utils.pose_features import load_keypoints

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4a", ".mp3", ".wav")
AUTO_CSV = C.ROOT / "data" / "labels_auto.csv"
RATES = np.round(np.arange(0.85, 1.351, 0.01), 3)   # playback speed relative to the reference


def video_path(vid):
    for ext in VIDEO_EXTS:
        p = C.RAW_VIDEO_DIR / f"{vid}{ext}"
        if p.exists():
            return p
    return None


def sync(ref_env, tgt_env):
    """Search playback rate and offset. Returns dict with rate, offset_sec, score, z."""
    best = None
    for r in RATES:
        lag, score, z = best_offset(ref_env, stretch(tgt_env, r))
        if best is None or score > best["score"]:
            best = {"rate": float(r), "offset_sec": lag / ENV_RATE, "score": score, "z": z}
    # refine the rate around the best value
    for r in np.round(np.arange(best["rate"] - 0.009, best["rate"] + 0.0091, 0.001), 4):
        lag, score, z = best_offset(ref_env, stretch(tgt_env, r))
        if score > best["score"]:
            best = {"rate": float(r), "offset_sec": lag / ENV_RATE, "score": score, "z": z}
    return best


def consistency(ref_env, tgt_env, rate, offset_sec, chunk_sec=4.0, min_chunk_z=6.0):
    """Align every 4 s chunk of the video against the WHOLE reference. Jump cuts
    or re-edited parts show up as confidently matched chunks whose offset differs
    from the global one. Returns (max deviation in s, number of confident chunks)."""
    t = stretch(tgt_env, rate)
    n = int(chunk_sec * ENV_RATE)
    off = int(round(offset_sec * ENV_RATE))
    devs = []
    for c0 in range(0, len(t) - n + 1, n):
        chunk = t[c0:c0 + n]
        if chunk.std() < 0.3:                   # silence / no onsets
            continue
        lag, best, z = best_offset(ref_env, chunk, min_overlap=1.0)
        if z < min_chunk_z:                     # chunk too ambiguous to judge
            continue
        # Songs repeat (same beat pattern several times): if the chunk also fits
        # almost as well at the expected position, it is not a cut.
        e = c0 + off
        if 0 <= e and e + n <= len(ref_env):
            here = float(np.dot(ref_env[e:e + n], chunk)) / n
            if here >= 0.8 * best:
                devs.append(0.0)
                continue
        devs.append(abs(lag - e) / ENV_RATE)
    return (max(devs) if devs else float("nan")), len(devs)


# ---------------------------------------------------------------
# Pose refinement: the song repeats the same bar many times, so audio alone can
# lock onto the wrong repetition (off by one bar, ~1.7 s). The choreography
# itself decides: we compare the wrist trajectories (relative to the shoulders)
# with the reference around the audio offset, also with left/right mirrored.
# ---------------------------------------------------------------
POSE_RATE = 30.0


def wrist_series(vid):
    """(N, 4) at 30 Hz: left/right wrist (x, y) relative to the shoulder centre,
    in shoulder widths. Returns (series, mirrored series)."""
    raw, meta = load_keypoints(C.RAW_KEYPOINT_DIR, vid)
    xy = raw[:, :, :2] * [meta["width"], meta["height"]]
    c = (xy[:, 11] + xy[:, 12]) / 2
    sw = np.linalg.norm(xy[:, 11] - xy[:, 12], axis=1)[:, None]
    lw, rw = (xy[:, 15] - c) / sw, (xy[:, 16] - c) / sw
    f = np.concatenate([lw, rw], axis=1)                        # (T, 4)
    t = np.arange(len(f)) / meta["fps"]
    tq = np.arange(0, t[-1], 1 / POSE_RATE)
    f = np.stack([np.interp(tq, t[np.isfinite(f[:, k])], f[np.isfinite(f[:, k]), k]) for k in range(4)], 1)
    mir = np.stack([-f[:, 2], f[:, 3], -f[:, 0], f[:, 1]], 1)   # swap L/R and flip x
    return f, mir


def pose_score(ref, tgt, rate, offset_sec):
    """Mean Pearson correlation of the 4 wrist channels where the clips overlap."""
    tq = np.arange(len(tgt)) / POSE_RATE
    ri = (rate * tq + offset_sec) * POSE_RATE                   # reference index for each target frame
    ok = (ri >= 0) & (ri <= len(ref) - 1)
    if ok.sum() < 0.6 * min(len(tgt), len(ref) / max(rate, 1e-6)):
        return -1.0
    rs = np.stack([np.interp(ri[ok], np.arange(len(ref)), ref[:, k]) for k in range(4)], 1)
    ts = tgt[ok]
    cs = [np.corrcoef(rs[:, k], ts[:, k])[0, 1] for k in range(4) if rs[:, k].std() > 1e-6 and ts[:, k].std() > 1e-6]
    return float(np.mean(cs)) if cs else -1.0


def refine_with_pose(ref_vid, vid, rate, offset_sec, search=2.5, step=1 / 30):
    ref, _ = wrist_series(ref_vid)
    tgt, mir = wrist_series(vid)
    at_audio = max(pose_score(ref, tgt, rate, offset_sec), pose_score(ref, mir, rate, offset_sec))
    best = (at_audio, offset_sec, False)
    for o in np.arange(offset_sec - search, offset_sec + search + 1e-9, step):
        for m, series in ((False, tgt), (True, mir)):
            sc = pose_score(ref, series, rate, o)
            if sc > best[0]:
                best = (sc, float(o), m)
    return {"pose_r_audio": at_audio, "pose_r": best[0], "offset_sec": best[1], "mirrored": best[2]}


def map_segments(timeline, rate, offset_sec, duration, margin, min_len):
    rows = []
    for _, seg in timeline.iterrows():
        a = (seg["start_sec"] - offset_sec) / rate + margin
        b = (seg["end_sec"] - offset_sec) / rate - margin
        a, b = max(a, 0.0), min(b, duration)
        if b - a >= min_len:
            rows.append((round(a, 2), round(b, 2), seg["label"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ref-video", help="hand-labelled reference video_id (e.g. yt_p01)")
    g.add_argument("--ref-audio", help="song audio file (use with --timeline)")
    ap.add_argument("--timeline", default=str(C.ROOT / "data" / "choreo_timeline.csv"))
    ap.add_argument("--videos", nargs="*", help="video_ids to sync (default: all yt_* videos)")
    ap.add_argument("--margin", type=float, default=0.15,
                    help="shrink each mapped segment by this many seconds per side")
    ap.add_argument("--min-len", type=float, default=0.5)
    ap.add_argument("--min-z", type=float, default=8.0, help="sync peak z-score needed for status=ok")
    ap.add_argument("--max-dev", type=float, default=0.25, help="max local offset deviation (s) for status=ok")
    ap.add_argument("--apply", action="store_true", help="append status=ok rows to labels.csv")
    ap.add_argument("--no-pose", action="store_true", help="skip the pose refinement")
    ap.add_argument("--min-pose-r", type=float, default=0.5, help="wrist-trajectory correlation needed for ok")
    a = ap.parse_args()

    labels = pd.read_csv(C.LABELS_CSV, comment="#", skipinitialspace=True)
    if a.ref_video:
        timeline = labels[labels["video_id"] == a.ref_video][["start_sec", "end_sec", "label"]]
        if not len(timeline):
            print(f"[INFO] {a.ref_video} has no rows in labels.csv yet: showing the sync table only.")
        ref_path = video_path(a.ref_video)
        assert ref_path is not None, f"no video file for {a.ref_video}"
    else:
        timeline = pd.read_csv(a.timeline, comment="#", skipinitialspace=True)
        ref_path = a.ref_audio
    ref_env = onset_envelope(load_audio(ref_path))
    print(f"reference: {ref_path}  ({len(ref_env) / ENV_RATE:.1f}s, {len(timeline)} segments)")

    if a.videos:
        vids = a.videos
    else:
        vids = sorted(os.path.splitext(f)[0] for f in os.listdir(C.RAW_VIDEO_DIR)
                      if f.startswith("yt_") and f.lower().endswith(VIDEO_EXTS))
    vids = [v for v in vids if v != a.ref_video]

    sources = None
    if C.SOURCES_CSV.exists():
        sources = pd.read_csv(C.SOURCES_CSV, comment="#", skipinitialspace=True)

    out = []
    use_pose = bool(a.ref_video) and not a.no_pose and (C.RAW_KEYPOINT_DIR / f"{a.ref_video}.npy").exists()
    print(f"\n{'video_id':16s} {'rate':>6s} {'audio_off':>9s} {'z':>6s} {'maxdev':>7s} "
          f"{'pose_off':>8s} {'r_audio':>7s} {'r_pose':>6s} {'mirr':>4s} {'#seg':>5s}  status")
    for vid in vids:
        p = video_path(vid)
        if p is None:
            print(f"{vid:16s} no file")
            continue
        y = load_audio(p)
        env = onset_envelope(y)
        dur = len(y) / 16000.0
        if len(env) < ENV_RATE * 2:
            print(f"{vid:16s} no/short audio -> label by hand")
            continue
        s = sync(ref_env, env)
        dev, nchunks = consistency(ref_env, env, s["rate"], s["offset_sec"])
        audio_off = s["offset_sec"]
        pr = None
        if use_pose and (C.RAW_KEYPOINT_DIR / f"{vid}.npy").exists():
            pr = refine_with_pose(a.ref_video, vid, s["rate"], audio_off)
            s["offset_sec"] = pr["offset_sec"]
        segs = map_segments(timeline, s["rate"], s["offset_sec"], dur, a.margin, a.min_len)
        reasons = []
        if pr is not None:
            # the choreography decides: a good wrist match overrides audio warnings
            if pr["pose_r"] < a.min_pose_r:
                reasons.append("poses do not match")
        else:
            if s["z"] < a.min_z:
                reasons.append("weak sync")
            if np.isfinite(dev) and dev > a.max_dev:
                reasons.append("edits/cuts?")
        if not segs and len(timeline):
            reasons.append("no overlap")
        status = "ok" if not reasons else "CHECK: " + ", ".join(reasons)
        po = f"{pr['offset_sec']:8.2f} {pr['pose_r_audio']:7.2f} {pr['pose_r']:6.2f} {'yes' if pr['mirrored'] else 'no':>4s}" \
            if pr else f"{'-':>8s} {'-':>7s} {'-':>6s} {'-':>4s}"
        print(f"{vid:16s} {s['rate']:6.3f} {audio_off:9.2f} {s['z']:6.1f} {dev:7.2f} {po} {len(segs):5d}  {status}")

        source, person = ("self_s2", "me") if vid.startswith("me_s2_") else ("youtube", vid.split("_", 1)[1])
        if source == "youtube" and sources is not None and "person" in sources:
            m = sources[sources["video_id"] == vid]
            if len(m):
                person = str(m["person"].iloc[0]).strip()
        for st, en, lab in segs:
            out.append({"video_id": vid, "source": source, "person": person, "start_sec": st,
                        "end_sec": en, "label": lab, "sync_rate": s["rate"],
                        "sync_offset_sec": round(s["offset_sec"], 3), "audio_offset_sec": round(audio_off, 3),
                        "sync_z": round(s["z"], 1),
                        "pose_r": round(pr["pose_r"], 3) if pr else "",
                        "mirrored": pr["mirrored"] if pr else "",
                        "sync_max_dev_sec": round(dev, 3) if np.isfinite(dev) else "",
                        "status": status})

    df = pd.DataFrame(out)
    df.to_csv(AUTO_CSV, index=False)
    print(f"\nDraft labels -> {AUTO_CSV}  ({len(df)} rows). Check them with p0_3_preview_labels.py.")

    if a.apply and len(df):
        have = set(labels["video_id"].astype(str))
        add = df[(df["status"] == "ok") & (~df["video_id"].isin(have))]
        if len(add):
            with open(C.LABELS_CSV, "a", encoding="utf-8", newline="") as fh:
                for _, r in add.iterrows():
                    fh.write(f"{r.video_id},{r.source},{r.person},{r.start_sec},{r.end_sec},{r.label}\n")
        print(f"Appended {len(add)} rows for {add['video_id'].nunique() if len(add) else 0} videos to labels.csv "
              f"(videos already in labels.csv or with status CHECK were skipped).")


if __name__ == "__main__":
    main()
