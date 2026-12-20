# [MOD] New file: ffmpeg lookup and audio features used to sync YouTube
# challenge videos to one reference (they all dance to the same song).
import os
import glob
import shutil
import subprocess

import numpy as np
from scipy import signal

SR = 16000          # audio sample rate used for syncing
HOP = 160           # 10 ms hop -> onset envelope at 100 Hz
ENV_RATE = SR / HOP


def find_ffmpeg():
    """FFMPEG env var -> PATH -> WinGet install -> imageio-ffmpeg."""
    cands = [os.environ.get("FFMPEG"), shutil.which("ffmpeg")]
    local = os.environ.get("LOCALAPPDATA", "")
    cands += sorted(glob.glob(os.path.join(local, "Microsoft", "WinGet", "Packages",
                                           "Gyan.FFmpeg*", "ffmpeg-*", "bin", "ffmpeg.exe")))
    for c in cands:
        if c and os.path.exists(c):
            return c
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise FileNotFoundError("ffmpeg not found. Install it or set the FFMPEG environment variable.")


def load_audio(path, sr=SR):
    """Decode any video/audio file to mono float32 at `sr` Hz (empty array if no audio)."""
    cmd = [find_ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
           "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True)
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def onset_envelope(y, sr=SR, hop=HOP):
    """Spectral-flux onset strength at sr/hop Hz, z-scored. Robust to volume and
    pitch shifts (sped-up "nightcore" audio), sensitive to beats and note onsets."""
    if len(y) < 2048:
        return np.zeros(0, np.float32)
    _, _, Z = signal.stft(y, fs=sr, nperseg=1024, noverlap=1024 - hop, boundary=None, padded=False)
    mag = np.log1p(100.0 * np.abs(Z))
    flux = np.maximum(np.diff(mag, axis=1), 0).sum(axis=0)
    # remove slow loudness changes (0.5 s moving average)
    k = int(0.5 * sr / hop)
    flux = flux - np.convolve(flux, np.ones(k) / k, mode="same")
    flux = np.maximum(flux, 0)
    return ((flux - flux.mean()) / (flux.std() + 1e-8)).astype(np.float32)


def stretch(env, rate):
    """Resample an envelope recorded at playback `rate` onto the reference time grid.
    A clip sped up by `rate` (rate > 1) gets longer by `rate` on the reference grid."""
    n = max(int(round(len(env) * rate)), 2)
    return np.interp(np.arange(n) / rate, np.arange(len(env)), env).astype(np.float32)


def best_offset(ref, tgt, min_overlap=0.6):
    """Normalized cross-correlation over all lags with >= min_overlap of tgt inside ref.
    Returns (lag_frames, score, z) where ref index = tgt index + lag."""
    corr = signal.correlate(ref, tgt, mode="full", method="fft")
    lags = signal.correlation_lags(len(ref), len(tgt), mode="full")
    ov = np.minimum(len(ref), lags + len(tgt)) - np.maximum(0, lags)     # overlap length
    ok = ov >= min_overlap * min(len(tgt), len(ref))
    if not ok.any():
        return 0, 0.0, 0.0
    score = np.where(ok, corr / np.maximum(ov, 1), -np.inf)
    i = int(np.argmax(score))
    valid = score[ok]
    med = np.median(valid)
    mad = np.median(np.abs(valid - med)) * 1.4826 + 1e-8
    return int(lags[i]), float(score[i]), float((score[i] - med) / mad)
