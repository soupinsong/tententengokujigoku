# [MOD] New file. Step 0-1: download the YouTube videos listed in data/sources.csv
# to data/raw_videos/<video_id>.mp4 (git-ignored). The audio track is kept,
# because p0_2_sync_labels.py uses it.
#
# YouTube changes often and the last yt-dlp for Python 3.9 (2025.10) no longer
# works. So this script runs `python -m yt_dlp` with the NEWEST Python found
# (env YTDLP_PYTHON, or the newest %LOCALAPPDATA%/Programs/Python/Python3*),
# with node as the JavaScript runtime. Install it once with:
#     <that python> -m pip install -U yt-dlp
# If everything fails, download the video any other way and save it with the same name.
#
# Usage: python scripts/p0_1_download_youtube.py [--only yt_p01 yt_p02]

import os
import sys
import glob
import shutil
import argparse
import subprocess

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import config as C
from utils.media import find_ffmpeg


FORMAT = "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"


def candidate_pythons():
    cands = [os.environ.get("YTDLP_PYTHON")]
    local = os.environ.get("LOCALAPPDATA", "")
    found = glob.glob(os.path.join(local, "Programs", "Python", "Python3*", "python.exe"))
    found.sort(key=lambda p: int("".join(ch for ch in os.path.basename(os.path.dirname(p)) if ch.isdigit()) or 0),
               reverse=True)
    cands += found + [sys.executable]
    seen, out = set(), []
    for c in cands:
        if c and os.path.exists(c) and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def download_ytdlp(url, vid):
    ff = os.path.dirname(find_ffmpeg())
    errors = []
    for py in candidate_pythons():
        cmd = [py, "-m", "yt_dlp", "-q", "--no-warnings", "--no-playlist", "--ffmpeg-location", ff,
               "-f", FORMAT, "--merge-output-format", "mp4",
               "-o", str(C.RAW_VIDEO_DIR / f"{vid}.%(ext)s"), url]
        if shutil.which("node"):
            cmd[3:3] = ["--js-runtimes", "node"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and (C.RAW_VIDEO_DIR / f"{vid}.mp4").exists():
            return py
        errors.append(f"{py}: {(r.stderr or r.stdout).strip().splitlines()[-1:] }")
    raise RuntimeError("; ".join(errors))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    C.RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    src = pd.read_csv(C.SOURCES_CSV, comment="#", skipinitialspace=True)
    for _, r in src.iterrows():
        vid, url = str(r["video_id"]).strip(), str(r["url"]).strip()
        if a.only and vid not in a.only:
            continue
        if (C.RAW_VIDEO_DIR / f"{vid}.mp4").exists():
            print(f"{vid}: exists")
            continue
        try:
            py = download_ytdlp(url, vid)
            print(f"{vid}: downloaded (yt-dlp via {py})")
        except Exception as e:
            print(f"{vid}: yt-dlp failed ({type(e).__name__}: {e}); trying pytubefix")
            try:
                from p1_create_raw_keypoints import download_youtube
                download_youtube(url, vid)
            except Exception as e2:
                print(f"{vid}: FAILED ({type(e2).__name__}). Download it manually as data/raw_videos/{vid}.mp4")


if __name__ == "__main__":
    main()
