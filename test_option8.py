"""Run the experimental presentation pipeline with the configured test video."""

import os
import shutil
import sys
import time
from pathlib import Path

from downloader import download_presentation_pdf

APP_DIR = Path(__file__).resolve().parent
VIDEO_URL = "https://youtu.be/vOEJqFWLT70"
MODEL_PATH = APP_DIR / "model.onnx"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")
    if not shutil.which("ffmpeg"):
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            packages = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            for package in packages.glob("yt-dlp.FFmpeg_*"):
                bins = sorted(package.glob("ffmpeg-*/bin"))
                if bins:
                    os.environ["PATH"] = f"{bins[-1]}{os.pathsep}{os.environ.get('PATH', '')}"
                    break
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not on PATH. Install FFmpeg, then reopen the terminal.")

    os.chdir(APP_DIR)
    print(f"Testing experimental detector on {VIDEO_URL}")
    started = time.perf_counter()
    download_presentation_pdf(VIDEO_URL, embed_model=str(MODEL_PATH))
    print(f"Total elapsed: {time.perf_counter() - started:.1f} seconds")


if __name__ == "__main__":
    main()
