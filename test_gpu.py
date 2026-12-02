"""Build the presentation PDF for the test video on the GPU, with total time.

Usage: uv run python test_gpu.py [--bench] [--samples 600]
  (default)    keyframes + PDF at 15 fps sampling (every 5th frame), embedding on the GPU
  --bench      first compare CPU vs GPU speed on --samples embedded frames
"""

import argparse
import os
import shutil
import sys
import time
from itertools import islice
from pathlib import Path

import frames_embed as fe
from downloader import download_presentation_pdf
from frames import download_video_file, find_existing_video

VIDEO_URL = "https://youtu.be/hKbY6CdeMq0"
VIDEO_ID = "hKbY6CdeMq0"
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.onnx"
FPS, EVERY = 15, 5  # same sampling as the real pipeline (3 samples/s)


def ensure_ffmpeg():
    if shutil.which("ffmpeg"):
        return
    packages = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    for package in packages.glob("yt-dlp.FFmpeg_*"):
        bins = sorted(package.glob("ffmpeg-*/bin"))
        if bins:
            os.environ["PATH"] = f"{bins[-1]}{os.pathsep}{os.environ.get('PATH', '')}"
            return
    raise RuntimeError("ffmpeg is not on PATH.")


def find_video():
    os.chdir(APP_DIR)
    video = find_existing_video(VIDEO_ID, APP_DIR) or download_video_file(VIDEO_URL)
    if not video:
        raise RuntimeError(f"Could not download {VIDEO_URL}")
    return str(video)


def bench(video, device, samples):
    embedder = fe.onnx_embedder(str(MODEL_PATH), device=device)
    embedder([__import__("numpy").zeros((224, 224, 3), "uint8")])  # warm-up
    start = time.perf_counter()
    count = sum(1 for _ in islice(fe._iter_embeddings(video, embedder, FPS, EVERY), samples))
    elapsed = time.perf_counter() - start
    return embedder.provider, count, elapsed


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="also compare CPU vs GPU speed first")
    parser.add_argument("--samples", type=int, default=600, help="samples per device for --bench")
    args = parser.parse_args()

    ensure_ffmpeg()
    os.chdir(APP_DIR)
    embedder = fe.onnx_embedder(str(MODEL_PATH), device="gpu")  # fails fast if no GPU provider
    print(f"Embedding on: {embedder.provider}")

    if args.bench:
        video = find_video()
        results = {}
        for device in ("cpu", "gpu"):
            provider, count, elapsed = bench(video, device, args.samples)
            results[device] = count / elapsed
            print(f"{device.upper():3s} [{provider}] {count} frames in {elapsed:.1f}s "
                  f"= {count / elapsed:.1f} frames/s")
        print(f"GPU speedup: {results['gpu'] / results['cpu']:.1f}x\n")

    print(f"Building PDF for {VIDEO_URL} (sampling {FPS} fps, every {EVERY}th frame)...")
    start = time.perf_counter()
    download_presentation_pdf(VIDEO_URL, embed_model=str(MODEL_PATH))
    print(f"Total elapsed: {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
