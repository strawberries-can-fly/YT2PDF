"""Turn the configured test playlist into one PDF per video (GPU embedding detector).

Usage: uv run python test_playlist.py [--limit 2] [--all] [--delete-videos]
  --limit N         only the first N videos (default 2, to keep the test short)
  --all             the whole playlist
  --delete-videos   remove each video after its PDF is made
"""

import argparse
import sys
import time

import frames_embed as fe
from downloader import download_playlist_presentations, list_playlist
from test_gpu import APP_DIR, MODEL_PATH, ensure_ffmpeg

PLAYLIST_URL = "https://youtube.com/playlist?list=PLLJXhnhyaJU8-A1IVTCujpEypHBpWPTdB"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--delete-videos", action="store_true")
    args = parser.parse_args()

    import os
    os.chdir(APP_DIR)
    ensure_ffmpeg()
    print(f"Embedding on: {fe.onnx_embedder(str(MODEL_PATH), device='gpu').provider}")
    title, videos = list_playlist(PLAYLIST_URL)
    print(f"Playlist '{title}' has {len(videos)} videos.")

    limit = None if args.all else args.limit
    start = time.perf_counter()
    pdfs = download_playlist_presentations(
        PLAYLIST_URL, embed_model=str(MODEL_PATH), keep_videos=not args.delete_videos, limit=limit)
    elapsed = time.perf_counter() - start
    print(f"Total elapsed: {elapsed:.1f}s for {len(pdfs)} PDFs"
          + (f" ({elapsed / len(pdfs):.1f}s per PDF)" if pdfs else ""))


if __name__ == "__main__":
    main()
