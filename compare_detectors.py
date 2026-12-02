"""Run the current detector and the embedding detector on one video and compare.

  uv run python compare_detectors.py VIDEO.mp4 --model dinov2.onnx [--every 5] [--tol 0.02]

Writes JPEGs to ./cmp_current and ./cmp_embed, prints both timestamp lists, and (with
--dump) a CSV of the frame-to-frame embedding distance so you can plot it around a bad spot.
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--model", help="ONNX image encoder; omit to run only the current detector")
ap.add_argument("--fps", type=float, default=15)
ap.add_argument("--every", type=int, default=5, help="embed every Nth sample (5 => 3 embeds/s at 15 fps)")
ap.add_argument("--tol", type=float, default=0.02, help="cosine-distance stability tolerance")
ap.add_argument("--dump", action="store_true", help="write embedding_signal.csv")
a = ap.parse_args()


def fmt(t):
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02}:{int(t % 60):02}"


import frames
cur = frames.find_keyframes(a.video, "cmp_current")
print("\nCURRENT detector:", len(cur), "key frames")
print("  ", ", ".join(fmt(k.time) for k in cur))

if a.model:
    import frames_embed as fe
    emb = fe.onnx_embedder(a.model)
    if a.dump:
        t, E = fe.embed_series(a.video, emb, a.fps, a.every)
        d = 1 - (E[1:] * E[:-1]).sum(1)
        np.savetxt("embedding_signal.csv", np.c_[t[1:], d], delimiter=",", header="time,cos_dist", comments="")
        print("wrote embedding_signal.csv")
    res = fe.find_keyframes_embed(a.video, "cmp_embed", emb, a.fps, a.every, tol=a.tol)
    print("\nEMBEDDING detector:", len(res), "key frames")
    print("  ", ", ".join(fmt(t) for t, _ in res))
    cs = {round(k.time) for k in cur}
    only = [t for t, _ in res if all(abs(t - c) > 2 for c in cs)]
    print("\nIn embedding result but not near any current key frame:", ", ".join(fmt(t) for t in only) or "none")
