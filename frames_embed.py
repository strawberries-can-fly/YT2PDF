"""Embedding-based keyframe detection (optional alternative to frames.find_keyframes).

Idea: embed frames over time, find PLATEAUS (stretches where every frame in a window is
close to the window's mean embedding), pick the most central frame of each plateau.
Embeddings only SEGMENT the video; a strict pixel check decides whether two plateaus
are the same slide, because semantic embeddings barely react to a changed title/number.

Embedder: any callable  f(list_of_RGB_uint8_224x224_arrays) -> (n, d) float array.
`onnx_embedder(path)` wraps an ONNX image encoder (e.g. DINOv2-small or CLIP ViT-B/32 visual).
"""
import shutil
import subprocess
import time
from collections import deque, namedtuple
from itertools import islice
from pathlib import Path

import numpy as np

Plateau = namedtuple("Plateau", "start end rep")      # sample indices (inclusive), representative index

STABLE_TOL = 0.02       # cosine distance to window mean must stay below this (tune per model)
WIN_SEC = 0.27          # half-window, seconds (+-4 samples at 15 fps): neighbours must look the same
MIN_PLATEAU_SEC = 0.3   # shortest stretch that counts as a slide
PIX_SIZE = (640, 360)   # resolution of the strict pixel check
PIX_DIFF = 40           # abs grey diff (0-255) for a pixel to count as changed
PIX_BLOB = 300          # changed-blob area at 640x360 bigger than a cursor (~230); one changed digit ~350
PIX_BLOB_STREAM = 125   # same idea at 320x180 (cursor ~107, one digit ~139)


def onnx_providers(device="auto"):
    """Execution providers for `device`: "auto" (GPU if available), "gpu" or "cpu"."""
    import onnxruntime as ort
    available = ort.get_available_providers()
    gpu = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in available]
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "gpu" and not gpu:
        raise RuntimeError("No GPU provider available. Install it with: uv add onnxruntime-directml")
    return gpu + ["CPUExecutionProvider"]


def onnx_embedder(model_path, input_name=None, device="auto"):
    import onnxruntime as ort
    providers = onnx_providers(device)
    opts = ort.SessionOptions()
    if "DmlExecutionProvider" in providers:        # DirectML requires these two settings
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    model_input = sess.get_inputs()[0]
    name = input_name or model_input.name
    fixed_batch = model_input.shape[0]
    batch_size = fixed_batch if isinstance(fixed_batch, int) else None
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)

    def embed(frames):
        x = (np.stack(frames).astype(np.float32) / 255.0 - mean) / std
        x = x.transpose(0, 3, 1, 2)
        size = batch_size or len(x)
        outputs = []
        for start in range(0, len(x), size):
            chunk = x[start:start + size]
            count = len(chunk)
            if count < size:
                chunk = np.concatenate((chunk, np.repeat(chunk[-1:], size - count, axis=0)))
            out = sess.run(None, {name: chunk})[0]
            if out.ndim == 3:                  # (n, tokens, d): take CLS token
                out = out[:, 0]
            outputs.append(out[:count])
        return np.concatenate(outputs, axis=0)
    embed.provider = sess.get_providers()[0]
    return embed


def _stream(video, fps, w, h, pix_fmt, every=1):
    """Yield (index, time, array) from ffmpeg at `fps`, optionally every Nth sample."""
    vf = f"fps={fps},scale={w}:{h}:flags=area"
    cmd = [shutil.which("ffmpeg"), "-v", "error", "-i", str(video), "-an", "-vf", vf,
           "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    ch = 3 if pix_fmt == "rgb24" else 1
    size = w * h * ch
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    i = 0
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        if i % every == 0:
            a = np.frombuffer(buf, np.uint8).reshape(h, w, ch) if ch == 3 else \
                np.frombuffer(buf, np.uint8).reshape(h, w)
            yield i, i / fps, a
        i += 1
    p.stdout.close()
    p.wait()


def _iter_embeddings(video, embedder, fps, every, batch=32):
    """Yield normalized (sample index, time, embedding) tuples as batches are encoded."""
    buf = []
    processed = 0
    last_report = time.monotonic()
    sample_idx = 0

    def encode_batch():
        nonlocal processed, last_report
        images = [image for _, _, image in buf]
        e = np.asarray(embedder(images), np.float32)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        processed += len(buf)
        now = time.monotonic()
        if now - last_report >= 5:
            print(f"\r  embedded {processed:,} frames...", end="", flush=True)
            last_report = now
        return [(index, timestamp, vector)
                for (index, timestamp, _), vector in zip(buf, e)]

    for _, t, a in _stream(video, fps, 224, 224, "rgb24", every):
        buf.append((sample_idx, t, a))
        sample_idx += 1
        if len(buf) == batch:
            yield from encode_batch()
            buf.clear()
    if buf:
        yield from encode_batch()
    print(f"\r  embedded {processed:,} frames.\n", flush=True)


def embed_series(video, embedder, fps=15, every=1, batch=32):
    """L2-normalised embeddings of every `every`-th sample at `fps`. Returns (times, E)."""
    samples = list(_iter_embeddings(video, embedder, fps, every, batch))
    return (np.array([t for _, t, _ in samples]),
            np.stack([e for _, _, e in samples]))


def pixel_instability(video, fps, every, win_sec=WIN_SEC):
    """Per sample: number of clearly changed blocks between the frame and the frames
    +-win_sec away (max of both). Streams with a small ring buffer: constant memory."""
    w = max(1, round(win_sec * fps / every))
    buf, out = deque(maxlen=2 * w + 1), []
    processed = 0
    last_report = time.monotonic()
    for _, _, g in _stream(video, fps, 320, 180, "gray", every):
        processed += 1
        buf.append(g)
        if len(buf) == 2 * w + 1:
            c = buf[w]
            out.append(max(_blob(buf[0], c), _blob(c, buf[-1])))
        now = time.monotonic()
        if now - last_report >= 5:
            print(f"\r  checked {processed:,} frames for visual changes...", end="", flush=True)
            last_report = now
    res = np.array([out[0]] * w + out + [out[-1]] * w)
    print(f"\r  checked {processed:,} frames for visual changes.\n", flush=True)
    return res


def find_plateaus(E, times, tol=STABLE_TOL, win_sec=WIN_SEC, min_sec=MIN_PLATEAU_SEC, unstable=None):
    """A sample is stable if EVERY sample within +-win_sec is within `tol` (cosine distance)
    of the window mean. Comparing to the window mean (not just the neighbour) catches the
    cumulative drift of a slow crossfade. Runs of stable samples become plateaus."""
    n = len(E)
    dt = float(np.median(np.diff(times))) if n > 1 else 1.0
    w = max(1, round(win_sec / dt))
    pad = np.concatenate([np.repeat(E[:1], w, 0), E, np.repeat(E[-1:], w, 0)])
    csum = np.concatenate([np.zeros((1, E.shape[1]), np.float64), np.cumsum(pad, 0, dtype=np.float64)])
    mean = (csum[2 * w + 1:] - csum[:-(2 * w + 1)]) / (2 * w + 1)
    mean = (mean / (np.linalg.norm(mean, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    worst = np.zeros(n, np.float32)
    for k in range(-w, w + 1):
        j = np.clip(np.arange(n) + k, 0, n - 1)
        worst = np.maximum(worst, 1 - (E[j] * mean).sum(1))
    stable = worst < tol
    if unstable is not None:
        stable &= ~unstable[:n]
    out, i = [], 0
    min_len = max(1, round(min_sec / dt))
    while i < n:
        if not stable[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and stable[j + 1]:
            j += 1
        if j - i + 1 >= min_len:
            seg = E[i:j + 1]
            c = seg.mean(0)
            rep = i + int(np.argmax(seg @ (c / (np.linalg.norm(c) + 1e-9))))
            out.append(Plateau(i, j, rep))
        i = j + 1
    return out


def _iter_stable_samples(embedded, unstable, fps, every, tol, win_sec):
    """Yield stable flags once each sample has enough right-hand window context."""
    w = max(1, round(win_sec * fps / every))
    history = deque(maxlen=2 * w + 1)
    first = None
    count = 0

    def is_stable(center, latest):
        vectors = []
        center_sample = None
        for index in range(center - w, center + w + 1):
            index = min(max(index, 0), latest)
            sample = first if index == 0 else next(item for item in history if item[0] == index)
            vectors.append(sample[2])
            if index == center:
                center_sample = sample
        vectors = np.stack(vectors)
        mean = vectors.astype(np.float64).mean(axis=0)
        mean = (mean / (np.linalg.norm(mean) + 1e-9)).astype(np.float32)
        worst = np.max(1 - (vectors * mean).sum(axis=1))
        return center_sample, bool(worst < tol and not unstable[center])

    for sample in embedded:
        if first is None:
            first = sample
        history.append(sample)
        count = sample[0] + 1
        if sample[0] >= w:
            yield is_stable(sample[0] - w, sample[0])

    if count:
        for center in range(max(0, count - w), count):
            yield is_stable(center, count - 1)


def _blob(a, b):
    """Area (px) of the largest connected changed region between two grey images.
    Thin text barely moves a block average, so measure changed PIXELS, dilated into blobs.
    A cursor is one small blob; a new title/number/diagram is a bigger one."""
    import cv2
    m = (np.abs(a.astype(np.int16) - b.astype(np.int16)) > PIX_DIFF).astype(np.uint8)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    return int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0


def different_slides(a, b):
    """Strict check on two grey images at PIX_SIZE: any changed blob bigger than a cursor."""
    return _blob(a, b) >= PIX_BLOB


def grab_gray(video, t):
    cmd = [shutil.which("ffmpeg"), "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
           "-vf", f"scale={PIX_SIZE[0]}:{PIX_SIZE[1]}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(PIX_SIZE[1], PIX_SIZE[0])


def find_keyframes_embed(video, out_dir, embedder, fps=15, every=1, **kw):
    """Stream embeddings into the plateau detector and save each keyframe as it is selected."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tol = kw.pop("tol", STABLE_TOL)
    win_sec = kw.pop("win_sec", WIN_SEC)
    min_sec = kw.pop("min_sec", MIN_PLATEAU_SEC)
    if kw:
        raise TypeError(f"Unexpected detector options: {', '.join(kw)}")

    print("  Checking visual changes...", flush=True)
    pix = pixel_instability(video, fps, every, win_sec)
    print("  Embedding frames and selecting keyframes...", flush=True)
    embedded = islice(_iter_embeddings(video, embedder, fps, every), len(pix))
    stable_samples = _iter_stable_samples(
        embedded, pix >= PIX_BLOB_STREAM, fps, every, tol, win_sec)
    min_len = max(1, round(min_sec * fps / every))
    run = []
    res = []
    last_kept_gray = None
    plateau_count = 0

    def save_run():
        nonlocal last_kept_gray, plateau_count
        if len(run) < min_len:
            run.clear()
            return
        plateau_count += 1
        segment = np.stack([sample[2] for sample in run])
        center = segment.mean(axis=0)
        center /= np.linalg.norm(center) + 1e-9
        representative = int(np.argmax(segment @ center))
        t0 = float(run[0][1])
        timestamp = float(run[representative][1])
        gray = grab_gray(video, timestamp)
        if last_kept_gray is None or different_slides(last_kept_gray, gray):
            path = out_dir / f"{len(res) + 1:03d}_{int(t0 // 60):02}-{int(t0 % 60):02}.jpg"
            subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-y", "-ss", f"{timestamp:.3f}",
                            "-i", str(video), "-frames:v", "1", "-q:v", "2", str(path)])
            res.append((t0, path))
            last_kept_gray = gray
            print(f"  saved keyframe {len(res)} at {int(t0 // 60):02}:{int(t0 % 60):02}")
        run.clear()

    for sample, stable in stable_samples:
        if stable:
            run.append(sample)
        else:
            save_run()
    save_run()

    print(f"  embedding mode: {plateau_count} plateaus -> kept {len(res)}")
    return res
