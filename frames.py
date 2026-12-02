"""Key frame detection: find the moments where NEW content appears or disappears.

How it works (and why it ignores a moving / recoloured character):

1. Every sampled frame is shrunk, turned grey and reduced to an edge map. Edges
   describe *structure* (text, shapes, objects), so colour and brightness shifts
   barely register.
2. The edge map is split into a grid. Each cell gets an "edge density".
3. Cells that keep changing from sample to sample (a talking head, a character
   walking around) are found by looking at the motion around every moment (a few
   seconds before AND after) and are masked out.
4. A frame becomes a key frame when enough of the remaining, *static* cells differ
   from the LAST key frame, and the new picture has stayed put for a moment
   (so wipes, fades and motion blur are skipped).

Comparing against the last key frame (not the previous frame) means slow changes
still add up, and small elements such as a new bullet point are caught.
"""
import re
import shutil
import subprocess
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

from config import ytdlp_cmd

Keyframe = namedtuple("Keyframe", "time path")
_Feat = namedtuple("_Feat", "color grid edge flat")

GRID_X, GRID_Y = 16, 9          # analysis grid
SMALL_W, SMALL_H = 320, 180     # analysis resolution (20x20 px cells)
CELL_DELTA = 0.05               # edge-density change that marks a cell as "changed"
MEDIAN_SEC = 1.0                # smoothing: ignore anything on screen < ~2x this many seconds
BUSY_SEC = 2.5                  # look this many seconds before/after a moment for motion
SETTLE_SEC = 3.0                # a new picture must stop changing within this many seconds
SKIP_BLACK = True               # drop key frames that are (almost) pure black
BLACK_MEAN = 12                 # a frame is "black" if its average brightness (0-255) is below this...
BLACK_STD = 8                   # ...and its brightness barely varies (so dark but real scenes are kept)
DEDUP = True                    # drop key frames that just repeat an earlier one
DEDUP_LOOKBACK = 40             # ...compared against this many previously kept frames (shots come back!)
FOOTAGE_DIST = 12               # camera footage: same shot if average colour difference (0-255) is below this
FOOTAGE_FLAT = 0.2              # camera footage has few flat areas; slides/cards have many (share of flat 10x10 blocks)
GRAPHIC_CHANGE = 0.01           # slides/cards: same picture only if (almost) no grid cell changed
SETTLE = True                   # save each key frame AFTER the transition (wipe/fade) has finished
SETTLE_LOOK_SEC = 4.0           # look this far after the change for the picture to come to rest
SETTLE_DIFF = 0.3               # "at rest": average pixel difference (0-255) to the last frame of the window
SETTLE_DELAY_SEC = 0.5          # extra wait once at rest (video compression needs a moment to sharpen)
HWACCEL = "auto"                # ffmpeg GPU decoding: "auto", "cuda", "d3d11va", ... or None for CPU only
BUSY_FRACTION = 0.3             # cell is "busy" (masked) if it moves in >= this share of the window
MIN_STATIC_CELLS = 0.25         # need at least this share of calm cells to judge
MAX_SAVE_WIDTH = 1280           # saved frames are shrunk to this width


VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"}


def find_existing_video(video_id, folder=None):
    """Look for an already-downloaded video of this ID (yt-dlp names it '<title> [<id>].<ext>')."""
    if not video_id:
        return None
    folder = Path(folder) if folder else Path.cwd()
    found = [
        f for f in folder.iterdir()
        if f.is_file() and f"[{video_id}]" in f.name and f.suffix.lower() in VIDEO_EXTS
        and not re.search(r"\.f\d+\.", f.name)        # leftover per-format fragments
    ]
    return max(found, key=lambda f: f.stat().st_size) if found else None


def download_video_file(url):
    """Download the video (720p or lower, H.264 when possible); return its path."""
    with tempfile.TemporaryDirectory() as tmp:
        record = Path(tmp) / "path.txt"
        subprocess.run(ytdlp_cmd() + [
            "-f", "bv*[height<=720][vcodec^=avc1]/bv*[height<=720]/b[height<=720]",
            "-o", "%(title)s [%(id)s].%(ext)s",
            "--print-to-file", "after_move:filepath", str(record),
            url,
        ])
        if not record.exists():
            return None
        lines = record.read_text(encoding="utf-8").strip().splitlines()
    return Path(lines[-1]) if lines else None


def _fmt_label(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}-{m:02}-{s:02}" if h else f"{m:02}-{s:02}"


def _gray_signature(gray, cv2):
    """Edge-density grid for one small grey frame."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 140)
    cells = edges.reshape(GRID_Y, SMALL_H // GRID_Y, GRID_X, SMALL_W // GRID_X)
    return cells.mean(axis=(1, 3)) / 255.0


def _signatures_ffmpeg(video, sample_fps, cv2, np):
    """One signature per sample, decoded and shrunk by ffmpeg (fast, any codec)."""
    res = _run_ffmpeg_signatures(video, sample_fps, cv2, np, HWACCEL) if HWACCEL else None
    if res is None:                               # no GPU, or GPU decode failed: use the CPU
        res = _run_ffmpeg_signatures(video, sample_fps, cv2, np, None)
    return res or ([], [])


def _run_ffmpeg_signatures(video, sample_fps, cv2, np, hwaccel):
    cmd = [shutil.which("ffmpeg"), "-v", "error"]
    if hwaccel:                                   # GPU decoding; ffmpeg falls back to CPU per-stream if unsupported
        cmd += ["-hwaccel", hwaccel]
    cmd += ["-i", str(video), "-an",
            "-vf", f"fps={sample_fps},scale={SMALL_W}:{SMALL_H}:flags=area",
            "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size, sigs = SMALL_W * SMALL_H, []
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        gray = np.frombuffer(buf, np.uint8).reshape(SMALL_H, SMALL_W)
        sigs.append(_gray_signature(gray, cv2))
        if len(sigs) % 120 == 0:
            print(f"\r  analysed {len(sigs) / sample_fps / 60:.0f} min of video...", end="", file=sys.stderr)
    proc.stdout.close()
    proc.wait()
    if len(sigs) >= 120:
        print(file=sys.stderr)
    if not sigs:
        return None                                # lets the caller retry without the GPU
    return sigs, [i / sample_fps for i in range(len(sigs))]


def _signatures_opencv(video, sample_fps, cv2):
    """Fallback when ffmpeg is not on PATH: decode with OpenCV."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / sample_fps))
    sigs, times, idx = [], [], 0
    while cap.grab():
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                small = cv2.resize(frame, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA)
                sigs.append(_gray_signature(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2))
                times.append(idx / fps)
        idx += 1
    cap.release()
    return sigs, times


def _is_black(path, cv2):
    """True if the saved frame is essentially a black screen."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return img is not None and img.mean() < BLACK_MEAN and img.std() < BLACK_STD


def _frame_features(path, cv2, np):
    """Small fingerprint of a saved frame, used to spot repeats."""
    img = cv2.imread(str(path))
    if img is None:
        return None
    small = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA)
    color = cv2.GaussianBlur(small, (0, 0), 1.5).astype(np.float32)
    gray = cv2.cvtColor(cv2.resize(img, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    grid = _gray_signature(gray, cv2)
    blocks = gray.astype(np.float32).reshape(SMALL_H // 10, 10, SMALL_W // 10, 10)
    flat = float((blocks.std(axis=(1, 3)) < 4).mean())          # share of flat 10x10 blocks
    return _Feat(color, grid, float(grid.mean()), flat)


def _footage(f):
    return f.flat < FOOTAGE_FLAT


def _same_picture(a, b, np):
    """Do two key frames show the same thing?

    Camera footage (talking head, b-roll) always differs a little, so it is compared by
    overall colour layout. Slides, cards and diagrams have large flat areas and look alike in
    colour - there, what matters is whether the text/shapes changed. A slide is never
    compared with footage.
    """
    fa, fb = _footage(a), _footage(b)
    if fa and fb:
        return float(np.abs(a.color - b.color).mean()) < FOOTAGE_DIST
    if not fa and not fb:
        return float((np.abs(a.grid - b.grid) > CELL_DELTA).mean()) < GRAPHIC_CHANGE
    return False


PROBE_FPS = 4                    # frames per second used to watch a transition finish
PROBE_W, PROBE_H = 160, 90


def _probe_window(video, t0, t1, use_ffmpeg, cv2, np):
    """Small blurred grey frames of [t0, t1) at PROBE_FPS (for judging when a picture is at rest)."""
    frames = []
    if use_ffmpeg:
        cmd = [shutil.which("ffmpeg"), "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}",
               "-i", str(video), "-an",
               "-vf", f"fps={PROBE_FPS},scale={PROBE_W}:{PROBE_H}:flags=area",
               "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        raw = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL).stdout
        size = PROBE_W * PROBE_H
        for k in range(len(raw) // size):
            frames.append(np.frombuffer(raw[k * size:(k + 1) * size], np.uint8).reshape(PROBE_H, PROBE_W))
    else:
        cap = cv2.VideoCapture(str(video))
        for k in range(int((t1 - t0) * PROBE_FPS)):
            cap.set(cv2.CAP_PROP_POS_MSEC, (t0 + k / PROBE_FPS) * 1000)
            ok, fr = cap.read()
            if not ok:
                break
            small = cv2.resize(fr, (PROBE_W, PROBE_H), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        cap.release()
    return [cv2.GaussianBlur(f.astype(np.float32), (0, 0), 1.5) for f in frames]


def _settled_time(video, t, limit, use_ffmpeg, cv2, np):
    """When has the picture that appeared at time t finished arriving?

    Slide changes are often wipes or fades of about a second; grabbing the frame at the moment of the
    change gives a half-blended picture. Watch the next few seconds (never beyond `limit`, where
    the next key frame starts) and return the time at which the picture stops changing, plus a
    short delay. A picture that never comes to rest (video playing in a slide) gets the end of the window.
    """
    t_end = min(t + SETTLE_LOOK_SEC, limit)
    if t_end - t < 1.0 / PROBE_FPS * 2:
        return t
    frames = _probe_window(video, t, t_end, use_ffmpeg, cv2, np)
    if len(frames) < 3:
        return t
    last = frames[-1]
    m = next((k for k, f in enumerate(frames) if float(np.abs(f - last).mean()) < SETTLE_DIFF),
             len(frames) - 1)
    return min(t + m / PROBE_FPS + SETTLE_DELAY_SEC, limit)


def _save_frame_ffmpeg(video, t, path):
    subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-y", "-ss", f"{t:.3f}",
                    "-i", str(video), "-frames:v", "1",
                    "-vf", f"scale='min({MAX_SAVE_WIDTH},iw)':-2", "-q:v", "3", str(path)],
                   stdin=subprocess.DEVNULL)
    return path.exists()


def _save_frame_opencv(video, t, path, cv2):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return False
    h, w = frame.shape[:2]
    if w > MAX_SAVE_WIDTH:
        frame = cv2.resize(frame, (MAX_SAVE_WIDTH, round(h * MAX_SAVE_WIDTH / w)),
                           interpolation=cv2.INTER_AREA)
    return cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])


def find_keyframes(video_path, out_dir, sample_fps=2.0, sensitivity=0.045, min_gap=1.0):
    """Detect key frames in a video and save them as JPEGs in out_dir.

    sensitivity: share of calm grid cells that must change (lower = more frames).
                 0.04 catches small additions like a bullet point, 0.15 only
                 catches big scene/slide changes.
    min_gap:     minimum seconds between two key frames.
    Returns a list of Keyframe(time_in_seconds, path).

    Uses ffmpeg (if installed) to read the video, which is much faster and handles
    4K / AV1 / VP9 files; otherwise falls back to OpenCV.
    """
    import cv2
    import numpy as np

    # windows are defined in seconds, so changing sample_fps does not change behaviour
    med = max(1, round(MEDIAN_SEC * sample_fps))
    busy_w = max(1, round(BUSY_SEC * sample_fps))
    max_wait = max(2, round(SETTLE_SEC * sample_fps))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("[0-9][0-9][0-9]_*.jpg"):   # clear previous run
        old.unlink()

    def score(a, b, busy):
        calm = ~busy
        if calm.sum() < MIN_STATIC_CELLS * calm.size:
            return 0.0
        return float((np.abs(a - b)[calm] > CELL_DELTA).sum() / calm.sum())

    # ---- pass 1: one cheap signature per sampled frame -------------------------
    # This is the slow part, so its result is saved next to the video; re-running
    # (e.g. with a different sensitivity) then takes seconds.
    use_ffmpeg = shutil.which("ffmpeg") is not None
    cache = Path(video_path).with_suffix(".sigs.npz")
    st = Path(video_path).stat()
    cache_key = np.array([st.st_size, st.st_mtime_ns, sample_fps, GRID_X, GRID_Y, SMALL_W, SMALL_H],
                         dtype=np.float64)
    sigs = times = None
    if cache.exists():
        try:
            data = np.load(cache)
            if np.array_equal(data["key"], cache_key):
                sigs, times = list(data["sigs"]), list(data["times"])
                print(f"Using the saved analysis of this video ({cache.name}).")
        except Exception:
            sigs = times = None
    if not sigs:
        sigs, times = _signatures_ffmpeg(video_path, sample_fps, cv2, np) if use_ffmpeg else ([], [])
        if not sigs:                               # ffmpeg missing or failed
            use_ffmpeg = False
            sigs, times = _signatures_opencv(video_path, sample_fps, cv2)
        if sigs:
            np.savez(cache, sigs=np.stack(sigs), times=np.array(times), key=cache_key)
    if not sigs:
        raise RuntimeError(
            "Could not decode the video. AV1/VP9 files need ffmpeg on your PATH "
            "(yt-dlp uses it to merge videos, so it is usually already installed).")

    S_raw = np.stack(sigs)
    n = len(S_raw)
    # Temporal median: whatever is only passing through a cell (a walking
    # character) disappears; elements that stay (new text, shapes) remain.
    S = np.empty_like(S_raw)
    for i in range(n):
        S[i] = np.median(S_raw[max(0, i - med):i + med + 1], axis=0)
    moving = np.zeros(S_raw.shape, bool)
    moving[1:] = np.abs(S_raw[1:] - S_raw[:-1]) > CELL_DELTA
    kernel = np.ones((3, 3), np.uint8)
    busy = np.zeros(S.shape, bool)
    for i in range(n):
        lo, hi = max(1, i - busy_w), min(n, i + busy_w + 1)
        frac = moving[lo:hi].mean(axis=0) if hi > lo else np.zeros(S.shape[1:])
        busy[i] = cv2.dilate((frac >= BUSY_FRACTION).astype(np.uint8), kernel).astype(bool)

    # ---- detect: compare calm cells against the last key frame -----------------
    chosen = [0]                       # sample indices; the first frame always counts
    ref = S[0]
    last_t = 0.0
    pending = None                     # (sample index, samples_waited)
    for i in range(1, n):
        t = times[i]
        if pending is None:
            # (the last few samples have a one-sided median, so they are not trusted)
            if (i < n - med and t - last_t >= min_gap
                    and score(S[i], ref, busy[i]) >= sensitivity):
                pending = (i, 0)
        else:
            pi, waited = pending
            if score(S[i], S[pi], busy[i]) < sensitivity / 2:     # picture settled
                chosen.append(pi)
                ref, last_t, pending = S[pi], times[pi], None
            elif waited >= max_wait:                                  # never settles: continuous motion
                pending = None
            else:                                                 # still changing: track latest
                pending = (i, waited + 1)

    # ---- pass 2: grab the chosen frames at full quality ---------------------------
    keyframes, feats = [], []
    n_black = n_dup = 0
    duration = times[-1] + 1.0 / sample_fps
    for k, i in enumerate(chosen):
        t = times[i]                       # label: the moment the new picture first appeared
        limit = (times[chosen[k + 1]] - 0.3) if k + 1 < len(chosen) else duration - 0.3
        t_img = _settled_time(video_path, t, limit, use_ffmpeg, cv2, np) if SETTLE else t
        path = out_dir / f"{len(keyframes) + 1:03d}_{_fmt_label(t)}.jpg"
        ok = (_save_frame_ffmpeg(video_path, t_img, path) if use_ffmpeg
              else _save_frame_opencv(video_path, t_img, path, cv2))
        if ok and SKIP_BLACK and _is_black(path, cv2):
            path.unlink()                              # black screen: not worth a page
            n_black += 1
            continue
        if not ok:
            continue
        if DEDUP:
            feat = _frame_features(path, cv2, np)
            if feat is None:
                continue
            # footage comes back (same camera shot again): look far back. Slides must only be
            # compared with the one right before, or a slide shown again would be lost.
            lo = max(0, len(keyframes) - (DEDUP_LOOKBACK if _footage(feat) else 1))
            dup = next((k for k in range(len(keyframes) - 1, lo - 1, -1)      # nearest first
                        if _same_picture(feat, feats[k], np)), None)
            if dup is not None:
                # A card whose text builds up shows its most complete version last,
                # so keep the later image (but the earlier timestamp, where it first appeared).
                n_dup += 1
                if not _footage(feat) and feat.edge > feats[dup].edge:
                    path.replace(keyframes[dup].path)
                    feats[dup] = feat
                else:
                    path.unlink()
                continue
            feats.append(feat)
        keyframes.append(Keyframe(t, path))
    print(f"  detector flagged {len(chosen)} moments -> dropped {n_black} black, "
          f"{n_dup} repeats -> kept {len(keyframes)}")
    return keyframes
