import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import namedtuple
from pathlib import Path

from config import ytdlp_cmd

from frames import Keyframe, download_video_file, find_existing_video, find_keyframes
from pdf_export import make_pdf, make_presentation_pdf

# Transcript modes
PLAIN = "plain"          # clean paragraphs, no timestamps
PARAGRAPH = "paragraph"  # paragraphs, each starting with a timestamp
SECONDS = "seconds"      # one line per second, each with a timestamp

SENTENCES_PER_PARAGRAPH = 4
INTERVAL_SECONDS = 1     # for SECONDS mode: one line per this many seconds

TAG_TIME_RE = re.compile(r"<(\d+):(\d+):(\d+)\.(\d+)>")
CUE_TIME_RE = re.compile(r"(\d+):(\d+):(\d+)\.(\d+)")


def download_video(url):
    subprocess.run(ytdlp_cmd() + [url])


def download_audio(url):
    subprocess.run(ytdlp_cmd() + ["-x", "--audio-format", "mp3", url])


def _to_seconds(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / (10 ** len(ms))


def _fmt_time(seconds):
    """Format seconds as MM:SS, or H:MM:SS for videos over an hour."""
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}"


def _parse_vtt(vtt_path):
    """Return a list of (word, time_in_seconds), with duplicates and tags removed."""
    words = []
    last = None
    cue_start = 0.0
    for raw in Path(vtt_path).read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if "-->" in raw:                           # cue header: remember its start
            m = CUE_TIME_RE.match(raw)
            if m:
                cue_start = _to_seconds(*m.groups())
            continue
        if not raw or raw.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue

        # drop rolling duplicates (compare on the fully cleaned text)
        clean = re.sub(r"\[[^\]]*\]", "", re.sub(r"<[^>]+>", "", raw)).strip()
        if not clean or clean == last:
            continue
        last = clean

        # walk the line, tracking word-level timing tags
        t = cue_start
        for part in re.split(r"(<\d+:\d+:\d+\.\d+>)", raw):
            m = TAG_TIME_RE.fullmatch(part)
            if m:
                t = _to_seconds(*m.groups())
                continue
            part = re.sub(r"<[^>]+>", "", part)        # strip <c> tags
            part = re.sub(r"\[[^\]]*\]", "", part)     # strip [music], etc.
            words.extend((w, t) for w in part.split())
    return words


def _group_sentences(words):
    """Split [(word, time)] into sentences (lists of (word, time))."""
    sentences, current = [], []
    for word, t in words:
        current.append((word, t))
        if word.endswith((".", "!", "?")):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def _paragraph_chunks(sentences):
    """Group sentences into paragraphs; yields flat lists of (word, time)."""
    for i in range(0, len(sentences), SENTENCES_PER_PARAGRAPH):
        yield [w for s in sentences[i:i + SENTENCES_PER_PARAGRAPH] for w in s]


def vtt_to_text(vtt_path, mode=PLAIN):
    """Convert a .vtt subtitle file to plain text in the given mode."""
    words = _parse_vtt(vtt_path)

    if mode == SECONDS:
        buckets = {}
        for word, t in words:
            buckets.setdefault(int(t // INTERVAL_SECONDS) * INTERVAL_SECONDS, []).append(word)
        return "\n".join(
            f"[{_fmt_time(start)}] {' '.join(ws)}" for start, ws in sorted(buckets.items())
        )

    # PLAIN / PARAGRAPH: group words into sentences, then sentences into paragraphs
    paragraphs = []
    for chunk in _paragraph_chunks(_group_sentences(words)):
        text = " ".join(w for w, _ in chunk)
        if mode == PARAGRAPH:
            text = f"[{_fmt_time(chunk[0][1])}] {text}"
        paragraphs.append(text)
    return "\n\n".join(paragraphs)


Meta = namedtuple("Meta", "title creator page id")


def _video_id_from_url(url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([\w-]{11})", url)
    return m.group(1) if m else ""


def _safe_name(title):
    """Make a video title safe to use as a Windows file or folder name."""
    return re.sub(r'[<>:"/\\|?*]', "", title).strip().rstrip(".") or "video"


def get_video_info(url):
    """Ask yt-dlp for (title, creator, webpage_url, video_id); missing values are ''."""
    res = subprocess.run(
        ytdlp_cmd() + ["--skip-download", "--no-warnings",
                       "--print", "%(title)s", "--print", "%(uploader)s",
                       "--print", "%(webpage_url)s", "--print", "%(id)s", url],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    lines = [l.strip() for l in res.stdout.strip().splitlines()] if res.returncode == 0 else []
    lines += [""] * (4 - len(lines))
    return tuple("" if v == "NA" else v for v in lines[:4])


def resolve_meta(url):
    """Title, creator, page and ID of a video - without hammering YouTube.

    Order: saved copy from an earlier run -> yt-dlp -> the downloaded file's name.
    """
    vid = _video_id_from_url(url)
    cache = Path.cwd() / f"{vid}.meta.json" if vid else None
    if cache and cache.exists():
        try:
            return Meta(**json.loads(cache.read_text(encoding="utf-8")))
        except Exception:
            pass

    title, creator, page, net_id = get_video_info(url)
    vid = vid or net_id
    if title:
        meta = Meta(title, creator or "Unknown", page or url, vid)
        if vid:
            (Path.cwd() / f"{vid}.meta.json").write_text(
                json.dumps(meta._asdict(), ensure_ascii=False), encoding="utf-8")
        return meta

    print("Could not read the video's details from YouTube (it may be asking you to sign in).")
    print("Using the downloaded file's name instead - set COOKIES_FROM_BROWSER in config.py to fix this.")
    local = find_existing_video(vid)
    name = local.stem.replace(f" [{vid}]", "") if local else "Untitled video"
    creator = input("Creator / channel name for the PDF (Enter to skip): ").strip()
    meta = Meta(name, creator or "Unknown", f"https://www.youtube.com/watch?v={vid}" if vid else url, vid)
    if creator and vid:                                    # remember it for next time
        (Path.cwd() / f"{vid}.meta.json").write_text(
            json.dumps(meta._asdict(), ensure_ascii=False), encoding="utf-8")
    return meta


def _fetch_vtt(url, tmp):
    """Download English auto-captions into tmp; return the .vtt paths found."""
    subprocess.run(ytdlp_cmd() + [
        "--write-auto-sub",
        "--sub-langs", "en",
        "--sub-format", "vtt",
        "--skip-download",
        "-o", "%(title)s.%(ext)s",
        "-P", tmp,
        url,
    ])
    return list(Path(tmp).glob("*.vtt"))


def find_existing_vtt(video_id):
    """A caption file for this video already in the working folder (any name containing the ID)."""
    if not video_id:
        return None
    found = [f for f in Path.cwd().iterdir()
             if f.is_file() and f.suffix.lower() == ".vtt" and video_id in f.name]
    return max(found, key=lambda f: f.stat().st_mtime) if found else None


def get_vtt_path(url, video_id):
    """Use captions already on disk; otherwise download them once and keep a copy."""
    local = find_existing_vtt(video_id)
    if local:
        print(f"Using existing captions: {local.name}")
        return local
    with tempfile.TemporaryDirectory() as tmp:
        files = _fetch_vtt(url, tmp)
        if not files:
            return None
        dest = Path.cwd() / f"{video_id or 'captions'}.en.vtt"
        shutil.copy(files[0], dest)
        return dest


def download_transcript(url, mode=PLAIN):
    meta = resolve_meta(url)
    vtt = get_vtt_path(url, meta.id)
    if not vtt:
        print("No English subtitles found for this video.")
        return
    suffix = "" if mode == PLAIN else f".{mode}"
    out = Path.cwd() / f"{_safe_name(meta.title)}{suffix}.txt"
    out.write_text(vtt_to_text(vtt, mode), encoding="utf-8")
    print(f"Saved transcript to {out}")


def download_transcript_pdf(url):
    """Save the transcript as a PDF with title and creator."""
    meta = resolve_meta(url)
    vtt = get_vtt_path(url, meta.id)
    if not vtt:
        print("No English subtitles found for this video.")
        return
    out = Path.cwd() / f"{_safe_name(meta.title)}.pdf"
    if make_pdf(meta.title, meta.creator, meta.page, vtt_to_text(vtt, PLAIN), out):
        print(f"Saved PDF to {out}")


def build_sections(words, keyframes, snap=5.0):
    """Match transcript words to key frames by time.

    Each key frame owns the words spoken from its timestamp until the next one.
    A boundary that falls mid-sentence is moved to the nearest sentence start
    (within `snap` seconds) so sentences are not cut in half.
    Returns [(time_label, image_path, [paragraph, ...]), ...].
    """
    starts = [t for i, (w, t) in enumerate(words)
              if i == 0 or words[i - 1][0].endswith((".", "!", "?"))]
    bounds, prev = [], float("-inf")
    for k, kf in enumerate(keyframes):
        if k == 0:
            b = float("-inf")                     # first section also gets any earlier words
        else:
            b = kf.time
            near = min(starts, key=lambda s: abs(s - b), default=None)
            if near is not None and abs(near - b) <= snap:
                b = near
            b = max(b, prev)                      # boundaries never go backwards
        bounds.append(b)
        prev = b
    bounds.append(float("inf"))

    sections = []
    for k, kf in enumerate(keyframes):
        seg = [(w, t) for w, t in words if bounds[k] <= t < bounds[k + 1]]
        paras = [" ".join(w for w, _ in chunk) for chunk in _paragraph_chunks(_group_sentences(seg))]
        sections.append((_fmt_time(kf.time), kf.path, paras))
    return sections


def download_presentation_pdf(url, embed_model=None):
    """Video -> PDF presentation: key frames with the matching transcript beside them.

    embed_model: path to an ONNX image encoder -> use the experimental embedding detector
    (frames_embed.py) instead of the standard one.
    """
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        print("Key frame detection needs OpenCV. Install it with: pip install opencv-python numpy")
        return

    meta = resolve_meta(url)
    safe = _safe_name(meta.title)

    vtt = get_vtt_path(url, meta.id)
    if vtt:
        words = _parse_vtt(vtt)
    else:
        words = []
        print("No English subtitles found - the PDF will contain frames only.")

    video = find_existing_video(meta.id)
    if video:
        print(f"Using the video you already downloaded: {video.name}")
    else:
        print("Downloading video (720p or lower)...")
        video = download_video_file(url)
        if not video or not Path(video).exists():
            print("Could not download the video.")
            return

    suffix = "_embed" if embed_model else ""
    frames_dir = Path.cwd() / f"{safe}_keyframes{suffix}"
    print("Detecting key frames (this can take a few minutes for long videos)...")
    try:
        if embed_model:
            import frames_embed
            found = frames_embed.find_keyframes_embed(video, frames_dir, frames_embed.onnx_embedder(embed_model),
                                                      fps=15, every=5)
            keyframes = [Keyframe(t, p) for t, p in found]
        else:
            keyframes = find_keyframes(video, frames_dir)
    except (RuntimeError, ImportError, OSError, ValueError) as e:
        print(f"Key frame detection failed: {e}")
        return
    print(f"Found {len(keyframes)} key frames -> {frames_dir}")
    if not keyframes:
        return

    out = Path.cwd() / f"{safe}_presentation{suffix}.pdf"
    if make_presentation_pdf(meta.title, meta.creator, meta.page, build_sections(words, keyframes), out):
        print(f"Saved presentation PDF to {out}")
        return out


def list_playlist(url):
    """(playlist title, [(video id, title), ...]) for a playlist URL."""
    res = subprocess.run(
        ytdlp_cmd() + ["--flat-playlist", "--no-warnings", "--print",
                       "%(playlist_title)s\t%(id)s\t%(title)s", url],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    rows = [l.split("\t") for l in res.stdout.splitlines() if l.count("\t") >= 2]
    if not rows:
        return "", []
    return rows[0][0], [(r[1], r[2]) for r in rows]


def download_playlist_presentations(url, embed_model=None, keep_videos=True, limit=None):
    """Turn every video of a playlist into its own presentation PDF.

    PDFs go in a folder named after the playlist. Videos that already have a PDF are skipped,
    so an interrupted run can be repeated. keep_videos=False deletes each video after its PDF.
    """
    title, videos = list_playlist(url)
    if not videos:
        print("Could not read the playlist (is the URL a public playlist?).")
        return []
    if limit:
        videos = videos[:limit]
    folder = Path.cwd() / _safe_name(title if title not in ("", "NA") else "playlist")
    folder.mkdir(exist_ok=True)
    print(f"Playlist '{title}': {len(videos)} videos -> {folder}")

    suffix = "_embed" if embed_model else ""
    saved, failed = [], []
    origin = Path.cwd()
    os.chdir(folder)                      # the single-video pipeline works in the current folder
    try:
        for n, (vid, vtitle) in enumerate(videos, start=1):
            print(f"\n[{n}/{len(videos)}] {vtitle}")
            video_url = f"https://www.youtube.com/watch?v={vid}"
            try:
                meta = resolve_meta(video_url)
                pdf = Path.cwd() / f"{_safe_name(meta.title)}_presentation{suffix}.pdf"
                if pdf.exists():
                    print("PDF already exists - skipping.")
                    saved.append(pdf)
                    continue
                pdf = download_presentation_pdf(video_url, embed_model=embed_model)
                if pdf:
                    saved.append(pdf)
                    if not keep_videos:
                        existing = find_existing_video(meta.id)
                        if existing:
                            existing.unlink()
                else:
                    failed.append(vtitle)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"Failed: {e}")
                failed.append(vtitle)
            time.sleep(5)                 # be gentle with YouTube between videos
    finally:
        os.chdir(origin)
    print(f"\nPlaylist done: {len(saved)} PDFs, {len(failed)} failed.")
    for name in failed:
        print(f"  failed: {name}")
    return saved


def download_playlist_presentations_ask(url):
    """Interactive wrapper for the menu: asks for the detector and whether to keep the videos."""
    model = None
    if input("Use the experimental GPU embedding detector? (y/N): ").strip().lower() == "y":
        default = Path.cwd() / "model.onnx"
        model = input(f"Path to ONNX image encoder [{default.name}]: ").strip().strip('"') or str(default)
        if not Path(model).is_file():
            print(f"Model file not found: {model}")
            return
    keep = input("Keep the downloaded videos after making each PDF? (Y/n): ").strip().lower() != "n"
    download_playlist_presentations(url, embed_model=model, keep_videos=keep)


def download_presentation_pdf_embed(url):
    """Same as download_presentation_pdf but with the experimental embedding detector."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print("The embedding detector needs onnxruntime. Install it with: uv add onnxruntime-directml")
        return
    default = Path.cwd() / "model.onnx"
    model = input(f"Path to ONNX image encoder [{default.name}]: ").strip().strip('"') or str(default)
    if not Path(model).is_file():
        print(f"Model file not found: {model}")
        return
    download_presentation_pdf(url, embed_model=model)
