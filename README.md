# Video -> presentation PDF

## Setup with uv
```bash
cd APP
uv sync                          # creates .venv from pyproject.toml / uv.lock
uv run python main.py            # normal app (menu)
```
`pyproject.toml` requires Python >= 3.14. If `onnxruntime` has no wheel for your Python yet, run the
comparison with a lower interpreter: `uv run --python 3.12 --with numpy --with opencv-python --with onnxruntime ...`.
`ffmpeg` and `ffprobe` must be on PATH. yt-dlp needs a JavaScript runtime for YouTube format extraction:
Deno is used by default; if Deno is absent and Node.js 22+ is available, the app enables Node automatically.

Option 8 uses an ONNX image encoder. To install the tested DINOv2-small model (Apache-2.0, about 87 MB)
at the default path:
```powershell
curl.exe -L -o model.onnx https://huggingface.co/sefaburak/dinov2-small-onnx/resolve/7a5e61628117b5a8bd6f5e2b2385b76da1b4582e/dinov2_vits14.onnx?download=true
```

## Testing the new files
Files: `frames_embed.py` (embedding detector), `compare_detectors.py` (runs both, prints timestamps),
plus patched `menu.py`, `main.py`, `downloader.py` (option 8). Copy them over the ones in `APP/`.
```bash
# current detector only
uv run python compare_detectors.py video.mp4

# both (needs an ONNX image encoder, e.g. DINOv2-small; export is untested here)
uv run --with "optimum[onnx]" optimum-cli export onnx --model facebook/dinov2-small dinov2_onnx/
uv run python compare_detectors.py video.mp4 --model dinov2_onnx/model.onnx --every 5 --tol 0.02 --dump
```
Output: `cmp_current/`, `cmp_embed/` (JPEGs), `embedding_signal.csv` (time, cosine distance).
Things to report back: which slides each mode missed or duplicated (with timestamps), the plateau
count printed by the embedding mode, and whether `--tol` needed changing.

In the app: menu option **8** runs the full presentation pipeline with the embedding detector
(asks for the ONNX model path, default `model.onnx` in the current folder) and writes
`<title>_keyframes_embed/` and `<title>_presentation_embed.pdf`, so option 7 output is not overwritten.

Run the preconfigured performance test with:
```powershell
uv run python test_option8.py
```
It uses `model.onnx` beside the script, reuses an existing downloaded video, and reports total elapsed time.
The detector now streams embedding windows, prints processed-frame counts, and saves each keyframe as its
plateau is confirmed instead of waiting for the full embedding pass to finish.

Embedding runs on the GPU automatically (DirectML via `onnxruntime-directml`, or CUDA if available) and
falls back to the CPU. Build the PDF on the GPU (15 fps sampling) with total time:
```powershell
uv run python test_gpu.py            # keyframes + PDF
uv run python test_gpu.py --bench    # also compare CPU vs GPU speed first
```

Known state: on a synthetic test the embedding mode merged slides that differ only in a digit and
dropped a 0.6 s slide. It is an experiment, not wired into `main.py`.

## Playlists

Menu option 10 turns a whole playlist into one PDF per video, in a folder named after the playlist. It asks
whether to use the GPU embedding detector and whether to keep the downloaded videos. Videos that already have
a PDF are skipped, so an interrupted run can be repeated. Test it with:
```powershell
uv run python test_playlist.py               # first 2 videos
uv run python test_playlist.py --all         # all 20
uv run python test_playlist.py --delete-videos
```

## New GitHub repo with gh CLI
```bash
gh auth login                    # once
cd APP
git init -b main
git add .
git commit -m "Initial commit"
gh repo create video-to-slides --private --source=. --remote=origin --push
# use --public instead of --private for a public repo
```
`.gitignore` excludes `.venv/`, videos, caches and models. Later changes:
```bash
git add -A && git commit -m "message" && git push
```
