# Image In Video Finder

Cross-platform desktop app plus CLI for locating where a screenshot appears inside a video.

Pick a video, pick an image taken from that video, and the app finds all timestamps whose frames are similar enough. It is built for long videos, resolution mismatches, and repeatable scanning with cache reuse.

<!-- README_UI_PREVIEW_START -->
## UI Preview

![Image In Video Finder UI](docs/readme/ui-preview.png)
<!-- README_UI_PREVIEW_END -->

## Features

- Cross-platform desktop UI with `PySide6`
- CLI for scripting and batch work
- Resolution-independent matching between video frame and screenshot
- Cached preprocessing with target FPS and max-height downscaling
- `ffmpeg` working-copy generation for long videos when available
- Fallback direct sampled decode when `ffmpeg` is missing
- Configurable similarity threshold
- Result deduplication into adjacent-hit clusters
- Frame preview on result click
- JSON and CSV export

## How It Works

1. Video is converted to a lower-cost working representation:
   - target FPS, like `15`, `25`, `30`
   - max height, like `720` or `1080`
2. Frames and query image are normalized into common grayscale comparison space.
3. Each frame is scored with a weighted combination of:
   - perceptual hash similarity
   - grayscale histogram similarity
   - SSIM-like preview similarity
4. All frames above threshold are returned.
5. Neighboring hits are clustered so repeated adjacent frames collapse into one result group.

## Stack

- Python `venv`
- `opencv-python` for decode / image ops
- `numpy` for vectorized scoring
- `PySide6` for cross-platform desktop UI

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
iivf-ui
```

Recommended:

- Install `ffmpeg` and keep it in `PATH` for faster long-video preprocessing.
- Use `720p` and `15 FPS` first, then raise quality only if needed.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
iivf-ui
```

## Desktop UI

Start app:

```bash
iivf-ui
```

Main controls:

- `Select Video`
- `Select Picture`
- `Working FPS`
- `Max Height`
- `Threshold`
- `Deduplicate adjacent hits`

Behavior:

- Click a result row to preview matched frame.
- Resize main sections with splitters.
- Export clustered results to JSON or CSV.

## CLI

```bash
iivf-cli \
  --video /path/to/video.mp4 \
  --image /path/to/frame.png \
  --fps 15 \
  --max-height 720 \
  --threshold 0.82 \
  --json
```

CLI output:

- human-readable clustered results by default
- machine-readable JSON with both `raw_matches` and `clusters` when `--json` is used

## Development

Run checks:

```bash
source .venv/bin/activate
ruff check .
pytest
```

## Build Distribution

Install release tools:

```bash
source .venv/bin/activate
python -m pip install -e ".[release]"
```

Build package:

```bash
python -m build
```

Upload later:

```bash
python -m twine check dist/*
python -m twine upload dist/*
```

## Publishing Notes

- `ffmpeg` in `PATH` gives best speed for long videos because app creates cached working copy at chosen FPS and max height.
- Threshold range is `0.0` to `1.0`. Higher means stricter.
- Python package uses `src/` layout and Hatchling backend.
- Embedded `Inter Variable` font is bundled with app assets.
- Project code is MIT licensed.
- Bundled Inter font keeps its own OFL license in `src/image_in_video_finder/assets/fonts/LICENSE.txt`.

## Roadmap

- external player jump-to-time integration
- optional thumbnail strip for clustered matches
- configurable dedup merge window
- packaged standalone binaries for macOS / Windows / Linux
