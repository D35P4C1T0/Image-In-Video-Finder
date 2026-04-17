from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import EngineSettings


@dataclass(slots=True)
class PreparedVideo:
    source_path: Path
    working_path: Path
    manifest_path: Path
    used_ffmpeg_cache: bool


def source_signature(path: Path) -> str:
    stat = path.stat()
    payload = "|".join(
        [
            str(path.resolve()),
            str(stat.st_size),
            str(stat.st_mtime_ns),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_cache_key(path: Path, settings: EngineSettings) -> str:
    payload = {
        "signature": source_signature(path),
        "target_fps": settings.target_fps,
        "max_height": settings.max_height,
        "preview_size": settings.preview_size,
        "grayscale_bins": settings.grayscale_bins,
        "use_ffmpeg_cache": settings.use_ffmpeg_cache,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def ffmpeg_exists() -> bool:
    return shutil.which("ffmpeg") is not None


def ensure_prepared_video(
    source_path: Path,
    settings: EngineSettings,
    progress: Callable[[str, float], None] | None = None,
) -> PreparedVideo:
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    key = build_cache_key(source_path, settings)
    work_dir = settings.cache_dir / key
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "manifest.json"
    working_path = work_dir / "working.mp4"

    use_ffmpeg = settings.use_ffmpeg_cache and ffmpeg_exists()
    if use_ffmpeg and working_path.exists() and manifest_path.exists():
        return PreparedVideo(
            source_path=source_path,
            working_path=working_path,
            manifest_path=manifest_path,
            used_ffmpeg_cache=True,
        )

    if use_ffmpeg:
        if progress:
            progress("Transcoding video", 0.02)

        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(source_path),
            "-vf",
            (
                f"fps={settings.target_fps},"
                f"scale=-2:{settings.max_height}:force_original_aspect_ratio=decrease"
            ),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            str(working_path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "ffmpeg transcode failed")

        manifest_path.write_text(
            json.dumps(
                {
                    "mode": "ffmpeg-cache",
                    "source_path": str(source_path.resolve()),
                    "working_path": str(working_path.resolve()),
                    "target_fps": settings.target_fps,
                    "max_height": settings.max_height,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return PreparedVideo(
            source_path=source_path,
            working_path=working_path,
            manifest_path=manifest_path,
            used_ffmpeg_cache=True,
        )

    manifest_path.write_text(
        json.dumps(
            {
                "mode": "direct-sampled-decode",
                "source_path": str(source_path.resolve()),
                "target_fps": settings.target_fps,
                "max_height": settings.max_height,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return PreparedVideo(
        source_path=source_path,
        working_path=source_path,
        manifest_path=manifest_path,
        used_ffmpeg_cache=False,
    )
