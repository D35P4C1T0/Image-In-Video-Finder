from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class EngineSettings:
    target_fps: float = 15.0
    max_height: int = 720
    similarity_threshold: float = 0.82
    preview_size: int = 24
    grayscale_bins: int = 32
    use_ffmpeg_cache: bool = True
    cache_dir: Path = field(default_factory=lambda: Path(".cache") / "iivf")

    def validate(self) -> None:
        if self.target_fps <= 0:
            raise ValueError("target_fps must be > 0")
        if self.max_height < 120:
            raise ValueError("max_height must be >= 120")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")
        if self.preview_size < 8:
            raise ValueError("preview_size must be >= 8")
        if self.grayscale_bins < 8:
            raise ValueError("grayscale_bins must be >= 8")


@dataclass(slots=True)
class MatchResult:
    timestamp_seconds: float
    frame_index: int
    similarity: float
    hash_similarity: float
    histogram_similarity: float
    ssim_similarity: float

    @property
    def timecode(self) -> str:
        return _seconds_to_timecode(self.timestamp_seconds)


@dataclass(slots=True)
class MatchCluster:
    start_seconds: float
    end_seconds: float
    best_match: MatchResult
    match_count: int

    @property
    def start_timecode(self) -> str:
        return _seconds_to_timecode(self.start_seconds)

    @property
    def end_timecode(self) -> str:
        return _seconds_to_timecode(self.end_seconds)

    @property
    def span_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


@dataclass(slots=True)
class MatchRun:
    source_video: Path
    processed_video: Path | None
    index_path: Path
    matches: list[MatchResult]
    clusters: list[MatchCluster]
    scanned_frames: int
    working_fps: float
    duration_seconds: float
    used_ffmpeg_cache: bool


def _seconds_to_timecode(value: float) -> str:
    total_ms = int(round(value * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
