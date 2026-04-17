from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from image_in_video_finder.config import EngineSettings
from image_in_video_finder.matcher import VideoImageMatcher


def _frame_variant(index: int, width: int = 160, height: int = 90) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    color = ((index * 37) % 255, (index * 67) % 255, (index * 97) % 255)
    cv2.rectangle(frame, (8 + index, 10), (70 + index, 50), color, -1)
    cv2.circle(frame, (110, 20 + (index * 5) % 40), 12 + (index % 8), color[::-1], -1)
    cv2.putText(
        frame,
        f"F{index}",
        (18, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def _target_frame(width: int = 160, height: int = 90) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(frame, (10, 12), (88, 58), (30, 200, 250), -1)
    cv2.circle(frame, (116, 44), 24, (240, 80, 20), -1)
    cv2.line(frame, (14, 74), (146, 16), (255, 255, 255), 3)
    cv2.putText(
        frame,
        "TARGET",
        (18, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (15, 15, 15),
        2,
        cv2.LINE_AA,
    )
    return frame


def _write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("VideoWriter failed to open")

    for frame in frames:
        writer.write(frame)
    writer.release()


def test_matcher_finds_scaled_screenshot_timestamps(tmp_path: Path) -> None:
    fps = 4
    target = _target_frame()
    frames = [
        _frame_variant(0),
        _frame_variant(1),
        target,
        _frame_variant(3),
        _frame_variant(4),
        _frame_variant(5),
        _frame_variant(6),
        _frame_variant(7),
        target,
        _frame_variant(9),
        _frame_variant(10),
        _frame_variant(11),
    ]

    video_path = tmp_path / "sample.avi"
    image_path = tmp_path / "query.png"
    _write_video(video_path, frames, fps=fps)

    screenshot = cv2.resize(target, (320, 180), interpolation=cv2.INTER_CUBIC)
    assert cv2.imwrite(str(image_path), screenshot)

    settings = EngineSettings(
        target_fps=float(fps),
        max_height=720,
        similarity_threshold=0.92,
        use_ffmpeg_cache=False,
        cache_dir=tmp_path / "cache",
    )
    matcher = VideoImageMatcher(settings)
    run = matcher.find_matches(video_path, image_path)

    found = [round(match.timestamp_seconds, 2) for match in run.matches]
    assert found == [0.5, 2.0]
    assert len(run.clusters) == 2
    assert run.used_ffmpeg_cache is False
    assert run.scanned_frames == len(frames)


def test_matcher_deduplicates_contiguous_hits_into_cluster(tmp_path: Path) -> None:
    fps = 4
    target = _target_frame()
    frames = [
        _frame_variant(0),
        target,
        target,
        target,
        _frame_variant(4),
        _frame_variant(5),
    ]

    video_path = tmp_path / "cluster.avi"
    image_path = tmp_path / "query.png"
    _write_video(video_path, frames, fps=fps)
    assert cv2.imwrite(str(image_path), cv2.resize(target, (320, 180)))

    settings = EngineSettings(
        target_fps=float(fps),
        max_height=720,
        similarity_threshold=0.92,
        use_ffmpeg_cache=False,
        cache_dir=tmp_path / "cache",
    )
    run = VideoImageMatcher(settings).find_matches(video_path, image_path)

    assert [round(match.timestamp_seconds, 2) for match in run.matches] == [0.25, 0.5, 0.75]
    assert len(run.clusters) == 1
    assert run.clusters[0].match_count == 3
    assert round(run.clusters[0].start_seconds, 2) == 0.25
    assert round(run.clusters[0].end_seconds, 2) == 0.75
