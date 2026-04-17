from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from numpy.typing import NDArray

from .cache import build_cache_key, ensure_prepared_video
from .config import EngineSettings, MatchCluster, MatchResult, MatchRun
from .features import (
    extract_query_features,
    hash_similarity_all,
    histogram_similarity_all,
    ssim_similarity_all,
)

ProgressCallback = Callable[[str, float], None]


class VideoImageMatcher:
    def __init__(self, settings: EngineSettings | None = None) -> None:
        self.settings = settings or EngineSettings()
        self.settings.validate()

    def find_matches(
        self,
        video_path: str | Path,
        image_path: str | Path,
        progress: ProgressCallback | None = None,
    ) -> MatchRun:
        source_video = Path(video_path).expanduser().resolve()
        image_file = Path(image_path).expanduser().resolve()
        if not source_video.exists():
            raise FileNotFoundError(f"video not found: {source_video}")
        if not image_file.exists():
            raise FileNotFoundError(f"image not found: {image_file}")

        prepared = ensure_prepared_video(source_video, self.settings, progress)
        index_path = self._index_path(source_video)
        if not index_path.exists():
            self._build_index(prepared.working_path, index_path, prepared.used_ffmpeg_cache, progress)

        data = np.load(index_path)
        query = self._load_query_image(image_file)

        if progress:
            progress("Scoring frames", 0.92)

        hashes = data["hashes"].astype(np.uint64, copy=False)
        histograms = data["histograms"].astype(np.float32, copy=False)
        previews = data["previews"].astype(np.uint8, copy=False)
        timestamps = data["timestamps"].astype(np.float64, copy=False)
        frame_indices = data["frame_indices"].astype(np.int32, copy=False)
        working_fps = float(data["working_fps"][0])
        duration_seconds = float(data["duration_seconds"][0])

        hash_scores = hash_similarity_all(hashes, query.phash)
        histogram_scores = histogram_similarity_all(histograms, query.histogram)
        ssim_scores = ssim_similarity_all(previews, query.preview)
        final_scores = (0.35 * hash_scores) + (0.25 * histogram_scores) + (0.40 * ssim_scores)
        matched_positions = np.flatnonzero(final_scores >= self.settings.similarity_threshold)

        results: list[MatchResult] = []
        for position in matched_positions.tolist():
            results.append(
                MatchResult(
                    timestamp_seconds=float(timestamps[position]),
                    frame_index=int(frame_indices[position]),
                    similarity=float(final_scores[position]),
                    hash_similarity=float(hash_scores[position]),
                    histogram_similarity=float(histogram_scores[position]),
                    ssim_similarity=float(ssim_scores[position]),
                )
            )

        if progress:
            progress("Done", 1.0)

        clusters = self._cluster_matches(results, working_fps)

        return MatchRun(
            source_video=source_video,
            processed_video=prepared.working_path if prepared.used_ffmpeg_cache else None,
            index_path=index_path,
            matches=results,
            clusters=clusters,
            scanned_frames=int(frame_indices.shape[0]),
            working_fps=working_fps,
            duration_seconds=duration_seconds,
            used_ffmpeg_cache=prepared.used_ffmpeg_cache,
        )

    def export_results_json(self, run: MatchRun, output_path: str | Path) -> Path:
        output = Path(output_path).expanduser().resolve()
        payload = {
            "source_video": str(run.source_video),
            "processed_video": str(run.processed_video) if run.processed_video else None,
            "index_path": str(run.index_path),
            "scanned_frames": run.scanned_frames,
            "working_fps": run.working_fps,
            "duration_seconds": run.duration_seconds,
            "used_ffmpeg_cache": run.used_ffmpeg_cache,
            "raw_matches": [
                {
                    **asdict(match),
                    "timecode": match.timecode,
                }
                for match in run.matches
            ],
            "clusters": [
                {
                    "start_seconds": cluster.start_seconds,
                    "start_timecode": cluster.start_timecode,
                    "end_seconds": cluster.end_seconds,
                    "end_timecode": cluster.end_timecode,
                    "span_seconds": cluster.span_seconds,
                    "match_count": cluster.match_count,
                    "best_match": {
                        **asdict(cluster.best_match),
                        "timecode": cluster.best_match.timecode,
                    },
                }
                for cluster in run.clusters
            ],
        }
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output

    def export_results_csv(self, run: MatchRun, output_path: str | Path) -> Path:
        output = Path(output_path).expanduser().resolve()
        lines = [
            "start_seconds,start_timecode,end_seconds,end_timecode,span_seconds,match_count,best_timestamp_seconds,best_timecode,frame_index,similarity,hash_similarity,histogram_similarity,ssim_similarity"
        ]
        for cluster in run.clusters:
            match = cluster.best_match
            lines.append(
                ",".join(
                    [
                        f"{cluster.start_seconds:.6f}",
                        cluster.start_timecode,
                        f"{cluster.end_seconds:.6f}",
                        cluster.end_timecode,
                        f"{cluster.span_seconds:.6f}",
                        str(cluster.match_count),
                        f"{match.timestamp_seconds:.6f}",
                        match.timecode,
                        str(match.frame_index),
                        f"{match.similarity:.6f}",
                        f"{match.hash_similarity:.6f}",
                        f"{match.histogram_similarity:.6f}",
                        f"{match.ssim_similarity:.6f}",
                    ]
                )
            )
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return output

    def _index_path(self, source_video: Path) -> Path:
        key = build_cache_key(source_video, self.settings)
        directory = self.settings.cache_dir / key
        directory.mkdir(parents=True, exist_ok=True)
        return directory / "frame_index.npz"

    def _load_query_image(self, image_path: Path):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"failed to read image: {image_path}")
        return extract_query_features(
            image,
            preview_size=self.settings.preview_size,
            bins=self.settings.grayscale_bins,
        )

    def _build_index(
        self,
        input_video: Path,
        output_path: Path,
        already_transcoded: bool,
        progress: ProgressCallback | None,
    ) -> None:
        if progress:
            progress("Building frame index", 0.08)

        capture = cv2.VideoCapture(str(input_video))
        if not capture.isOpened():
            raise RuntimeError(f"failed to open video: {input_video}")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if source_fps <= 0:
            source_fps = self.settings.target_fps
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_seconds = (
            (total_frames / source_fps) if total_frames > 0 and source_fps > 0 else 0.0
        )

        frame_step = 1
        if not already_transcoded and source_fps > self.settings.target_fps:
            frame_step = max(1, int(round(source_fps / self.settings.target_fps)))

        hashes: list[np.uint64] = []
        histograms: list[NDArray[np.float32]] = []
        previews: list[NDArray[np.uint8]] = []
        timestamps: list[float] = []
        frame_indices: list[int] = []

        read_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if read_index % frame_step != 0:
                read_index += 1
                continue

            scaled = self._scale_frame(frame)
            query = extract_query_features(
                scaled,
                preview_size=self.settings.preview_size,
                bins=self.settings.grayscale_bins,
            )
            hashes.append(query.phash)
            histograms.append(query.histogram)
            previews.append(query.preview)
            timestamps.append(read_index / source_fps)
            frame_indices.append(read_index)

            read_index += 1

            if progress and total_frames > 0:
                ratio = read_index / total_frames
                progress("Building frame index", min(0.08 + (ratio * 0.80), 0.88))

        capture.release()

        histogram_array = (
            np.asarray(histograms, dtype=np.float32)
            if histograms
            else np.empty((0, self.settings.grayscale_bins), dtype=np.float32)
        )
        preview_array = (
            np.asarray(previews, dtype=np.uint8)
            if previews
            else np.empty(
                (0, self.settings.preview_size, self.settings.preview_size),
                dtype=np.uint8,
            )
        )

        np.savez_compressed(
            output_path,
            hashes=np.asarray(hashes, dtype=np.uint64),
            histograms=histogram_array,
            previews=preview_array,
            timestamps=np.asarray(timestamps, dtype=np.float64),
            frame_indices=np.asarray(frame_indices, dtype=np.int32),
            working_fps=np.asarray(
                [source_fps if already_transcoded else (source_fps / frame_step)],
                dtype=np.float32,
            ),
            duration_seconds=np.asarray([duration_seconds], dtype=np.float32),
        )

    def _scale_frame(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        height, width = frame.shape[:2]
        if height <= self.settings.max_height:
            return frame

        scale = self.settings.max_height / height
        new_width = max(2, int(round(width * scale)))
        return cv2.resize(frame, (new_width, self.settings.max_height), interpolation=cv2.INTER_AREA)

    def _cluster_matches(
        self,
        matches: list[MatchResult],
        working_fps: float,
    ) -> list[MatchCluster]:
        if not matches:
            return []

        frame_interval = (1.0 / working_fps) if working_fps > 0 else 0.0
        max_gap = frame_interval * 1.5 if frame_interval > 0 else 0.0

        clusters: list[MatchCluster] = []
        active_matches: list[MatchResult] = [matches[0]]

        for match in matches[1:]:
            previous = active_matches[-1]
            if (match.timestamp_seconds - previous.timestamp_seconds) <= max_gap:
                active_matches.append(match)
                continue

            clusters.append(self._build_cluster(active_matches))
            active_matches = [match]

        clusters.append(self._build_cluster(active_matches))
        return clusters

    @staticmethod
    def _build_cluster(matches: list[MatchResult]) -> MatchCluster:
        best_match = max(matches, key=lambda match: match.similarity)
        return MatchCluster(
            start_seconds=matches[0].timestamp_seconds,
            end_seconds=matches[-1].timestamp_seconds,
            best_match=best_match,
            match_count=len(matches),
        )
