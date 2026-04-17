from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import EngineSettings
from .matcher import VideoImageMatcher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Find similar frames in video from screenshot.")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--image", required=True, help="Reference screenshot path")
    parser.add_argument("--fps", type=float, default=15.0, help="Target working FPS")
    parser.add_argument("--max-height", type=int, default=720, help="Working max height")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.82,
        help="Similarity threshold between 0.0 and 1.0",
    )
    parser.add_argument("--cache-dir", default=".cache/iivf", help="Cache directory")
    parser.add_argument("--json", action="store_true", help="Print JSON")
    parser.add_argument("--output", help="Optional export path, JSON or CSV by extension")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    settings = EngineSettings(
        target_fps=args.fps,
        max_height=args.max_height,
        similarity_threshold=args.threshold,
        cache_dir=Path(args.cache_dir),
    )
    matcher = VideoImageMatcher(settings)

    def progress(stage: str, ratio: float) -> None:
        print(f"[{int(ratio * 100):3d}%] {stage}")

    run = matcher.find_matches(args.video, args.image, progress=progress)

    if args.output:
        output_path = Path(args.output)
        if output_path.suffix.lower() == ".csv":
            matcher.export_results_csv(run, output_path)
        else:
            matcher.export_results_json(run, output_path)

    if args.json:
        print(
            json.dumps(
                {
                    "source_video": str(run.source_video),
                    "processed_video": str(run.processed_video) if run.processed_video else None,
                    "index_path": str(run.index_path),
                    "scanned_frames": run.scanned_frames,
                    "working_fps": run.working_fps,
                    "duration_seconds": run.duration_seconds,
                    "used_ffmpeg_cache": run.used_ffmpeg_cache,
                    "raw_matches": [
                        {
                            "timestamp_seconds": match.timestamp_seconds,
                            "timecode": match.timecode,
                            "frame_index": match.frame_index,
                            "similarity": match.similarity,
                            "hash_similarity": match.hash_similarity,
                            "histogram_similarity": match.histogram_similarity,
                            "ssim_similarity": match.ssim_similarity,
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
                                "timestamp_seconds": cluster.best_match.timestamp_seconds,
                                "timecode": cluster.best_match.timecode,
                                "frame_index": cluster.best_match.frame_index,
                                "similarity": cluster.best_match.similarity,
                                "hash_similarity": cluster.best_match.hash_similarity,
                                "histogram_similarity": cluster.best_match.histogram_similarity,
                                "ssim_similarity": cluster.best_match.ssim_similarity,
                            },
                        }
                        for cluster in run.clusters
                    ],
                },
                indent=2,
            )
        )
    else:
        print()
        print(f"Raw matches found: {len(run.matches)}")
        print(f"Deduped clusters: {len(run.clusters)}")
        for cluster in run.clusters:
            match = cluster.best_match
            print(
                f"{cluster.start_timecode} -> {cluster.end_timecode}  best={match.timecode}  "
                f"hits={cluster.match_count}  score={match.similarity:.3f}  frame={match.frame_index}"
            )

    return 0
