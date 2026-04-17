from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from ..config import EngineSettings
from ..matcher import VideoImageMatcher


class MatchWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(str, float)

    def __init__(self, video_path: str, image_path: str, settings: EngineSettings) -> None:
        super().__init__()
        self.video_path = Path(video_path)
        self.image_path = Path(image_path)
        self.settings = settings

    @Slot()
    def run(self) -> None:
        try:
            matcher = VideoImageMatcher(self.settings)
            result = matcher.find_matches(
                self.video_path,
                self.image_path,
                progress=lambda stage, ratio: self.progress.emit(stage, ratio),
            )
        except Exception as exc:  # pragma: no cover - UI path
            self.failed.emit(str(exc))
            return

        self.finished.emit(result)

