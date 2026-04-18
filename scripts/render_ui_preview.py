from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from image_in_video_finder.app import _load_embedded_font_family  # noqa: E402
from image_in_video_finder.ui.main_window import MainWindow  # noqa: E402


def main() -> int:
    output_path = (
        Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1
        else (REPO_ROOT / "docs" / "readme" / "ui-preview.png")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_SCALE_FACTOR", "1")

    app = QApplication([])
    app.setFont(QFont(_load_embedded_font_family(), 10))

    window = MainWindow()
    window.show()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, False)

    app.processEvents()
    QTest.qWait(300)
    app.processEvents()

    pixmap = window.grab()
    if pixmap.isNull():
        raise RuntimeError("failed to capture UI preview")
    if not pixmap.save(str(output_path), "PNG"):
        raise RuntimeError(f"failed to save preview to {output_path}")

    print(output_path)
    window.close()
    app.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

