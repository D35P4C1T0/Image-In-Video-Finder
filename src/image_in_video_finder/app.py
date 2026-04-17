from __future__ import annotations

import sys
from importlib.resources import files

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

from .ui.main_window import MainWindow


def _load_embedded_font_family() -> str:
    font_dir = files("image_in_video_finder.assets.fonts")
    family = ""

    for filename in ("InterVariable.ttf", "InterVariable-Italic.ttf"):
        font_id = QFontDatabase.addApplicationFont(str(font_dir / filename))
        if font_id == -1:
            continue

        families = QFontDatabase.applicationFontFamilies(font_id)
        if families and not family:
            family = families[0]

    return family or "Arial"


def main() -> int:
    app = QApplication(sys.argv)
    app.setFont(QFont(_load_embedded_font_family(), 10))
    window = MainWindow()
    window.show()
    return app.exec()
