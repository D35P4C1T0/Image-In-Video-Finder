from __future__ import annotations

from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..config import EngineSettings, MatchCluster, MatchRun, MatchResult
from ..matcher import VideoImageMatcher
from .worker import MatchWorker


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Image In Video Finder")
        self.resize(1280, 760)

        self.video_path: Path | None = None
        self.image_path: Path | None = None
        self.current_run: MatchRun | None = None
        self.current_display_clusters: list[MatchCluster] = []
        self._thread: QThread | None = None
        self._worker: MatchWorker | None = None

        self._build_ui()
        self._apply_style()

    def _build_ui(self) -> None:
        root = QWidget()
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(10)

        hero = QFrame()
        hero.setObjectName("hero")
        hero_layout = QVBoxLayout(hero)
        hero_layout.setContentsMargins(18, 14, 18, 14)
        hero_layout.setSpacing(4)
        title = QLabel("Find frame timestamps from screenshot")
        title.setObjectName("title")
        subtitle = QLabel(
            "Use cached low-FPS search for long videos. Click result row to inspect matched frame."
        )
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        hero_layout.addWidget(title)
        hero_layout.addWidget(subtitle)
        main_layout.addWidget(hero)

        content_splitter = QSplitter(Qt.Orientation.Vertical)
        content_splitter.setChildrenCollapsible(False)
        content_splitter.setHandleWidth(10)

        top_splitter = QSplitter(Qt.Orientation.Horizontal)
        top_splitter.setChildrenCollapsible(False)
        top_splitter.setHandleWidth(10)
        top_splitter.addWidget(self._build_inputs_box())
        top_splitter.addWidget(self._build_settings_box())
        top_splitter.setStretchFactor(0, 3)
        top_splitter.setStretchFactor(1, 2)

        bottom_splitter = QSplitter(Qt.Orientation.Horizontal)
        bottom_splitter.setChildrenCollapsible(False)
        bottom_splitter.setHandleWidth(10)
        bottom_splitter.addWidget(self._build_results_box())
        bottom_splitter.addWidget(self._build_frame_box())
        bottom_splitter.setStretchFactor(0, 5)
        bottom_splitter.setStretchFactor(1, 4)

        content_splitter.addWidget(top_splitter)
        content_splitter.addWidget(bottom_splitter)
        content_splitter.setStretchFactor(0, 2)
        content_splitter.setStretchFactor(1, 4)
        content_splitter.setSizes([250, 510])
        main_layout.addWidget(content_splitter, stretch=1)

        status_row = QHBoxLayout()
        status_row.setSpacing(10)
        self.status_label = QLabel("Idle")
        self.status_label.setObjectName("status")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        status_row.addWidget(self.status_label)
        status_row.addWidget(self.progress_bar, stretch=1)
        main_layout.addLayout(status_row)

        self.setCentralWidget(root)

    def _build_inputs_box(self) -> QGroupBox:
        selector_box = QGroupBox("Inputs")
        selector_layout = QGridLayout(selector_box)
        selector_layout.setHorizontalSpacing(10)
        selector_layout.setVerticalSpacing(10)

        self.video_field = QLineEdit()
        self.video_field.setReadOnly(True)
        self.image_field = QLineEdit()
        self.image_field.setReadOnly(True)

        video_button = QPushButton("Select Video")
        video_button.clicked.connect(self._pick_video)
        image_button = QPushButton("Select Picture")
        image_button.clicked.connect(self._pick_image)

        selector_layout.addWidget(QLabel("Video"), 0, 0)
        selector_layout.addWidget(self.video_field, 0, 1)
        selector_layout.addWidget(video_button, 0, 2)
        selector_layout.addWidget(QLabel("Picture"), 1, 0)
        selector_layout.addWidget(self.image_field, 1, 1)
        selector_layout.addWidget(image_button, 1, 2)

        self.preview_label = QLabel("Picture preview")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(180)
        self.preview_label.setObjectName("imagePreview")
        self.preview_label.setWordWrap(True)
        selector_layout.addWidget(self.preview_label, 2, 0, 1, 3)
        return selector_box

    def _build_settings_box(self) -> QGroupBox:
        settings_box = QGroupBox("Parameters")
        settings_layout = QGridLayout(settings_box)
        settings_layout.setHorizontalSpacing(10)
        settings_layout.setVerticalSpacing(10)

        self.fps_slider, self.fps_value = self._slider_row(
            settings_layout, 0, "Working FPS", 1, 30, 15
        )
        self.height_slider, self.height_value = self._slider_row(
            settings_layout, 1, "Max Height", 240, 1080, 720, step=120
        )
        self.threshold_slider, self.threshold_value = self._slider_row(
            settings_layout, 2, "Threshold", 50, 99, 82
        )
        self.threshold_slider.valueChanged.connect(
            lambda value: self.threshold_value.setText(f"{value / 100:.2f}")
        )
        self.fps_slider.valueChanged.connect(lambda value: self.fps_value.setText(str(value)))
        self.height_slider.valueChanged.connect(
            lambda value: self.height_value.setText(str(self._snap_height(value)))
        )

        self.ffmpeg_checkbox = QCheckBox("Use ffmpeg cached working copy when available")
        self.ffmpeg_checkbox.setChecked(True)
        settings_layout.addWidget(self.ffmpeg_checkbox, 3, 0, 1, 3)

        self.start_button = QPushButton("Start Scan")
        self.start_button.setObjectName("primaryButton")
        self.start_button.clicked.connect(self._start_scan)
        settings_layout.addWidget(self.start_button, 4, 0, 1, 3)
        return settings_box

    def _build_results_box(self) -> QGroupBox:
        results_box = QGroupBox("Matches")
        results_layout = QVBoxLayout(results_box)
        results_layout.setSpacing(10)

        self.summary_box = QTextEdit()
        self.summary_box.setReadOnly(True)
        self.summary_box.setMaximumHeight(88)
        results_layout.addWidget(self.summary_box)

        self.dedup_checkbox = QCheckBox("Deduplicate adjacent hits")
        self.dedup_checkbox.setChecked(True)
        self.dedup_checkbox.toggled.connect(self._refresh_results_table)
        results_layout.addWidget(self.dedup_checkbox)

        self.results_table = QTableWidget(0, 7)
        self.results_table.setHorizontalHeaderLabels(
            ["Start", "End", "Best", "Hits", "Span", "Score", "Frame"]
        )
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.itemSelectionChanged.connect(self._show_selected_frame)
        results_layout.addWidget(self.results_table)

        export_row = QHBoxLayout()
        export_row.addStretch(1)
        self.export_json_button = QPushButton("Export JSON")
        self.export_csv_button = QPushButton("Export CSV")
        self.export_json_button.clicked.connect(lambda: self._export_results("json"))
        self.export_csv_button.clicked.connect(lambda: self._export_results("csv"))
        self.export_json_button.setEnabled(False)
        self.export_csv_button.setEnabled(False)
        export_row.addWidget(self.export_json_button)
        export_row.addWidget(self.export_csv_button)
        results_layout.addLayout(export_row)
        return results_box

    def _build_frame_box(self) -> QGroupBox:
        frame_box = QGroupBox("Selected Frame")
        frame_layout = QVBoxLayout(frame_box)
        frame_layout.setSpacing(10)

        self.frame_preview_label = QLabel("Click result row to preview matched frame")
        self.frame_preview_label.setObjectName("framePreview")
        self.frame_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.frame_preview_label.setMinimumHeight(250)
        self.frame_preview_label.setWordWrap(True)
        frame_layout.addWidget(self.frame_preview_label, stretch=1)

        self.frame_meta_label = QLabel("No frame selected")
        self.frame_meta_label.setObjectName("frameMeta")
        self.frame_meta_label.setWordWrap(True)
        frame_layout.addWidget(self.frame_meta_label)
        return frame_box

    def _apply_style(self) -> None:
        app = QApplication.instance()
        if app is None:
            return

        app.setStyleSheet(
            """
            QWidget {
                background: #13161b;
                color: #e6ebf2;
                font-size: 14px;
            }
            QLabel {
                background: transparent;
            }
            QSlider {
                background: transparent;
            }
            QCheckBox {
                background: transparent;
            }
            QFrame#hero, QGroupBox, QTextEdit, QLineEdit, QTableWidget {
                background: #1b2028;
                border: 1px solid #2e3642;
                border-radius: 14px;
            }
            QFrame#hero {
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 1,
                    stop: 0 #1c2028, stop: 0.55 #202633, stop: 1 #171b21
                );
            }
            QGroupBox {
                margin-top: 12px;
                padding-top: 16px;
                font-weight: 700;
                color: #d8dee9;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 14px;
                padding: 0 6px;
            }
            QLabel#title {
                font-size: 24px;
                font-weight: 750;
                color: #f5f7fb;
            }
            QLabel#subtitle {
                color: #9ea8b7;
                font-size: 13px;
            }
            QLabel#status {
                color: #aab4c3;
                font-weight: 600;
            }
            QLabel#imagePreview, QLabel#framePreview {
                border: 1px dashed #3d4654;
                border-radius: 12px;
                background: #10141a;
                color: #8c96a6;
                padding: 10px;
            }
            QLabel#frameMeta {
                background: #171b22;
                border: 1px solid #2b3340;
                border-radius: 10px;
                padding: 10px;
                color: #c2cbd8;
            }
            QPushButton {
                background: #2d3542;
                color: #edf2f7;
                border: 1px solid #3a4555;
                border-radius: 10px;
                padding: 8px 12px;
                font-weight: 650;
            }
            QPushButton:hover {
                background: #364051;
                border-color: #4b586d;
            }
            QPushButton#primaryButton {
                background: #4b7bec;
                border-color: #5a89f0;
            }
            QPushButton#primaryButton:hover {
                background: #5a89f0;
            }
            QPushButton:disabled {
                background: #20252d;
                color: #667081;
                border-color: #2c3440;
            }
            QLineEdit, QTextEdit, QTableWidget {
                background: #161b22;
                color: #e6ebf2;
                border: 1px solid #2e3642;
                border-radius: 10px;
                padding: 6px;
                selection-background-color: #4b7bec;
            }
            QHeaderView::section {
                background: #1f2530;
                color: #bfc8d5;
                border: none;
                border-bottom: 1px solid #2d3644;
                padding: 6px;
                font-weight: 700;
            }
            QTableWidget {
                gridline-color: #252c36;
                alternate-background-color: #1a1f27;
            }
            QTableWidget::item:selected {
                background: #2c426d;
                color: #f5f7fb;
            }
            QProgressBar {
                border: 1px solid #2e3642;
                border-radius: 11px;
                background: #1a1f27;
                text-align: center;
                color: #e6ebf2;
                min-height: 20px;
            }
            QProgressBar::chunk {
                border-radius: 10px;
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 0,
                    stop: 0 #3b82f6, stop: 1 #22c55e
                );
            }
            QSlider::groove:horizontal {
                background: #252c36;
                height: 6px;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #dbe6f5;
                width: 16px;
                margin: -6px 0;
                border-radius: 8px;
            }
            QCheckBox {
                color: #b8c2d0;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
            }
            QCheckBox::indicator:unchecked {
                border: 1px solid #465061;
                background: #161b22;
                border-radius: 5px;
            }
            QCheckBox::indicator:checked {
                border: 1px solid #5a89f0;
                background: #4b7bec;
                border-radius: 5px;
            }
            QSplitter::handle {
                background: #0f1217;
                border-radius: 4px;
            }
            QSplitter::handle:hover {
                background: #253041;
            }
            """
        )

    def _slider_row(
        self,
        layout: QGridLayout,
        row: int,
        label: str,
        minimum: int,
        maximum: int,
        value: int,
        step: int = 1,
    ) -> tuple[QSlider, QLabel]:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setSingleStep(step)
        slider.setPageStep(step)
        slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        slider.setValue(value)
        value_label = QLabel(str(value))
        value_label.setFixedWidth(56)
        value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        layout.addWidget(QLabel(label), row, 0)
        layout.addWidget(slider, row, 1)
        layout.addWidget(value_label, row, 2)
        return slider, value_label

    def _pick_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video",
            "",
            "Video Files (*.mp4 *.mov *.mkv *.avi *.webm);;All Files (*)",
        )
        if path:
            self.video_path = Path(path)
            self.video_field.setText(path)

    def _pick_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Picture",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if path:
            self.image_path = Path(path)
            self.image_field.setText(path)
            self._set_label_pixmap(self.preview_label, QPixmap(path), 560, 240)

    def _set_label_pixmap(
        self,
        label: QLabel,
        pixmap: QPixmap,
        max_width: int,
        max_height: int,
    ) -> None:
        if pixmap.isNull():
            label.setPixmap(QPixmap())
            return

        scaled = pixmap.scaled(
            max_width,
            max_height,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        label.setPixmap(scaled)

    def _start_scan(self) -> None:
        if not self.video_path or not self.image_path:
            QMessageBox.warning(self, "Missing input", "Select both video and picture first.")
            return
        if self._thread is not None:
            QMessageBox.information(self, "Busy", "Scan already running.")
            return

        self.current_run = None
        self.current_display_clusters = []
        self.results_table.clearSelection()
        self.results_table.setRowCount(0)
        self.export_json_button.setEnabled(False)
        self.export_csv_button.setEnabled(False)
        self.summary_box.clear()
        self.frame_preview_label.setText("Click result row to preview matched frame")
        self.frame_preview_label.setPixmap(QPixmap())
        self.frame_meta_label.setText("No frame selected")
        self.status_label.setText("Preparing scan")
        self.progress_bar.setValue(0)
        self.start_button.setEnabled(False)

        settings = EngineSettings(
            target_fps=float(self.fps_slider.value()),
            max_height=self._snap_height(self.height_slider.value()),
            similarity_threshold=self.threshold_slider.value() / 100.0,
            use_ffmpeg_cache=self.ffmpeg_checkbox.isChecked(),
        )

        self._thread = QThread(self)
        self._worker = MatchWorker(str(self.video_path), str(self.image_path), settings)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._thread.finished.connect(self._on_thread_finished)
        self._worker.progress.connect(self._on_progress)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_finished)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.start()

    def _on_thread_finished(self) -> None:
        if self._thread is None:
            return

        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

        self._thread.deleteLater()
        self._thread = None
        self.start_button.setEnabled(True)

    def _on_progress(self, stage: str, ratio: float) -> None:
        self.status_label.setText(stage)
        self.progress_bar.setValue(int(max(0.0, min(1.0, ratio)) * 100))

    def _on_failed(self, message: str) -> None:
        self.status_label.setText("Failed")
        self.frame_preview_label.setText("Frame preview unavailable")
        self.frame_preview_label.setPixmap(QPixmap())
        self.frame_meta_label.setText("No frame selected")
        QMessageBox.critical(self, "Scan failed", message)

    def _on_finished(self, run: MatchRun) -> None:
        self.current_run = run
        self.status_label.setText("Done")
        self.progress_bar.setValue(100)
        self.export_json_button.setEnabled(True)
        self.export_csv_button.setEnabled(True)

        self.summary_box.setPlainText(
            "\n".join(
                [
                    f"Matches: {len(run.matches)}",
                    f"Deduped clusters: {len(run.clusters)}",
                    f"Scanned frames: {run.scanned_frames}",
                    f"Working FPS: {run.working_fps:.2f}",
                    f"Duration: {run.duration_seconds:.2f}s",
                    f"Index: {run.index_path}",
                    f"Mode: {'ffmpeg cache' if run.used_ffmpeg_cache else 'direct sampled decode'}",
                ]
            )
        )

        if run.matches:
            self._refresh_results_table()
        else:
            self.frame_preview_label.setText("No matches for current threshold")
            self.frame_preview_label.setPixmap(QPixmap())
            self.frame_meta_label.setText("No frame selected")

    def _show_selected_frame(self) -> None:
        if self.current_run is None:
            return

        selected_rows = self.results_table.selectionModel().selectedRows()
        if not selected_rows:
            return

        row = selected_rows[0].row()
        if row < 0 or row >= len(self.current_display_clusters):
            return

        cluster = self.current_display_clusters[row]
        match = cluster.best_match
        frame = self._load_frame_for_match(match.timestamp_seconds)
        if frame is None:
            self.frame_preview_label.setText("Failed to load frame preview")
            self.frame_preview_label.setPixmap(QPixmap())
            self.frame_meta_label.setText(
                "\n".join(
                    [
                        f"Cluster: {cluster.start_timecode} -> {cluster.end_timecode}",
                        f"Best: {match.timecode} | {match.timestamp_seconds:.3f}s",
                        f"Hits: {cluster.match_count} | Score: {match.similarity:.3f}",
                    ]
                )
            )
            return

        pixmap = self._frame_to_pixmap(frame)
        self._set_label_pixmap(self.frame_preview_label, pixmap, 720, 420)
        self.frame_meta_label.setText(
            "\n".join(
                [
                    f"Cluster: {cluster.start_timecode} -> {cluster.end_timecode}",
                    f"Best: {match.timecode} ({match.timestamp_seconds:.3f}s)",
                    f"Hits: {cluster.match_count} | Span: {cluster.span_seconds:.3f}s",
                    f"Score: {match.similarity:.3f}",
                    f"Hash / Hist / SSIM: {match.hash_similarity:.3f} / {match.histogram_similarity:.3f} / {match.ssim_similarity:.3f}",
                    f"Frame Index: {match.frame_index}",
                ]
            )
        )

    def _refresh_results_table(self) -> None:
        if self.current_run is None:
            self.current_display_clusters = []
            self.results_table.setRowCount(0)
            return

        if self.dedup_checkbox.isChecked():
            clusters = self.current_run.clusters
        else:
            clusters = [self._cluster_from_match(match) for match in self.current_run.matches]

        self.current_display_clusters = clusters
        self.results_table.clearSelection()
        self.results_table.setRowCount(len(clusters))

        for row, cluster in enumerate(clusters):
            match = cluster.best_match
            items = [
                QTableWidgetItem(cluster.start_timecode),
                QTableWidgetItem(cluster.end_timecode),
                QTableWidgetItem(match.timecode),
                QTableWidgetItem(str(cluster.match_count)),
                QTableWidgetItem(f"{cluster.span_seconds:.3f}s"),
                QTableWidgetItem(f"{match.similarity:.3f}"),
                QTableWidgetItem(str(match.frame_index)),
            ]
            for column, item in enumerate(items):
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.results_table.setItem(row, column, item)

        if clusters:
            self.results_table.selectRow(0)
        else:
            self.frame_preview_label.setText("No matches for current threshold")
            self.frame_preview_label.setPixmap(QPixmap())
            self.frame_meta_label.setText("No frame selected")

    def _load_frame_for_match(self, timestamp_seconds: float):
        if self.current_run is None:
            return None

        video_path = self.current_run.processed_video or self.current_run.source_video
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return None

        capture.set(cv2.CAP_PROP_POS_MSEC, max(timestamp_seconds * 1000.0, 0.0))
        ok, frame = capture.read()
        capture.release()
        if not ok:
            return None
        return frame

    def _frame_to_pixmap(self, frame) -> QPixmap:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = QImage(
            rgb.data,
            width,
            height,
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        return QPixmap.fromImage(image)

    def _export_results(self, kind: str) -> None:
        if self.current_run is None:
            return

        suffix = "json" if kind == "json" else "csv"
        path, _ = QFileDialog.getSaveFileName(
            self,
            f"Export {suffix.upper()}",
            f"matches.{suffix}",
            f"{suffix.upper()} Files (*.{suffix})",
        )
        if not path:
            return

        matcher = VideoImageMatcher(
            EngineSettings(
                target_fps=float(self.fps_slider.value()),
                max_height=self._snap_height(self.height_slider.value()),
                similarity_threshold=self.threshold_slider.value() / 100.0,
                use_ffmpeg_cache=self.ffmpeg_checkbox.isChecked(),
            )
        )
        target = Path(path)
        if kind == "json":
            matcher.export_results_json(self.current_run, target)
        else:
            matcher.export_results_csv(self.current_run, target)
        self.status_label.setText(f"Exported {target.name}")

    @staticmethod
    def _snap_height(value: int) -> int:
        choices = [240, 360, 480, 720, 1080]
        return min(choices, key=lambda choice: abs(choice - value))

    @staticmethod
    def _cluster_from_match(match: MatchResult) -> MatchCluster:
        return MatchCluster(
            start_seconds=match.timestamp_seconds,
            end_seconds=match.timestamp_seconds,
            best_match=match,
            match_count=1,
        )
