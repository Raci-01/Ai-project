"""
Smart Agricultural Robot Simulator (PyQt5 UI)

- 15x15 grid; click cells to toggle dry/wet.
- Right-click to toggle obstacles.
- Mixed (weighted) soil terrain; random dry generator.
- Visualize greedy and 2-opt TSP-style routes (A* with terrain costs/obstacles).
- Modernized PyQt5 interface with richer legend and split-pane layout.

Run: python Backend-proj.py
Dependencies: PyQt5 (pip install pyqt5)
"""

from __future__ import annotations

import heapq
import random
from typing import Dict, List, Optional, Set, Tuple

from PyQt5 import QtCore, QtGui, QtWidgets

SOIL_TYPES = [
    ("Loam", 1.0, "#b7e4c7"),
    ("Sandy", 1.5, "#d6e685"),
    ("Clay", 2.5, "#f4b4b4"),
]


Coord = Tuple[int, int]
Path = List[Coord]


class MetricCard(QtWidgets.QFrame):
    """Small glass card displaying a numeric metric with a progress bar."""

    def __init__(self, title: str, icon: str, color: str, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("cardGlass")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        header = QtWidgets.QHBoxLayout()
        icon_lbl = QtWidgets.QLabel(icon)
        icon_lbl.setObjectName("metricIcon")
        header.addWidget(icon_lbl)
        title_lbl = QtWidgets.QLabel(title)
        title_lbl.setObjectName("metricTitle")
        header.addWidget(title_lbl)
        header.addStretch()
        lay.addLayout(header)
        self.value_lbl = QtWidgets.QLabel("--")
        self.value_lbl.setObjectName("metricValue")
        lay.addWidget(self.value_lbl)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setObjectName("metricBar")
        self.progress.setProperty("barColor", color)
        lay.addWidget(self.progress)

    def set_value(self, text: str, percent: float) -> None:
        self.value_lbl.setText(text)
        self.progress.setValue(int(max(0.0, min(100.0, percent))))


class GraphCompareWidget(QtWidgets.QWidget):
    """Minimal bar comparison widget for Greedy vs TSP performance."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.costs: Tuple[float, float] = (0.0, 0.0)
        self.steps: Tuple[int, int] = (0, 0)
        self.setMinimumHeight(160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)

    def set_metrics(self, costs: Tuple[float, float], steps: Tuple[int, int]) -> None:
        self.costs = costs
        self.steps = steps
        self.update()

    def _draw_pair(self, painter: QtGui.QPainter, rect: QtCore.QRectF, title: str, a: float, b: float) -> None:
        if a <= 0 and b <= 0:
            a = b = 1.0
        total = max(a, b)
        bar_h = rect.height() / 3
        label_y = rect.top()
        painter.setPen(QtGui.QColor("#e5e7eb"))
        painter.setFont(QtGui.QFont("Segoe UI", 10, QtGui.QFont.Medium))
        painter.drawText(rect.adjusted(0, 0, 0, -rect.height() * 0.3), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, title)

        def draw_bar(y: float, value: float, color: str) -> None:
            w = (value / total) * rect.width()
            bg = QtCore.QRectF(rect.left(), y, rect.width(), bar_h)
            painter.fillRect(bg, QtGui.QColor(255, 255, 255, 18))
            fg = QtCore.QRectF(rect.left(), y, w, bar_h)
            painter.fillRect(fg, QtGui.QColor(color))

        draw_bar(label_y + bar_h, a, "#ff6b6b")
        draw_bar(label_y + bar_h * 2.1, b, "#58c4ff")

        painter.setPen(QtGui.QColor("#9ca3af"))
        painter.setFont(QtGui.QFont("Segoe UI", 9))
        painter.drawText(rect.adjusted(0, bar_h, 0, 0), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"{a:.1f}")
        painter.drawText(rect.adjusted(0, bar_h * 2.1, 0, 0), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"{b:.1f}")

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect().adjusted(10, 10, -10, -10))
        painter.fillRect(self.rect(), QtGui.QColor(255, 255, 255, 8))
        painter.setPen(QtGui.QPen(QtGui.QColor("#e5e7eb"), 1, QtCore.Qt.DashLine))
        painter.drawRoundedRect(rect, 12, 12)

        top = QtCore.QRectF(rect.left() + 12, rect.top() + 12, rect.width() - 24, rect.height() / 2 - 16)
        bottom = QtCore.QRectF(rect.left() + 12, rect.center().y(), rect.width() - 24, rect.height() / 2 - 16)
        self._draw_pair(painter, top, "Cost (lower=better)", self.costs[0], self.costs[1])
        self._draw_pair(painter, bottom, "Steps visited", float(self.steps[0]), float(self.steps[1]))


class FieldView(QtWidgets.QWidget):
    """Custom field view that paints the grid and handles mouse interaction."""

    def __init__(self, app: "SmartFieldApp", cell_px: int, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.app = app
        self.cell_px = cell_px
        self.zoom = 1.0
        self.hover_cell: Optional[Coord] = None
        self.setMinimumSize(app.GRID_SIZE * 16, app.GRID_SIZE * 16)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setMouseTracking(True)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        grid_side = min(self.width(), self.height()) * self.zoom
        self.cell_px = grid_side / self.app.GRID_SIZE
        x_offset = (self.width() - grid_side) / 2
        y_offset = (self.height() - grid_side) / 2
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = self.rect()
        bg_gradient = QtGui.QLinearGradient(rect.topLeft(), rect.bottomRight())
        bg_gradient.setColorAt(0, QtGui.QColor("#0c1b2b"))
        bg_gradient.setColorAt(1, QtGui.QColor("#05070d"))
        painter.fillRect(rect, bg_gradient)

        for r in range(self.app.GRID_SIZE):
            for c in range(self.app.GRID_SIZE):
                x0 = x_offset + c * self.cell_px
                y0 = y_offset + r * self.cell_px
                color = QtGui.QColor(self.app._color_for(r, c))  # noqa: SLF001
                painter.fillRect(QtCore.QRectF(x0, y0, self.cell_px, self.cell_px), color)

        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 35), 1))
        for i in range(self.app.GRID_SIZE + 1):
            painter.drawLine(
                x_offset,
                y_offset + i * self.cell_px,
                x_offset + self.app.GRID_SIZE * self.cell_px,
                y_offset + i * self.cell_px,
            )
            painter.drawLine(
                x_offset + i * self.cell_px,
                y_offset,
                x_offset + i * self.cell_px,
                y_offset + self.app.GRID_SIZE * self.cell_px,
            )

        if self.app.show_paths:
            self._draw_path(painter, self.app.path_greedy, "#ff5252", x_offset, y_offset)
            self._draw_path(painter, self.app.path_tsp, "#58c4ff", x_offset, y_offset)

        if self.hover_cell:
            hr, hc = self.hover_cell
            painter.setPen(QtGui.QPen(QtGui.QColor("#80d8ff"), 2))
            painter.drawRect(
                QtCore.QRectF(
                    x_offset + hc * self.cell_px,
                    y_offset + hr * self.cell_px,
                    self.cell_px,
                    self.cell_px,
                )
            )

        self._draw_robot(painter, x_offset, y_offset)

    def _draw_path(self, painter: QtGui.QPainter, path: Path, color: str, x_offset: float, y_offset: float) -> None:
        if len(path) < 2:
            return
        coords = [self._cell_center(r, c, x_offset, y_offset) for r, c in path]

        glow = QtGui.QPen(QtGui.QColor(color))
        glow.setWidth(10)
        glow.setCapStyle(QtCore.Qt.RoundCap)
        glow.setJoinStyle(QtCore.Qt.RoundJoin)
        gcol = QtGui.QColor(color)
        gcol.setAlpha(70)
        glow.setColor(gcol)
        painter.setPen(glow)
        for p0, p1 in zip(coords, coords[1:]):
            painter.drawLine(p0, p1)

        pen = QtGui.QPen(QtGui.QColor(color))
        pen.setWidth(4)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        painter.setPen(pen)
        for p0, p1 in zip(coords, coords[1:]):
            painter.drawLine(p0, p1)

    def _cell_center(self, r: int, c: int, x_offset: float, y_offset: float) -> QtCore.QPointF:
        x = x_offset + c * self.cell_px + self.cell_px / 2
        y = y_offset + r * self.cell_px + self.cell_px / 2
        return QtCore.QPointF(x, y)

    def _draw_robot(self, painter: QtGui.QPainter, x_offset: float, y_offset: float) -> None:
        r_f, c_f = self.app.robot_draw_pos
        base_center = self._cell_center(int(r_f), int(c_f), x_offset, y_offset)
        offset_x = (c_f - int(c_f) - 0.5) * self.cell_px
        offset_y = (r_f - int(r_f) - 0.5) * self.cell_px
        center = QtCore.QPointF(base_center.x() + offset_x, base_center.y() + offset_y)
        radius = self.cell_px * 0.35
        gradient = QtGui.QRadialGradient(center, radius * 1.4)
        gradient.setColorAt(0.0, QtGui.QColor(66, 133, 244, 220))
        gradient.setColorAt(1.0, QtGui.QColor(66, 133, 244, 40))
        painter.setBrush(gradient)
        painter.setPen(QtGui.QPen(QtGui.QColor("#c7e2ff"), 1.5))
        painter.drawEllipse(center, radius, radius)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        c = int(event.x() // self.cell_px)
        r = int(event.y() // self.cell_px)
        if not (0 <= r < self.app.GRID_SIZE and 0 <= c < self.app.GRID_SIZE):
            return

        if event.button() == QtCore.Qt.RightButton:
            self.app.toggle_obstacle(r, c)
        elif event.button() == QtCore.Qt.LeftButton:
            self.app.toggle_cell(r, c)
        self.update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        c = int(event.x() // self.cell_px)
        r = int(event.y() // self.cell_px)
        if not (0 <= r < self.app.GRID_SIZE and 0 <= c < self.app.GRID_SIZE):
            self.hover_cell = None
            QtWidgets.QToolTip.hideText()
            return
        self.hover_cell = (r, c)
        soil_label = self.app._soil_label_for_cost(self.app.terrain[r][c])
        if self.app.obstacle[r][c]:
            status = "Obstacle"
        elif self.app.dry[r][c]:
            status = "Dry"
        elif self.app.watered[r][c]:
            status = "Watered"
        else:
            status = "Normal"
        QtWidgets.QToolTip.showText(
            event.globalPos(),
            f"Cell ({r}, {c})\\nSoil: {soil_label}\\nCost: {self.app.terrain[r][c]:.2f}\\nStatus: {status}",
            self,
        )
        self.update()

    def leaveEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        self.hover_cell = None
        QtWidgets.QToolTip.hideText()
        self.update()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        step = 0.1 if delta > 0 else -0.1
        self.zoom = max(0.6, min(1.6, self.zoom + step))
        self.update()

class SmartFieldApp(QtWidgets.QMainWindow):
    GRID_SIZE = 15
    CELL_PX = 32  # 480px field

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Smart Agricultural Robot")
        self.setMinimumSize(1280, 780)

        # Field state
        self.dry: List[List[bool]] = [[False for _ in range(self.GRID_SIZE)] for _ in range(self.GRID_SIZE)]
        self.watered: List[List[bool]] = [[False for _ in range(self.GRID_SIZE)] for _ in range(self.GRID_SIZE)]
        self.obstacle: List[List[bool]] = [[False for _ in range(self.GRID_SIZE)] for _ in range(self.GRID_SIZE)]
        self.terrain: List[List[float]] = [[1.0 for _ in range(self.GRID_SIZE)] for _ in range(self.GRID_SIZE)]
        self.soil_weights: List[float] = [0.4, 0.35, 0.25]  # default mix: Loam, Sandy, Clay
        self.robot_pos: Coord = (0, 0)
        self.robot_draw_pos = (0.0, 0.0)

        # Routing
        self.current_path: Path = []
        self.path_greedy: Path = []
        self.path_tsp: Path = []
        self.order_greedy: Path = []
        self.order_tsp: Path = []
        self.cost_greedy: Optional[float] = None
        self.cost_tsp: Optional[float] = None
        self.show_paths = True
        self.animate_algo = "greedy"

        # Controls
        self.dry_prob = 0.15
        self.status_msg = "Mark dry cells or randomize, then plan & run."

        # Animation
        self.anim_timer = QtCore.QTimer(self)
        self.anim_timer.setInterval(16)
        self.anim_timer.timeout.connect(self._tick_anim)
        self.anim_segment_index = 1
        self.anim_progress = 0.0

        self.field_view = FieldView(self, self.CELL_PX)
        self._build_ui()
        self._seed_terrain()
        self._update_metrics()
        self._apply_theme()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        container = QtWidgets.QWidget()
        self.setCentralWidget(container)
        layout = QtWidgets.QHBoxLayout(container)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)

        layout.addWidget(self._build_sidebar(), 0)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(18)
        layout.addLayout(body, 1)

        body.addWidget(self._build_field_card(), 2)

        right = QtWidgets.QVBoxLayout()
        right.setSpacing(14)
        body.addLayout(right, 1)
        right.addWidget(self._build_dashboard_panel())
        right.addWidget(self._build_controls_panel())
        right.addWidget(self._build_analytics_panel())
        right.addWidget(self._build_status_panel())
        right.addStretch()

    def _build_sidebar(self) -> QtWidgets.QWidget:
        bar = QtWidgets.QFrame()
        bar.setObjectName("sidebar")
        bar.setFixedWidth(72)
        lay = QtWidgets.QVBoxLayout(bar)
        lay.setContentsMargins(10, 16, 10, 16)
        lay.setSpacing(12)
        title = QtWidgets.QLabel("AI")
        title.setObjectName("sidebarTitle")
        title.setAlignment(QtCore.Qt.AlignCenter)
        lay.addWidget(title)
        for text in [("[D]", "Dashboard"), ("[F]", "Field View"), ("[A]", "Analytics"), ("[S]", "Settings")]:
            btn = QtWidgets.QToolButton()
            btn.setText(text[0])
            btn.setToolTip(text[1])
            btn.setCheckable(text[1] == "Field View")
            btn.setChecked(text[1] == "Field View")
            btn.setObjectName("navBtn")
            lay.addWidget(btn)
        lay.addStretch()
        return bar

    def _build_field_card(self) -> QtWidgets.QWidget:
        card = QtWidgets.QFrame()
        card.setObjectName("cardGlass")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Field Grid")
        title.setObjectName("cardTitle")
        header.addWidget(title)
        header.addStretch()
        self.zoom_hint = QtWidgets.QLabel("Scroll to zoom * Hover for details")
        self.zoom_hint.setObjectName("hint")
        header.addWidget(self.zoom_hint)
        layout.addLayout(header)
        layout.addWidget(self.field_view)
        return card

    def _build_dashboard_panel(self) -> QtWidgets.QWidget:
        card = QtWidgets.QFrame()
        card.setObjectName("cardGlass")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        title = QtWidgets.QLabel("Live Dashboard")
        title.setObjectName("cardTitle")
        layout.addWidget(title)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(10)
        self.card_dry = MetricCard("Dry cells", "DRY", "#ff6b6b")
        self.card_watered = MetricCard("Watered", "H2O", "#5fd1ff")
        self.card_cost = MetricCard("Total cost", "CST", "#a78bfa")
        self.card_eff = MetricCard("Efficiency", "EFF", "#67e8f9")
        for card_item in [self.card_dry, self.card_watered, self.card_cost, self.card_eff]:
            row.addWidget(card_item)
        layout.addLayout(row)
        return card

    def _build_controls_panel(self) -> QtWidgets.QWidget:
        card = QtWidgets.QFrame()
        card.setObjectName("cardGlass")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        title = QtWidgets.QLabel("Controls")
        title.setObjectName("cardTitle")
        layout.addWidget(title)

        # Primary controls
        row1 = QtWidgets.QHBoxLayout()
        for label, handler in [
            ("Start", self._start_animation),
            ("Pause", self._pause_animation),
            ("Reset", self._reset_all),
        ]:
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("pillButton")
            btn.clicked.connect(handler)
            row1.addWidget(btn)
        layout.addLayout(row1)

        row2 = QtWidgets.QHBoxLayout()
        btn_random = QtWidgets.QPushButton("Randomize Field")
        btn_random.clicked.connect(self._randomize_dry)
        btn_plan_g = QtWidgets.QPushButton("Plan Greedy")
        btn_plan_g.clicked.connect(lambda: self._compute_and_run("greedy"))
        btn_plan_t = QtWidgets.QPushButton("Plan TSP")
        btn_plan_t.clicked.connect(lambda: self._compute_and_run("tsp"))
        row2.addWidget(btn_random)
        row2.addWidget(btn_plan_g)
        row2.addWidget(btn_plan_t)
        layout.addLayout(row2)

        speed_row = QtWidgets.QHBoxLayout()
        speed_row.addWidget(QtWidgets.QLabel("Speed"))
        self.speed_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.speed_slider.setRange(1, 100)
        self.speed_slider.setValue(55)
        self.speed_slider.setObjectName("speedSlider")
        speed_row.addWidget(self.speed_slider, 1)
        self.speed_label = QtWidgets.QLabel("Medium")
        speed_row.addWidget(self.speed_label)
        self.speed_slider.valueChanged.connect(self._update_speed_label)
        layout.addLayout(speed_row)

        tip = QtWidgets.QLabel("Left click: dry/wet * Right click: obstacle * Scroll: zoom")
        tip.setObjectName("hint")
        layout.addWidget(tip)
        return card

    def _build_analytics_panel(self) -> QtWidgets.QWidget:
        card = QtWidgets.QFrame()
        card.setObjectName("cardGlass")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        title = QtWidgets.QLabel("Analytics")
        title.setObjectName("cardTitle")
        layout.addWidget(title)

        self.analytics_chart = GraphCompareWidget()
        layout.addWidget(self.analytics_chart)

        visit_row = QtWidgets.QHBoxLayout()
        visit_row.setSpacing(12)
        col_g = QtWidgets.QVBoxLayout()
        col_t = QtWidgets.QVBoxLayout()
        col_g.addWidget(QtWidgets.QLabel("Visit order - Greedy"))
        col_t.addWidget(QtWidgets.QLabel("Visit order - TSP"))
        self.seq_greedy = QtWidgets.QPlainTextEdit()
        self.seq_greedy.setReadOnly(True)
        self.seq_greedy.setMinimumHeight(120)
        self.seq_tsp = QtWidgets.QPlainTextEdit()
        self.seq_tsp.setReadOnly(True)
        self.seq_tsp.setMinimumHeight(120)
        col_g.addWidget(self.seq_greedy)
        col_t.addWidget(self.seq_tsp)
        self.cost_greedy_label = QtWidgets.QLabel("Greedy cost: -")
        self.cost_tsp_label = QtWidgets.QLabel("TSP cost: -")
        col_g.addWidget(self.cost_greedy_label)
        col_t.addWidget(self.cost_tsp_label)
        visit_row.addLayout(col_g, 1)
        visit_row.addLayout(col_t, 1)
        layout.addLayout(visit_row)
        return card

    def _build_status_panel(self) -> QtWidgets.QWidget:
        card = QtWidgets.QFrame()
        card.setObjectName("cardGlass")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setSpacing(8)
        layout.setContentsMargins(14, 12, 14, 12)
        title = QtWidgets.QLabel("System Status")
        title.setObjectName("cardTitle")
        layout.addWidget(title)
        self.status_label = QtWidgets.QLabel(self.status_msg)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.busy_bar = QtWidgets.QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedHeight(6)
        self.busy_bar.hide()
        layout.addWidget(self.busy_bar)
        layout.addWidget(self._legend_widget())
        return card

    def _legend_widget(self) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(widget)
        h.setSpacing(10)
        for label, color in [
            ("Robot", "#45a3ff"),
            ("Dry", "#ff4d5c"),
            ("Watered", "#5fd1ff"),
            ("Obstacle", "#5a5f66"),
        ] + [(name, color) for name, _, color in SOIL_TYPES]:
            swatch = QtWidgets.QLabel()
            swatch.setFixedSize(14, 14)
            swatch.setStyleSheet(f"background:{color}; border-radius:3px; border:1px solid #d0d7de;")
            h.addWidget(swatch)
            h.addWidget(QtWidgets.QLabel(label))
        h.addStretch()
        return widget

    def _apply_theme(self) -> None:
        palette = """
        QWidget { font-family: 'Segoe UI'; font-size: 11pt; color: #e5e7eb; }
        QMainWindow { background: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:1, stop:0 #0b1624, stop:1 #05070d); }
        #sidebar { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08); border-radius: 18px; }
        #sidebarTitle { color:#67e8f9; font-weight:700; font-size:14pt; }
        #navBtn { background: rgba(255,255,255,0.05); border-radius:14px; padding:10px; color:#e5e7eb; }
        #navBtn:checked { background: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:1, stop:0 #1e3a8a, stop:1 #2563eb); color:white; }
        #cardGlass { background: rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.12); border-radius:16px; }
        #cardTitle { font-weight: 600; font-size: 12pt; color:#f8fafc; }
        #hint { color:#9ca3af; font-size:10pt; }
        QPushButton { padding: 10px 12px; border-radius: 12px; border:1px solid rgba(255,255,255,0.08); background: rgba(255,255,255,0.08); color: #e5e7eb; }
        QPushButton:hover { background: rgba(255,255,255,0.12); }
        QPushButton:pressed { background: rgba(255,255,255,0.18); }
        #pillButton { background:qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:1, stop:0 #2563eb, stop:1 #1a44b7); color:white; border:none; }
        #pillButton:hover { background:qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:1, stop:0 #2f6df1, stop:1 #1d4ed8); }
        QPlainTextEdit { background: rgba(255,255,255,0.04); border-radius: 12px; border:1px solid rgba(255,255,255,0.08); padding: 8px; }
        QSlider::groove:horizontal { height: 6px; background: rgba(255,255,255,0.18); border-radius: 4px; }
        QSlider::handle:horizontal { background: #67e8f9; width: 14px; margin: -4px 0; border-radius:7px; }
        QProgressBar { background: rgba(255,255,255,0.08); border-radius: 6px; }
        QProgressBar::chunk { background: #67e8f9; border-radius: 6px; }
        """
        self.setStyleSheet(palette)

    # ----------------------------------------------------------- UI hooks
    def _set_animation_algo(self, algo: str) -> None:
        self.animate_algo = algo
        self.set_status(f"Animate with {algo.upper()} route.")

    def _update_speed_label(self) -> None:
        val = self.speed_slider.value()
        if val < 30:
            self.speed_label.setText("Slow")
        elif val < 70:
            self.speed_label.setText("Medium")
        else:
            self.speed_label.setText("Fast")

    # -------------------------------------------------------------- actions
    def toggle_cell(self, r: int, c: int) -> None:
        if (r, c) == self.robot_pos or self.obstacle[r][c]:
            return
        self.dry[r][c] = not self.dry[r][c]
        if self.dry[r][c]:
            self.watered[r][c] = False
        self._update_metrics()

    def toggle_obstacle(self, r: int, c: int) -> None:
        if (r, c) == self.robot_pos:
            return
        self.obstacle[r][c] = not self.obstacle[r][c]
        if self.obstacle[r][c]:
            self.dry[r][c] = False
            self.watered[r][c] = False
        self._update_metrics()

    def _speed_duration(self) -> int:
        # Map slider (1-100) to ms per cell (fast 180ms to slow 1200ms)
        val = self.speed_slider.value()
        return int(1200 - (val * 10.2))

    def _randomize_dry(self) -> None:
        prob = float(self.dry_prob)
        for r in range(self.GRID_SIZE):
            for c in range(self.GRID_SIZE):
                if (r, c) == self.robot_pos:
                    self.obstacle[r][c] = False
                    self.dry[r][c] = False
                    self.watered[r][c] = False
                    continue
                # 2% obstacle probability
                self.obstacle[r][c] = random.random() < 0.02
                if self.obstacle[r][c]:
                    self.dry[r][c] = False
                    self.watered[r][c] = False
                else:
                    self.dry[r][c] = random.random() < prob
                    self.watered[r][c] = False
        self.robot_pos = (0, 0)
        self.robot_draw_pos = (0.0, 0.0)
        self._update_metrics()
        self.set_status(f"Randomized dry spots with p={prob:.2f}. AI ready to plan.")
        self.field_view.update()

    def _seed_terrain(self) -> None:
        _names, costs, _colors = zip(*SOIL_TYPES)
        for r in range(self.GRID_SIZE):
            for c in range(self.GRID_SIZE):
                choice_idx = random.choices(range(len(costs)), weights=self.soil_weights, k=1)[0]
                self.terrain[r][c] = costs[choice_idx]
        self.terrain[self.robot_pos[0]][self.robot_pos[1]] = SOIL_TYPES[0][1]

    def _clear_field(self) -> None:
        for r in range(self.GRID_SIZE):
            for c in range(self.GRID_SIZE):
                self.dry[r][c] = False
                self.watered[r][c] = False
                self.obstacle[r][c] = False
                self.terrain[r][c] = 1.0
        self.robot_pos = (0, 0)
        self.robot_draw_pos = (0.0, 0.0)
        self._seed_terrain()
        self._update_metrics()
        self._clear_paths()
        self.set_status("Field cleared; mark dry cells to plan a route.")
        self.field_view.update()

    def _reset_all(self) -> None:
        self.anim_timer.stop()
        self.show_paths = True
        self._clear_field()

    def _regen_soil(self) -> None:
        self._seed_terrain()
        self._clear_paths()
        self.set_status("Soil map regenerated using current mix weights.")
        self.field_view.update()

    def _compute_and_run(self, mode: str = "greedy") -> None:
        dry_cells = [(r, c) for r in range(self.GRID_SIZE) for c in range(self.GRID_SIZE) if self.dry[r][c]]
        if not dry_cells:
            self.set_status("No dry cells to service. Mark or randomize dry spots first.")
            return
        if mode in ("greedy", "tsp"):
            self.animate_algo = mode

        self._set_busy(True)
        self.set_status("AI planning optimal route...")
        greedy_path = greedy_order = greedy_cost = None
        tsp_path = tsp_order = tsp_cost = None

        if mode in ("greedy", "both"):
            greedy_path, greedy_order, greedy_cost = self._plan_route_greedy(self.robot_pos, dry_cells)
            if not greedy_path:
                self._set_busy(False)
                self.set_status("Greedy path planning failed.")
                return
            self._render_sequence(self.seq_greedy, greedy_order)
            self.cost_greedy_label.setText(f"Greedy cost: {greedy_cost:.1f}")
            self.path_greedy = greedy_path
            self.order_greedy = greedy_order
        else:
            self.path_greedy = []
            self.order_greedy = []

        if mode in ("tsp", "both"):
            tsp_path, tsp_order, tsp_cost = self._plan_route_tsp(self.robot_pos, dry_cells)
            if not tsp_path:
                self._set_busy(False)
                self.set_status("TSP planning failed.")
                return
            self._render_sequence(self.seq_tsp, tsp_order)
            self.cost_tsp_label.setText(f"TSP cost: {tsp_cost:.1f}")
            self.path_tsp = tsp_path
            self.order_tsp = tsp_order
        else:
            self.path_tsp = []
            self.order_tsp = []

        self.field_view.update()

        chosen = None
        if self.animate_algo == "tsp" and self.path_tsp:
            chosen = self.path_tsp
        elif self.path_greedy:
            chosen = self.path_greedy
        elif self.path_tsp:
            chosen = self.path_tsp

        if chosen:
            self.current_path = chosen
            self._start_animation()
            self.set_status("Irrigation in progress... following planned path.")
        else:
            self.set_status("Routes planned; no path to animate.")
        self._set_busy(False)
        self._update_metrics()
        self.analytics_chart.set_metrics(
            (self.cost_greedy or 0.0, self.cost_tsp or 0.0),
            (len(self.order_greedy), len(self.order_tsp)),
        )

    # ------------------------------------------------------------ planning
    def _plan_route_greedy(
        self, start: Coord, targets: List[Coord]
    ) -> Tuple[Path, Path, float]:
        remaining: Set[Coord] = set(targets)
        path: Path = []
        visit_order: Path = []
        current = start
        total_cost = 0.0

        while remaining:
            next_cell, segment = self._nearest_target(current, remaining)
            if next_cell is None or segment is None:
                return [], [], 0.0
            if path:
                segment = segment[1:]
            path.extend(segment)
            visit_order.append(next_cell)
            remaining.remove(next_cell)
            total_cost += self._path_cost(segment)
            current = next_cell

        return path, visit_order, total_cost

    def _plan_route_tsp(
        self, start: Coord, targets: List[Coord]
    ) -> Tuple[Path, Path, float]:
        nodes = list(targets)
        pair_cache: Dict[Tuple[Coord, Coord], Optional[Tuple[Path, float]]] = {}

        def pair_path(a: Coord, b: Coord) -> Optional[Tuple[Path, float]]:
            key = (a, b)
            if key not in pair_cache:
                pair_cache[key] = self._astar(a, b)
            return pair_cache[key]

        unvisited = set(nodes)
        order: Path = []
        current = start
        while unvisited:
            best = None
            best_cost = float("inf")
            for n in unvisited:
                res = pair_path(current, n)
                if res is None:
                    continue
                _, cost = res
                if cost < best_cost:
                    best_cost = cost
                    best = n
            if best is None:
                return [], [], 0.0
            order.append(best)
            unvisited.remove(best)
            current = best

        improved = True
        while improved:
            improved = False
            for i in range(len(order) - 1):
                for j in range(i + 1, len(order)):
                    new_order = order[:i] + list(reversed(order[i : j + 1])) + order[j + 1 :]
                    if self._tour_cost(start, new_order, pair_path) + 1e-6 < self._tour_cost(
                        start, order, pair_path
                    ):
                        order = new_order
                        improved = True
                        break
                if improved:
                    break

        full_path: Path = []
        current = start
        total_cost = 0.0
        for node in order:
            res = pair_path(current, node)
            if res is None:
                return [], [], 0.0
            seg, cost = res
            if full_path:
                seg = seg[1:]
            full_path.extend(seg)
            total_cost += cost
            current = node

        return full_path, order, total_cost

    def _tour_cost(self, start: Coord, order: Path, pair_path_func) -> float:
        cost = 0.0
        current = start
        for node in order:
            res = pair_path_func(current, node)
            if res is None:
                return float("inf")
            _, c = res
            cost += c
            current = node
        return cost

    def _nearest_target(self, current: Coord, targets: Set[Coord]) -> Tuple[Optional[Coord], Optional[Path]]:
        best_cell = None
        best_path = None
        best_cost = float("inf")
        for cell in targets:
            candidate = self._astar(current, cell)
            if candidate is None:
                continue
            path, cost = candidate
            if cost < best_cost:
                best_cell = cell
                best_path = path
                best_cost = cost
        return best_cell, best_path

    def _astar(self, start: Coord, goal: Coord) -> Optional[Tuple[Path, float]]:
        if start == goal:
            return [start], 0.0

        def heuristic(a: Coord, b: Coord) -> float:
            return (abs(a[0] - b[0]) + abs(a[1] - b[1])) * 1

        open_heap: List[Tuple[float, Coord]] = []
        heapq.heappush(open_heap, (0.0, start))
        came_from: Dict[Coord, Optional[Coord]] = {start: None}
        g_score: Dict[Coord, float] = {start: 0.0}

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == goal:
                path = self._reconstruct_path(came_from, start, goal)
                return path, g_score[current]

            r, c = current
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self.GRID_SIZE and 0 <= nc < self.GRID_SIZE):
                    continue
                if self.obstacle[nr][nc]:
                    continue
                neighbor = (nr, nc)
                move_cost = self.terrain[nr][nc]
                tentative_g = g_score[current] + move_cost
                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(open_heap, (f_score, neighbor))
        return None

    def _reconstruct_path(self, came_from: Dict[Coord, Optional[Coord]], start: Coord, goal: Coord) -> Path:
        node = goal
        rev: Path = [node]
        while node != start:
            node = came_from[node]  # type: ignore[index]
            rev.append(node)
        rev.reverse()
        return rev

    # ----------------------------------------------------------- animation
    def _start_animation(self) -> None:
        if not self.current_path:
            return
        if not self.show_paths and self.anim_segment_index < len(self.current_path):
            # Resume from pause
            self.anim_timer.start()
            self.set_status("Resuming irrigation...")
            return
        self.anim_timer.stop()
        self.anim_segment_index = 1
        self.anim_progress = 0.0
        self.robot_draw_pos = (float(self.current_path[0][0]), float(self.current_path[0][1]))
        self.show_paths = False
        self.anim_timer.start()
        self.set_status("Irrigation in progress...")

    def _pause_animation(self) -> None:
        if self.anim_timer.isActive():
            self.anim_timer.stop()
            self.set_status("Paused. Resume when ready.")

    def _tick_anim(self) -> None:
        if not self.current_path or self.anim_segment_index >= len(self.current_path):
            self.anim_timer.stop()
            if self.current_path:
                last = self.current_path[-1]
                self.robot_pos = last
                self.robot_draw_pos = (float(last[0]), float(last[1]))
            self.show_paths = True
            self._update_metrics()
            self.set_status("All dry cells serviced.")
            self.field_view.update()
            return

        start_r, start_c = self.current_path[self.anim_segment_index - 1]
        end_r, end_c = self.current_path[self.anim_segment_index]
        duration = self._speed_duration()
        self.anim_progress += self.anim_timer.interval() / duration
        t = min(1.0, self.anim_progress)
        eased = self._ease(t)
        r = start_r + (end_r - start_r) * eased
        c = start_c + (end_c - start_c) * eased
        self.robot_draw_pos = (r, c)
        if t >= 1.0:
            self.robot_pos = (end_r, end_c)
            if self.dry[end_r][end_c]:
                self.dry[end_r][end_c] = False
                self.watered[end_r][end_c] = True
            self.anim_segment_index += 1
            self.anim_progress = 0.0
            self._update_metrics()
        self.field_view.update()

    @staticmethod
    def _ease(t: float) -> float:
        return t * t * (3 - 2 * t)

    # ------------------------------------------------------------- helpers
    def _render_sequence(self, widget: QtWidgets.QPlainTextEdit, order: Path) -> None:
        lines = [f"{idx+1}. ({r}, {c})" for idx, (r, c) in enumerate(order)]
        widget.setPlainText("\n".join(lines) if lines else "No dry cells")

    def _clear_paths(self) -> None:
        self.path_greedy = []
        self.path_tsp = []
        if hasattr(self, "seq_greedy"):
            self.seq_greedy.setPlainText("")
            self.seq_tsp.setPlainText("")
        self.field_view.update()
        self.analytics_chart.set_metrics((0.0, 0.0), (0, 0))

    def _path_cost(self, segment: Path) -> float:
        if len(segment) < 2:
            return 0.0
        cost = 0.0
        for (r, c) in segment[1:]:
            cost += self.terrain[r][c]
        return cost

    def _update_metrics(self) -> None:
        dry_total = sum(1 for r in range(self.GRID_SIZE) for c in range(self.GRID_SIZE) if self.dry[r][c])
        watered_total = sum(1 for r in range(self.GRID_SIZE) for c in range(self.GRID_SIZE) if self.watered[r][c])
        total_cells = dry_total + watered_total
        efficiency = 100.0 if total_cells == 0 else (watered_total / total_cells) * 100.0
        best_cost = min([c for c in (self.cost_greedy, self.cost_tsp) if c is not None], default=0.0)
        self.card_dry.set_value(str(dry_total), dry_total / (self.GRID_SIZE * self.GRID_SIZE) * 100)
        self.card_watered.set_value(str(watered_total), watered_total / (self.GRID_SIZE * self.GRID_SIZE) * 100)
        self.card_cost.set_value(f"{best_cost:.1f}", min(best_cost / 300.0 * 100, 100))
        self.card_eff.set_value(f"{efficiency:.0f}%", efficiency)
        self.field_view.update()

    def _color_for(self, r: int, c: int) -> str:
        if (r, c) == self.robot_pos:
            return "#45a3ff"  # robot
        if self.obstacle[r][c]:
            return "#5a5f66"  # obstacle
        base = self._base_color_for_cost(self.terrain[r][c])
        if self.dry[r][c]:
            return "#ff4d5c"  # dry overrides soil tint (red)
        if self.watered[r][c]:
            return "#5fd1ff"  # visited & irrigated
        return base

    def _soil_label_for_cost(self, cost: float) -> str:
        best = SOIL_TYPES[0][0]
        diff = float("inf")
        for name, scost, _color in SOIL_TYPES:
            d = abs(cost - scost)
            if d < diff:
                diff = d
                best = name
        return best

    def _base_color_for_cost(self, cost: float) -> str:
        best = SOIL_TYPES[0][2]
        diff = float("inf")
        for _, scost, color in SOIL_TYPES:
            d = abs(cost - scost)
            if d < diff:
                diff = d
                best = color
        return best

    def _cost_from_label(self, label: str) -> float:
        try:
            return float(label.split("(")[1].rstrip(")"))
        except Exception:
            return 1.0

    def set_status(self, msg: str) -> None:
        self.status_msg = msg
        self.status_label.setText(msg)

    def _set_busy(self, busy: bool) -> None:
        self.busy_bar.setVisible(busy)

    # --------------------------------------------------------------- entry
    def run(self) -> None:
        self.show()


def main() -> None:
    import sys

    app = QtWidgets.QApplication(sys.argv)
    win = SmartFieldApp()
    win.run()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
