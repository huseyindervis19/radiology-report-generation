"""
Shared PyQt6 / PySide6 compatibility layer, Matplotlib QtAgg setup,
DARK_QSS stylesheet, and HiDPI-safe UI utilities for the GUI package.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from typing import Optional

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))

try:
    from PyQt6 import QtCore, QtGui, QtWidgets
    from PyQt6.QtCore import Qt, pyqtSignal as Signal
    QT_BINDING = "PyQt6"
except ImportError:
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt, Signal
    QT_BINDING = "PySide6"

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0F172A;
    color: #E2E8F0;
    font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
    font-size: 10pt;
}
QTabWidget::pane {
    border: 1px solid #334155;
    border-radius: 6px;
    background-color: #111827;
}
QTabBar::tab {
    background: #1E293B;
    color: #94A3B8;
    padding: 9px 18px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: bold;
}
QTabBar::tab:selected {
    background: #2563EB;
    color: #FFFFFF;
}
QGroupBox {
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: bold;
    color: #93C5FD;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QPushButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #60A5FA;
}
QPushButton:disabled {
    background-color: #1E293B;
    color: #64748B;
    border-color: #334155;
}
QPushButton#btnPrimary {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}
QPushButton#btnPrimary:hover { background-color: #1D4ED8; }
QPushButton#btnSuccess {
    background-color: #059669;
    border-color: #10B981;
    color: #FFFFFF;
}
QPushButton#btnSuccess:hover { background-color: #047857; }
QPushButton#btnDanger {
    background-color: #DC2626;
    border-color: #EF4444;
    color: #FFFFFF;
}
QPushButton#btnDanger:hover { background-color: #B91C1C; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #1E293B;
    color: #F8FAFC;
    border: 1px solid #475569;
    border-radius: 5px;
    padding: 5px 8px;
}
QTableWidget {
    background-color: #0B1220;
    alternate-background-color: #111B2E;
    gridline-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 6px;
    selection-background-color: #1E3A8A;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #CBD5E1;
    padding: 6px;
    border: 1px solid #334155;
    font-weight: bold;
}
QPlainTextEdit, QTextBrowser {
    background-color: #0B1220;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 6px;
    font-family: "Consolas", "Menlo", "DejaVu Sans Mono", monospace;
    font-size: 9.5pt;
}
QListWidget {
    background-color: #0B1220;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px;
}
QListWidget::item { padding: 6px; border-radius: 4px; }
QListWidget::item:selected { background-color: #2563EB; color: #FFFFFF; }
QProgressBar {
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    background-color: #0B1220;
    color: #FFFFFF;
    font-weight: bold;
    height: 20px;
}
QProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 5px;
}
QFrame#kpiCard {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px;
}
QFrame#kpiCard QLabel {
    background-color: transparent;
}
"""


def style_dark_axes(ax, title: str) -> None:
    """Applies unified dark slate theme styling to a Matplotlib Axes."""
    ax.set_facecolor("#0B1220")
    ax.set_title(title, color="#F8FAFC", fontsize=10.5, fontweight="bold")
    ax.tick_params(colors="#94A3B8", labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(alpha=0.2, color="#475569")


def set_crisp_pixmap(
    label: QtWidgets.QLabel,
    pix: QtGui.QPixmap,
    target_size: Optional[QtCore.QSize] = None,
) -> None:
    """Scales a QPixmap at native HiDPI / Retina resolution onto a QLabel."""
    if pix.isNull():
        return
    sz = target_size or label.size()
    dpr = max(1.0, float(label.devicePixelRatioF()))
    phys_w = max(100, int(round(sz.width() * dpr)))
    phys_h = max(100, int(round(sz.height() * dpr)))
    scaled = pix.scaled(
        phys_w,
        phys_h,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    scaled.setDevicePixelRatio(dpr)
    label.setPixmap(scaled)
