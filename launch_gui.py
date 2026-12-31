#!/usr/bin/env python3
"""Launcher for the Real-Time PyQt6/PySide6 SCI Control Center."""

import os
import sys
import tempfile

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))

try:
    import PyQt6  # noqa: F401
except ImportError:
    try:
        import PySide6  # noqa: F401
    except ImportError:
        print(
            "[!] PyQt6 veya PySide6 kurulu değil.\n"
            "    Kurmak için çalıştırın: pip install PyQt6\n"
            "    veya:                    pip install -r requirements_sci.txt"
        )
        sys.exit(1)

from gui.sci_studio_qt import main

if __name__ == "__main__":
    main()
