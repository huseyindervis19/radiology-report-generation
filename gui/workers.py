"""
Background QThread workers for non-blocking live X-ray inference & attention extraction.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from gui.qt_compat import QtCore, Signal


class InferenceWorker(QtCore.QThread):
    """Non-blocking background worker for live X-ray report generation & 14-class prediction."""

    finished_sig = Signal(dict)
    error_sig = Signal(str)

    _cached_ckpt: Optional[str] = None
    _cached_gen: Any = None

    def __init__(self, ckpt_dir: str, img_path: str, gt_text: str = "", study_id: str = ""):
        super().__init__()
        self.ckpt_dir = ckpt_dir
        self.img_path = img_path
        self.gt_text = gt_text
        self.study_id = study_id

    def run(self):
        try:
            from vlm_pipeline.report_generator import RadiologyReportGenerator, get_default_device

            if InferenceWorker._cached_ckpt != self.ckpt_dir or InferenceWorker._cached_gen is None:
                InferenceWorker._cached_gen = RadiologyReportGenerator(
                    self.ckpt_dir, device=get_default_device()
                )
                InferenceWorker._cached_ckpt = self.ckpt_dir
            t0 = time.time()
            out = InferenceWorker._cached_gen.predict_with_details(
                self.img_path, return_attention=True
            )
            out["elapsed_s"] = round(time.time() - t0, 2)
            out["img_path"] = self.img_path
            out["gt_text"] = self.gt_text
            out["study_id"] = self.study_id
            self.finished_sig.emit(out)
        except Exception as exc:
            self.error_sig.emit(f"{type(exc).__name__}: {exc}")
