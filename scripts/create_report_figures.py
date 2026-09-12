from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "visualizations" / "report_figures"
TRAIN_LOG = PROJECT_ROOT / "logs" / "ramt_paper_aligned_train.log"


def _box(
    axis: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    detail: str,
    color: str,
) -> None:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=1.5,
        edgecolor=color,
        facecolor="white",
    )
    axis.add_patch(patch)
    axis.text(x + width / 2, y + height * 0.64, title, ha="center", va="center", fontsize=11, weight="bold", color="#111827")
    axis.text(x + width / 2, y + height * 0.30, detail, ha="center", va="center", fontsize=8.5, color="#374151")


def _arrow(axis: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = "#64748b") -> None:
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, linewidth=1.7, color=color))


def create_architecture_flow() -> Path:
    figure, axis = plt.subplots(figsize=(16, 8.5))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    figure.patch.set_facecolor("#f8fafc")
    axis.set_facecolor("#f8fafc")
    axis.set_title("M2-Uyumlu RAMT Medical Report Generation Akisi", fontsize=20, weight="bold", pad=20, color="#111827")

    _box(axis, (0.03, 0.67), 0.15, 0.16, "Girdi X-ray", "3 x 224 x 224", "#2563eb")
    _box(axis, (0.23, 0.67), 0.17, 0.16, "DenseNet121", "Vf: 1024 x 7 x 7", "#2563eb")
    _arrow(axis, (0.18, 0.75), (0.23, 0.75))

    _box(axis, (0.47, 0.76), 0.19, 0.14, "Visual dal", "Dogal goruntu ozelligi Vf", "#2563eb")
    _box(axis, (0.47, 0.55), 0.19, 0.14, "Graph dal", "14 dugum + GCN -> Vg", "#dc2626")
    _box(axis, (0.47, 0.34), 0.19, 0.14, "Semantic dal", "14 terim -> Vs", "#059669")
    _arrow(axis, (0.40, 0.75), (0.47, 0.83))
    _arrow(axis, (0.40, 0.75), (0.47, 0.62))
    _arrow(axis, (0.40, 0.75), (0.47, 0.41))

    _box(axis, (0.72, 0.58), 0.18, 0.18, "GHFE birlestirme", "Concat(Vf, Vg, Vs)\n1x1 projection -> 256", "#7c3aed")
    _arrow(axis, (0.66, 0.83), (0.72, 0.70))
    _arrow(axis, (0.66, 0.62), (0.72, 0.67))
    _arrow(axis, (0.66, 0.41), (0.72, 0.63))

    _box(axis, (0.72, 0.29), 0.18, 0.16, "Transformer", "Token-token rapor uretimi", "#d97706")
    _arrow(axis, (0.81, 0.58), (0.81, 0.45))
    _box(axis, (0.72, 0.05), 0.18, 0.14, "Cikti", "Radyoloji raporu", "#0f766e")
    _arrow(axis, (0.81, 0.29), (0.81, 0.19))

    axis.text(
        0.03,
        0.08,
        "Ana gorev: goruntuden metin uretimi. Attention ara aciklama katmanidir; segmentasyon maskesi degildir.",
        fontsize=10,
        color="#991b1b",
        weight="bold",
    )
    path = OUTPUT_DIR / "ramt_system_flow.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def _read_training_log() -> dict[int, dict[str, float]]:
    pattern = re.compile(
        r"Epoch (?P<epoch>\d+) \| total=(?P<total>[0-9.]+) "
        r"Ls=(?P<ls>[0-9.]+) Lr=(?P<lr>[0-9.]+) Li=(?P<li>[0-9.]+) "
        r"lambda=(?P<lam>[0-9.]+) beta=(?P<beta>[0-9.]+) val=(?P<val>[0-9.]+)"
    )
    rows: dict[int, dict[str, float]] = {}
    for line in TRAIN_LOG.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if match:
            values = {key: float(value) for key, value in match.groupdict().items() if key != "epoch"}
            rows[int(match.group("epoch"))] = values
    if not rows:
        raise RuntimeError(f"No epoch metrics found in {TRAIN_LOG}")
    return rows


def create_training_curves() -> Path:
    rows = _read_training_log()
    epochs = sorted(rows)
    total = [rows[epoch]["total"] for epoch in epochs]
    supervised = [rows[epoch]["ls"] for epoch in epochs]
    validation = [rows[epoch]["val"] for epoch in epochs]
    ramp = [rows[epoch]["lam"] for epoch in epochs]

    figure, axis = plt.subplots(figsize=(12, 6.8))
    axis.plot(epochs, total, color="#2563eb", linewidth=2.2, label="Toplam train loss")
    axis.plot(epochs, supervised, color="#059669", linewidth=2.2, label="Supervised Ls")
    axis.plot(epochs, validation, color="#dc2626", linewidth=2.2, label="Validation loss")
    axis.axvline(36, color="#111827", linestyle="--", linewidth=1.3, label="Secilen best epoch: 36")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title("RAMT Paper-Aligned Egitim Egrileri", fontsize=16, weight="bold")
    axis.grid(True, alpha=0.22)

    secondary = axis.twinx()
    secondary.plot(epochs, ramp, color="#d97706", linestyle=":", linewidth=2.0, label="Lambda")
    secondary.set_ylabel("Consistency agirligi (lambda)")
    secondary.set_ylim(-0.02, 1.08)

    handles, labels = axis.get_legend_handles_labels()
    handles2, labels2 = secondary.get_legend_handles_labels()
    axis.legend(handles + handles2, labels + labels2, loc="upper right", frameon=True)
    figure.tight_layout()
    path = OUTPUT_DIR / "ramt_training_curves_epoch1_40.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def create_paper_comparison() -> Path:
    labels = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L"]
    paper = np.asarray([0.480, 0.302, 0.214, 0.159, 0.196, 0.368])
    project = np.asarray([0.294743, 0.213695, 0.162210, 0.128249, 0.306543, 0.320622])
    x = np.arange(len(labels))
    width = 0.36

    figure, axis = plt.subplots(figsize=(12, 6.8))
    paper_bars = axis.bar(x - width / 2, paper, width, color="#334155", label="Makale RAMT")
    project_bars = axis.bar(x + width / 2, project, width, color="#0f766e", label="Bu proje - epoch 36 teacher")
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 0.55)
    axis.set_ylabel("Skor")
    axis.set_title("IU X-Ray: Makale ve Yerel Uygulama Sonuclari", fontsize=16, weight="bold")
    axis.grid(axis="y", alpha=0.22)
    axis.legend()
    axis.bar_label(paper_bars, fmt="%.3f", padding=3, fontsize=8)
    axis.bar_label(project_bars, fmt="%.3f", padding=3, fontsize=8)
    axis.text(
        0.01,
        -0.18,
        "Not: Split, tokenizer ve metrik implementasyonu birebir ayni olmadigi icin bu grafik yon gostericidir.",
        transform=axis.transAxes,
        fontsize=9,
        color="#991b1b",
    )
    figure.tight_layout()
    path = OUTPUT_DIR / "paper_vs_project_metrics.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (create_architecture_flow(), create_training_curves(), create_paper_comparison()):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
