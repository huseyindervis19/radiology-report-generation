from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


TRAINING_FIELDS = [
    "epoch",
    "total",
    "Ls",
    "Lr",
    "Li",
    "lambda",
    "beta",
    "val_loss",
    "optimizer_steps",
    "ema_steps",
]


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _prepare_output_dir(path: Path | str) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _save_figure(figure: Any, path: Path) -> Path:
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    _pyplot().close(figure)
    return path


def _style_axis(axis: Any, title: str, ylabel: str) -> None:
    axis.set_title(title, fontsize=13, fontweight="bold", pad=12)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)


def _normalise_history(history: list[dict[str, Any]]) -> list[dict[str, float | int]]:
    by_epoch: dict[int, dict[str, float | int]] = {}
    for raw_row in history:
        epoch = int(raw_row["epoch"])
        row: dict[str, float | int] = {"epoch": epoch}
        for field in TRAINING_FIELDS[1:]:
            value = raw_row.get(field, 0)
            row[field] = int(value) if field.endswith("_steps") else float(value)
        by_epoch[epoch] = row
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def write_training_history(
    history: list[dict[str, Any]],
    metrics_dir: Path | str,
) -> tuple[Path, Path]:
    rows = _normalise_history(history)
    if not rows:
        raise ValueError("Training history is empty.")
    output_dir = _prepare_output_dir(metrics_dir)
    csv_path = output_dir / "ramt_history.csv"
    json_path = output_dir / "ramt_history.json"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TRAINING_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps({"epochs": rows}, indent=2), encoding="utf-8")
    return csv_path, json_path


def generate_training_visualizations(
    history: list[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    rows = _normalise_history(history)
    if not rows:
        raise ValueError("Training history is empty.")
    output_dir = _prepare_output_dir(output_dir)
    plt = _pyplot()
    epochs = [row["epoch"] for row in rows]
    best_row = min(rows, key=lambda row: float(row["val_loss"]))
    paths: list[Path] = []

    figure, axis = plt.subplots(figsize=(11, 6.2))
    axis.plot(epochs, [row["total"] for row in rows], label="Total train loss", color="#2563eb", linewidth=2)
    axis.plot(epochs, [row["Ls"] for row in rows], label="Supervised loss (Ls)", color="#059669", linewidth=2)
    axis.plot(epochs, [row["val_loss"] for row in rows], label="Validation loss", color="#dc2626", linewidth=2)
    axis.scatter([best_row["epoch"]], [best_row["val_loss"]], color="#111827", zorder=5)
    axis.annotate(
        f"Best val: {float(best_row['val_loss']):.4f}\nEpoch {best_row['epoch']}",
        (best_row["epoch"], best_row["val_loss"]),
        xytext=(10, 12),
        textcoords="offset points",
        fontsize=9,
    )
    _style_axis(axis, "RAMT Training and Validation Loss", "Loss")
    axis.legend(frameon=False)
    paths.append(_save_figure(figure, output_dir / "training_loss_overview.png"))

    figure, axis = plt.subplots(figsize=(11, 6.2))
    axis.plot(epochs, [row["Lr"] for row in rows], label="Report consistency (Lr)", color="#7c3aed", linewidth=2)
    axis.plot(epochs, [row["Li"] for row in rows], label="Feature consistency (Li)", color="#d97706", linewidth=2)
    _style_axis(axis, "RAMT Consistency Losses and Ramp-up", "Consistency loss")
    secondary = axis.twinx()
    secondary.plot(epochs, [row["lambda"] for row in rows], label="Lambda", color="#0891b2", linestyle="--", linewidth=2)
    secondary.plot(epochs, [row["beta"] for row in rows], label="Beta", color="#4b5563", linestyle=":", linewidth=2)
    secondary.set_ylabel("Weight")
    lines = axis.get_lines() + secondary.get_lines()
    axis.legend(lines, [line.get_label() for line in lines], frameon=False, loc="best")
    paths.append(_save_figure(figure, output_dir / "consistency_tracking.png"))

    figure, axis = plt.subplots(figsize=(11, 6.2))
    axis.plot(epochs, [row["optimizer_steps"] for row in rows], label="Optimizer steps", color="#1d4ed8", linewidth=2)
    axis.plot(epochs, [row["ema_steps"] for row in rows], label="EMA steps", color="#ea580c", linestyle="--", linewidth=2)
    _style_axis(axis, "RAMT Optimization Progress", "Cumulative steps")
    axis.legend(frameon=False)
    paths.append(_save_figure(figure, output_dir / "optimization_progress.png"))
    return paths


def _as_float(value: Any) -> float | None:
    if value in (None, "", "None", "unavailable"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bar_plot(
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    path: Path,
    color: str,
) -> Path:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(10, 6))
    bars = axis.bar(labels, values, color=color, width=0.65)
    axis.set_title(title, fontsize=13, fontweight="bold", pad=12)
    axis.set_ylabel(ylabel)
    axis.set_ylim(0, max(1.0, max(values, default=0.0) * 1.2))
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=4, fontsize=9)
    figure.tight_layout()
    return _save_figure(figure, path)


def generate_evaluation_visualizations(
    payload: dict[str, Any],
    comparison_rows: list[dict[str, Any]],
    output_dir: Path | str,
) -> list[Path]:
    output_dir = _prepare_output_dir(output_dir)
    nlg = payload["nlg_metrics"]
    nlg_labels = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L"]
    nlg_values = [float(nlg[key]) for key in ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "meteor", "rouge_l")]
    paths = [
        _bar_plot(
            nlg_labels,
            nlg_values,
            f"RAMT Test Metrics ({payload['evaluated_weights']} weights)",
            "Score",
            output_dir / "nlg_metrics.png",
            "#2563eb",
        )
    ]

    clinical = payload["clinical"]
    clinical_values = [_as_float(clinical.get(key)) for key in ("precision", "recall", "f1")]
    if all(value is not None for value in clinical_values):
        paths.append(
            _bar_plot(
                ["Precision", "Recall", "F1"],
                [float(value) for value in clinical_values if value is not None],
                "Clinical Test Metrics",
                "Score",
                output_dir / "clinical_metrics.png",
                "#059669",
            )
        )
    else:
        plt = _pyplot()
        figure, axis = plt.subplots(figsize=(10, 4.5))
        axis.axis("off")
        axis.text(0.5, 0.62, "Clinical metrics unavailable", ha="center", fontsize=16, fontweight="bold")
        axis.text(
            0.5,
            0.42,
            "Provide official labels with --labels-json to calculate Precision, Recall and F1.",
            ha="center",
            fontsize=11,
            color="#4b5563",
        )
        paths.append(_save_figure(figure, output_dir / "clinical_metrics.png"))

    total = int(payload["num_examples"])
    empty = int(payload["empty_generation_count"])
    paths.append(
        _bar_plot(
            ["Generated report", "Empty output"],
            [float(total - empty), float(empty)],
            "Test Generation Summary",
            "Number of examples",
            output_dir / "generation_summary.png",
            "#7c3aed",
        )
    )

    metric_keys = ("bleu_4", "meteor", "rouge_l")
    usable_rows = [row for row in comparison_rows if any(_as_float(row.get(key)) is not None for key in metric_keys)]
    if usable_rows:
        plt = _pyplot()
        figure, axis = plt.subplots(figsize=(11, 6.2))
        width = 0.24
        positions = list(range(len(usable_rows)))
        colors = ("#2563eb", "#d97706", "#059669")
        labels = ("BLEU-4", "METEOR", "ROUGE-L")
        for offset, (key, label, color) in enumerate(zip(metric_keys, labels, colors)):
            values = [_as_float(row.get(key)) or 0.0 for row in usable_rows]
            x_values = [position + (offset - 1) * width for position in positions]
            axis.bar(x_values, values, width=width, label=label, color=color)
        x_labels = []
        sample_counts = set()
        for row in usable_rows:
            sample_count = row.get("num_examples")
            sample_counts.add(str(sample_count))
            suffix = f"\n(n={sample_count})" if sample_count not in (None, "") else ""
            x_labels.append(f"{str(row.get('model', 'unknown')).upper()}{suffix}")
        axis.set_xticks(positions, x_labels)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Score")
        axis.set_title("Available Model Comparison", fontsize=13, fontweight="bold", pad=12)
        if len(sample_counts) > 1:
            axis.text(
                0.5,
                -0.16,
                "Caution: sample counts differ; compare scores only after matching evaluation protocols.",
                transform=axis.transAxes,
                ha="center",
                fontsize=9,
                color="#991b1b",
            )
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
        paths.append(_save_figure(figure, output_dir / "model_comparison.png"))
    return paths
