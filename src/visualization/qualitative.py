from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class QualitativeSample:
    study_id: str
    image_id: str
    image_path: Path
    reference: str
    baseline_report: str
    ghfe_report: str
    ramt_report: str
    ramt_rouge_l: float
    outcome: str
    attention_map: np.ndarray | None
    active_nodes: list[tuple[str, float]]
    active_adjacency: np.ndarray | None
    flags: dict[str, dict[str, list[str]]]


def assign_relative_outcomes(scores: list[float]) -> list[str]:
    """Split a fixed sample into relative successes and failures by RAMT ROUGE-L."""
    if len(scores) < 2:
        raise ValueError("At least two scores are required for relative outcome assignment.")
    success_count = (len(scores) + 1) // 2
    ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    successful = set(ranked[:success_count])
    return ["successful" if index in successful else "failed" for index in range(len(scores))]


def observation_candidate_flags(
    reference_observations: set[str],
    generated_observations: set[str],
) -> dict[str, list[str]]:
    """Return lexical mismatch candidates; these are not clinical labels."""
    return {
        "hallucination_candidates": sorted(generated_observations - reference_observations),
        "missed_abnormality_candidates": sorted(reference_observations - generated_observations),
    }


def smooth_attention_map(
    attention_map: np.ndarray,
    image_shape: tuple[int, ...],
) -> np.ndarray:
    """Upsample a coarse attention grid for display without changing its values."""
    attention = np.asarray(attention_map, dtype=np.float32)
    if attention.ndim != 2 or attention.size == 0:
        raise ValueError("attention_map must be a non-empty 2D array")

    attention = np.nan_to_num(attention, nan=0.0, posinf=0.0, neginf=0.0)
    minimum = float(attention.min())
    maximum = float(attention.max())
    if maximum > minimum:
        attention = (attention - minimum) / (maximum - minimum)
    else:
        attention = np.zeros_like(attention)

    target_height, target_width = int(image_shape[0]), int(image_shape[1])
    if target_height <= 0 or target_width <= 0:
        raise ValueError("image_shape must contain positive height and width")

    attention_image = Image.fromarray(np.uint8(np.clip(attention, 0.0, 1.0) * 255.0))
    attention_image = attention_image.resize(
        (target_width, target_height),
        resample=Image.Resampling.BICUBIC,
    )
    blur_radius = max(1.0, min(target_height, target_width) * 0.012)
    attention_image = attention_image.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    smoothed = np.asarray(attention_image, dtype=np.float32) / 255.0
    smooth_minimum = float(smoothed.min())
    smooth_maximum = float(smoothed.max())
    if smooth_maximum > smooth_minimum:
        smoothed = (smoothed - smooth_minimum) / (smooth_maximum - smooth_minimum)
    return smoothed


def _radial_graph_positions(node_names: list[str]) -> dict[str, tuple[float, float]]:
    if not node_names:
        return {}
    if len(node_names) == 1:
        return {node_names[0]: (0.0, 0.0)}

    positions: dict[str, tuple[float, float]] = {node_names[0]: (0.0, 0.0)}
    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 + 2.0 * np.pi, len(node_names) - 1, endpoint=False)
    for node_name, angle in zip(node_names[1:], angles, strict=True):
        positions[node_name] = (1.25 * float(np.cos(angle)), 1.25 * float(np.sin(angle)))
    return positions


def _wrapped(label: str, text: str, width: int = 100) -> str:
    return f"{label}:\n{textwrap.fill(text or '[empty generation]', width=width)}"


def _flag_text(flags: dict[str, list[str]]) -> str:
    hallucinations = ", ".join(flags["hallucination_candidates"]) or "none"
    missed = ", ".join(flags["missed_abnormality_candidates"]) or "none"
    return f"lexical hallucination candidates: {hallucinations}\nlexical missed candidates: {missed}"


def render_qualitative_sample(sample: QualitativeSample, output_path: Path) -> None:
    """Render one comparison without importing model or training code."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(sample.image_path) as image_file:
        image = np.asarray(image_file.convert("RGB"))

    figure = plt.figure(figsize=(15, 11), constrained_layout=True)
    grid = figure.add_gridspec(2, 3, height_ratios=[1.0, 1.35])
    xray_axis = figure.add_subplot(grid[0, 0])
    attention_axis = figure.add_subplot(grid[0, 1])
    graph_axis = figure.add_subplot(grid[0, 2])
    report_axis = figure.add_subplot(grid[1, :])

    xray_axis.imshow(image, cmap="gray")
    xray_axis.set_title("Chest X-ray")
    xray_axis.axis("off")

    attention_axis.imshow(image)
    if sample.attention_map is not None:
        smoothed_attention = smooth_attention_map(sample.attention_map, image.shape)
        attention_axis.imshow(
            smoothed_attention,
            cmap="turbo",
            alpha=np.clip(0.16 + 0.46 * smoothed_attention, 0.16, 0.62),
            vmin=0.0,
            vmax=1.0,
        )
        attention_label = sample.active_nodes[0][0] if sample.active_nodes else "top graph node"
        attention_axis.set_title(f"RAMT attention: {attention_label}")
    else:
        attention_axis.text(0.5, 0.5, "Attention unavailable", ha="center", va="center", transform=attention_axis.transAxes)
        attention_axis.set_title("RAMT graph attention")
    attention_axis.axis("off")

    graph = nx.Graph()
    for node, score in sample.active_nodes:
        graph.add_node(node, score=score)
    if sample.active_adjacency is not None:
        for left in range(len(sample.active_nodes)):
            for right in range(left + 1, len(sample.active_nodes)):
                weight = float(sample.active_adjacency[left, right])
                if weight > 0.0:
                    graph.add_edge(sample.active_nodes[left][0], sample.active_nodes[right][0], weight=weight)
    if graph.nodes:
        node_names = [name for name, _score in sample.active_nodes]
        positions = _radial_graph_positions(node_names)
        scores = np.asarray([float(graph.nodes[node]["score"]) for node in graph.nodes], dtype=np.float32)
        normalized_scores = scores / max(float(scores.max()), 1e-12)
        sizes = 1200.0 + 2600.0 * normalized_scores
        edge_weights = np.asarray([graph.edges[edge]["weight"] for edge in graph.edges], dtype=np.float32)
        normalized_edges = edge_weights / max(float(edge_weights.max()), 1e-12) if edge_weights.size else edge_weights
        edge_widths = [1.2 + 5.0 * float(weight) for weight in normalized_edges]
        nx.draw_networkx_edges(
            graph,
            positions,
            ax=graph_axis,
            width=edge_widths,
            edge_color=edge_weights.tolist(),
            edge_cmap=plt.colormaps["Blues"],
            edge_vmin=0.0,
            edge_vmax=max(float(edge_weights.max()), 1e-12) if edge_weights.size else 1.0,
            alpha=0.85,
        )
        nx.draw_networkx_nodes(
            graph,
            positions,
            ax=graph_axis,
            node_size=sizes.tolist(),
            node_color=scores.tolist(),
            cmap=plt.colormaps["YlOrRd"],
            vmin=0.0,
            vmax=max(float(scores.max()), 1e-12),
            edgecolors="#7f1d1d",
            linewidths=1.8,
        )
        labels = {
            node: f"{textwrap.fill(node, width=14)}\n{graph.nodes[node]['score']:.3f}"
            for node in graph.nodes
        }
        nx.draw_networkx_labels(
            graph,
            positions,
            labels=labels,
            ax=graph_axis,
            font_size=7.5,
            font_color="white",
            font_weight="bold",
            bbox={"boxstyle": "round,pad=0.16", "fc": "#111827", "ec": "none", "alpha": 0.78},
        )
        nx.draw_networkx_edge_labels(
            graph,
            positions,
            edge_labels={edge: f"{graph.edges[edge]['weight']:.2f}" for edge in graph.edges},
            ax=graph_axis,
            font_size=7,
            font_color="#1e3a8a",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8},
        )
        graph_axis.margins(0.3)
        graph_axis.set_aspect("equal", adjustable="datalim")
    else:
        graph_axis.text(0.5, 0.5, "Graph activity unavailable", ha="center", va="center", transform=graph_axis.transAxes)
    graph_axis.set_title("Active disease graph subgraph")
    graph_axis.axis("off")

    report_axis.axis("off")
    sections = [
        _wrapped("Ground truth", sample.reference),
        _wrapped("Baseline", sample.baseline_report) + "\n" + _flag_text(sample.flags["baseline"]),
        _wrapped("GHFE", sample.ghfe_report) + "\n" + _flag_text(sample.flags["ghfe"]),
        _wrapped("RAMT teacher", sample.ramt_report) + "\n" + _flag_text(sample.flags["ramt"]),
    ]
    report_axis.text(0.0, 1.0, "\n\n".join(sections), ha="left", va="top", fontsize=9, family="monospace")
    figure.suptitle(
        f"{sample.outcome.upper()} | {sample.study_id} / {sample.image_id} | RAMT ROUGE-L={sample.ramt_rouge_l:.4f}",
        fontsize=14,
    )
    figure.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def sample_to_manifest_row(sample: QualitativeSample, figure_path: Path) -> dict[str, Any]:
    return {
        "study_id": sample.study_id,
        "image_id": sample.image_id,
        "image_path": str(sample.image_path),
        "outcome": sample.outcome,
        "ramt_rouge_l": sample.ramt_rouge_l,
        "reference": sample.reference,
        "baseline_report": sample.baseline_report,
        "ghfe_report": sample.ghfe_report,
        "ramt_report": sample.ramt_report,
        "baseline_hallucination_candidates": sample.flags["baseline"]["hallucination_candidates"],
        "baseline_missed_candidates": sample.flags["baseline"]["missed_abnormality_candidates"],
        "ghfe_hallucination_candidates": sample.flags["ghfe"]["hallucination_candidates"],
        "ghfe_missed_candidates": sample.flags["ghfe"]["missed_abnormality_candidates"],
        "ramt_hallucination_candidates": sample.flags["ramt"]["hallucination_candidates"],
        "ramt_missed_candidates": sample.flags["ramt"]["missed_abnormality_candidates"],
        "active_nodes": [{"name": name, "attention": score} for name, score in sample.active_nodes],
        "figure_path": str(figure_path),
    }
