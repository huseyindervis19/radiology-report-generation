from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx
import torch
from PIL import Image, ImageDraw, ImageFont

from src.metrics.clinical import CHEXPERT_OBSERVATIONS
from src.preprocessing.report import preprocess_report
from src.utils.config import get_nested, load_yaml_config
from src.utils.logger import get_logger


GRAPH_NOTE = (
    "MVP graph built from train-split report term mentions. "
    "This is not the paper's exact preconstructed disease graph and is not a clinical labeler."
)

OBSERVATION_PATTERNS = {
    "No Finding": [r"\bno acute (?:cardiopulmonary )?(?:disease|process|abnormality|findings?)\b", r"\bnormal chest\b"],
    "Enlarged Cardiomediastinum": [r"\benlarged cardiomediastinum\b", r"\bwidened mediastinum\b", r"\bmediastinal widening\b"],
    "Cardiomegaly": [r"\bcardiomegaly\b", r"\bcardiac enlargement\b", r"\benlarged heart\b", r"\bheart size is enlarged\b"],
    "Lung Opacity": [r"\bopacity\b", r"\bopacities\b", r"\bairspace disease\b", r"\binfiltrate\b"],
    "Lung Lesion": [r"\bnodule\b", r"\bnodular\b", r"\bmass\b", r"\blesion\b"],
    "Edema": [r"\bedema\b", r"\bpulmonary vascular congestion\b"],
    "Consolidation": [r"\bconsolidation\b", r"\bconsolidative\b"],
    "Pneumonia": [r"\bpneumonia\b", r"\bpneumonic\b"],
    "Atelectasis": [r"\batelectasis\b", r"\batelectatic\b"],
    "Pneumothorax": [r"\bpneumothorax\b"],
    "Pleural Effusion": [r"\bpleural effusion\b", r"\beffusion\b"],
    "Pleural Other": [r"\bpleural thickening\b", r"\bpleural scarring\b", r"\bpleural plaque\b"],
    "Fracture": [r"\bfracture\b", r"\bfractures\b"],
    "Support Devices": [r"\btube\b", r"\bcatheter\b", r"\bpacemaker\b", r"\bline\b", r"\bcentral venous\b"],
}


def read_reports(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def extract_observation_mentions(report: str) -> set[str]:
    """MVP term matcher for graph construction, not a clinical correctness labeler."""
    text = preprocess_report(report)
    mentions = {
        observation
        for observation, patterns in OBSERVATION_PATTERNS.items()
        if any(re.search(pattern, text) for pattern in patterns)
    }
    if len(mentions) > 1 and "No Finding" in mentions:
        mentions.remove("No Finding")
    return mentions


def build_cooccurrence_graph(rows: list[dict[str, str]], edge_threshold: float = 0.0) -> tuple[nx.Graph, dict[str, int], torch.Tensor]:
    graph = nx.Graph()
    graph.graph["note"] = GRAPH_NOTE
    graph.graph["edge_weight"] = "pair_count / number_of_train_reports_with_at_least_one_observation"
    for observation in CHEXPERT_OBSERVATIONS:
        graph.add_node(observation)

    node_counts = {observation: 0 for observation in CHEXPERT_OBSERVATIONS}
    pair_counts: dict[tuple[str, str], int] = {}
    usable_reports = 0

    for row in rows:
        report = row.get("processed_target_report") or row.get("target_report") or ""
        mentions = sorted(extract_observation_mentions(report))
        if not mentions:
            continue
        usable_reports += 1
        for observation in mentions:
            node_counts[observation] += 1
        for left, right in combinations(mentions, 2):
            pair_counts[(left, right)] = pair_counts.get((left, right), 0) + 1

    normalizer = max(usable_reports, 1)
    adjacency = torch.zeros((len(CHEXPERT_OBSERVATIONS), len(CHEXPERT_OBSERVATIONS)), dtype=torch.float32)
    for index, observation in enumerate(CHEXPERT_OBSERVATIONS):
        graph.nodes[observation]["count"] = node_counts[observation]
        adjacency[index, index] = 1.0

    observation_to_index = {observation: index for index, observation in enumerate(CHEXPERT_OBSERVATIONS)}
    for (left, right), count in pair_counts.items():
        weight = count / normalizer
        if weight < edge_threshold:
            continue
        graph.add_edge(left, right, count=count, weight=weight)
        left_index = observation_to_index[left]
        right_index = observation_to_index[right]
        adjacency[left_index, right_index] = weight
        adjacency[right_index, left_index] = weight

    graph.graph["train_report_count"] = len(rows)
    graph.graph["usable_report_count"] = usable_reports
    graph.graph["edge_threshold"] = edge_threshold
    return graph, node_counts, adjacency


def save_tensor_graph(path: Path, graph: nx.Graph, node_counts: dict[str, int], adjacency: torch.Tensor, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "node_names": CHEXPERT_OBSERVATIONS,
        "node_counts": node_counts,
        "adjacency": adjacency,
        "edge_index": torch.tensor([[CHEXPERT_OBSERVATIONS.index(u), CHEXPERT_OBSERVATIONS.index(v)] for u, v in graph.edges], dtype=torch.long).t().contiguous() if graph.number_of_edges() else torch.empty((2, 0), dtype=torch.long),
        "edge_weight": torch.tensor([graph.edges[u, v]["weight"] for u, v in graph.edges], dtype=torch.float32),
        "config": config,
        "note": GRAPH_NOTE,
    }
    torch.save(payload, path)


def draw_graph_png(graph: nx.Graph, path: Path, width: int = 1200, height: int = 900) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    positions = nx.circular_layout(graph)
    margin = 120
    coords = {
        node: (
            int((float(pos[0]) + 1.0) * 0.5 * (width - 2 * margin) + margin),
            int((float(pos[1]) + 1.0) * 0.5 * (height - 2 * margin) + margin),
        )
        for node, pos in positions.items()
    }
    max_count = max((int(data.get("count", 0)) for _, data in graph.nodes(data=True)), default=1)
    max_weight = max((float(data.get("weight", 0.0)) for _, _, data in graph.edges(data=True)), default=1.0)

    for left, right, data in graph.edges(data=True):
        weight = float(data.get("weight", 0.0))
        line_width = max(1, int(1 + 6 * weight / max(max_weight, 1e-12)))
        draw.line([coords[left], coords[right]], fill=(160, 170, 180), width=line_width)

    for node, data in graph.nodes(data=True):
        x, y = coords[node]
        count = int(data.get("count", 0))
        radius = 12 + int(18 * math.sqrt(count / max(max_count, 1)))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(41, 98, 255), outline=(15, 23, 42), width=2)
        draw.text((x + radius + 4, y - 6), f"{node} ({count})", fill=(15, 23, 42), font=font)

    draw.text((20, 20), "IU X-Ray MVP disease co-occurrence graph (train split only)", fill=(15, 23, 42), font=font)
    draw.text((20, height - 32), "Not the paper's exact preconstructed graph; term-mention MVP for later GE prototyping.", fill=(90, 90, 90), font=font)
    image.save(path)


def build_and_save_graph(
    train_csv: Path,
    graphml_path: Path,
    tensor_path: Path,
    png_path: Path,
    edge_threshold: float,
    config: dict[str, Any],
) -> nx.Graph:
    logger = get_logger("build_disease_graph")
    rows = read_reports(train_csv)
    graph, node_counts, adjacency = build_cooccurrence_graph(rows, edge_threshold=edge_threshold)
    graphml_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, graphml_path)
    save_tensor_graph(tensor_path, graph, node_counts, adjacency, config)
    draw_graph_png(graph, png_path)

    strongest_edges = sorted(graph.edges(data=True), key=lambda edge: edge[2].get("weight", 0.0), reverse=True)[:10]
    logger.info("Train rows read: %d", len(rows))
    logger.info("Node count: %d", graph.number_of_nodes())
    logger.info("Edge count: %d", graph.number_of_edges())
    logger.info("Edge threshold: %.6f", edge_threshold)
    logger.info("Strongest edges: %s", [(u, v, data["count"], round(data["weight"], 6)) for u, v, data in strongest_edges])
    logger.info("Saved GraphML: %s", graphml_path)
    logger.info("Saved tensor graph: %s", tensor_path)
    logger.info("Saved visualization: %s", png_path)
    logger.warning(GRAPH_NOTE)
    return graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MVP disease co-occurrence graph from IU X-Ray train split.")
    parser.add_argument("--config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument("--graphml-path", type=Path, default=Path("data/processed/disease_graph.graphml"))
    parser.add_argument("--tensor-path", type=Path, default=Path("data/processed/disease_graph.pt"))
    parser.add_argument("--png-path", type=Path, default=Path("outputs/visualizations/disease_graph.png"))
    parser.add_argument("--edge-threshold", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("build_disease_graph")
    try:
        config = load_yaml_config(args.config, schema="ghfe")
        edge_threshold = args.edge_threshold
        if edge_threshold is None:
            edge_threshold = float(get_nested(config, "ghfe.graph.edge_threshold", 0.0))
        build_and_save_graph(
            train_csv=args.train_csv,
            graphml_path=args.graphml_path,
            tensor_path=args.tensor_path,
            png_path=args.png_path,
            edge_threshold=edge_threshold,
            config=config,
        )
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
