from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "checkpoints" / "torch_cache"))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from scripts.build_disease_graph import extract_observation_mentions
from scripts.evaluate import build_model_from_config
from scripts.evaluate_ramt import build_ramt_model, load_ramt_weights, project_path, write_json
from src.datasets.iu_xray import create_iu_xray_dataloader
from src.models.ramt.teacher import RAMTTeacher
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed
from src.visualization.qualitative import (
    QualitativeSample,
    assign_relative_outcomes,
    observation_candidate_flags,
    render_qualitative_sample,
    sample_to_manifest_row,
)


MANIFEST_FIELDS = [
    "dataset_index",
    "study_id",
    "image_id",
    "image_path",
    "outcome",
    "ramt_rouge_l",
    "reference",
    "baseline_report",
    "ghfe_report",
    "ramt_report",
    "baseline_hallucination_candidates",
    "baseline_missed_candidates",
    "ghfe_hallucination_candidates",
    "ghfe_missed_candidates",
    "ramt_hallucination_candidates",
    "ramt_missed_candidates",
    "active_nodes",
    "figure_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create RAMT qualitative report and graph-attention comparisons.")
    parser.add_argument("--ramt-config", type=Path, default=Path("configs/ramt_m2.yaml"))
    parser.add_argument("--ghfe-config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--baseline-checkpoint", type=Path, default=Path("checkpoints/baseline/best.pt"))
    parser.add_argument("--ghfe-checkpoint", type=Path, default=Path("checkpoints/ghfe/best.pt"))
    parser.add_argument("--ramt-checkpoint", type=Path, default=Path("checkpoints/ramt/best.pt"))
    parser.add_argument("--graph-tensor", type=Path, default=Path("data/processed/disease_graph.pt"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/test.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/visualizations/qualitative"))
    parser.add_argument("--num-examples", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--random-sample", action="store_true")
    parser.add_argument("--sample-seed", type=int, default=None)
    parser.add_argument("--generation-max-length", type=int, default=None)
    parser.add_argument("--top-graph-nodes", type=int, default=None)
    return parser.parse_args()


def select_dataset_indices(
    dataset_size: int,
    num_examples: int,
    start_index: int,
    random_sample: bool,
    sample_seed: int,
) -> list[int]:
    if num_examples > dataset_size:
        raise ValueError(f"Requested {num_examples} examples from a dataset of size {dataset_size}.")
    if start_index < 0:
        raise ValueError("start-index must be non-negative.")
    if random_sample:
        if start_index != 0:
            raise ValueError("--random-sample and a non-zero --start-index cannot be used together.")
        return sorted(random.Random(sample_seed).sample(range(dataset_size), num_examples))

    stop_index = start_index + num_examples
    if stop_index > dataset_size:
        raise ValueError(f"Requested test range [{start_index}, {stop_index}) exceeds the split size {dataset_size}.")
    return list(range(start_index, stop_index))


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint must contain a dictionary: {path}")
    return payload


@torch.inference_mode()
def _generate_reports(model: torch.nn.Module, images: torch.Tensor, tokenizer: WordTokenizer, max_length: int) -> list[str]:
    model.eval()
    generated_ids = model.generate(images=images, max_length=max_length)
    return [tokenizer.decode(row.detach().cpu().tolist()) for row in generated_ids]


def _release_model(model: torch.nn.Module, device: torch.device) -> None:
    model.to("cpu")
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


@torch.inference_mode()
def extract_graph_attention(
    teacher: RAMTTeacher,
    images: torch.Tensor,
    top_k: int,
) -> tuple[list[np.ndarray], list[list[tuple[str, float]]], list[np.ndarray]]:
    graph_embedding = getattr(getattr(teacher.model, "ghfe", None), "graph_embedding", None)
    if graph_embedding is None:
        return [None] * images.shape[0], [[] for _ in range(images.shape[0])], [None] * images.shape[0]  # type: ignore[list-item]
    visual_features = teacher.model.encoder(images)
    graph_output = graph_embedding(visual_features)
    attention = graph_output.attention_weights
    spatial_height, spatial_width = visual_features.shape[-2:]
    node_scores = attention.mean(dim=1)
    effective_top_k = min(top_k, node_scores.shape[1])
    top_scores, top_indices = torch.topk(node_scores, k=effective_top_k, dim=1)
    maps: list[np.ndarray] = []
    nodes: list[list[tuple[str, float]]] = []
    adjacencies: list[np.ndarray] = []
    for batch_index in range(images.shape[0]):
        indices = top_indices[batch_index]
        primary_index = int(indices[0])
        attention_map = attention[batch_index, :, primary_index].reshape(spatial_height, spatial_width)
        attention_map = attention_map.detach().float().cpu().numpy()
        minimum = float(attention_map.min())
        maximum = float(attention_map.max())
        attention_map = (attention_map - minimum) / max(maximum - minimum, 1e-12)
        maps.append(attention_map)
        nodes.append(
            [
                (graph_output.node_names[int(node_index)], float(score))
                for score, node_index in zip(top_scores[batch_index].detach().cpu(), indices.detach().cpu())
            ]
        )
        adjacency = graph_embedding.adjacency.index_select(0, indices).index_select(1, indices)
        adjacencies.append(adjacency.detach().float().cpu().numpy())
    return maps, nodes, adjacencies


def _write_manifest_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            serialized = {
                key: json.dumps(value, ensure_ascii=True) if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            }
            writer.writerow(serialized)


def run_qualitative_analysis(args: argparse.Namespace) -> dict[str, Any]:
    logger = get_logger("qualitative_analysis")
    ramt_config = load_yaml_config(project_path(args.ramt_config), schema="ramt")
    ghfe_config = load_yaml_config(project_path(args.ghfe_config), schema="ghfe")
    baseline_config = load_yaml_config(project_path(args.baseline_config), schema="baseline")
    seed = int(get_nested(ramt_config, "seed", 42))
    set_seed(seed)
    num_examples = args.num_examples or int(get_nested(ramt_config, "qualitative.num_examples", 5))
    generation_max_length = args.generation_max_length or int(
        get_nested(ramt_config, "qualitative.generation_max_length", 16)
    )
    top_graph_nodes = args.top_graph_nodes or int(get_nested(ramt_config, "qualitative.top_graph_nodes", 4))
    if num_examples < 5:
        raise ValueError("FAZ 21 requires at least 5 qualitative examples.")
    if generation_max_length < 2 or top_graph_nodes <= 0:
        raise ValueError("generation_max_length must be at least 2 and top_graph_nodes must be positive.")

    tokenizer = WordTokenizer.load_json(project_path(args.vocab_json))
    device = get_device(str(get_nested(ramt_config, "device", "auto")))
    base_loader = create_iu_xray_dataloader(
        split_csv=project_path(args.split_csv),
        tokenizer=tokenizer,
        image_size=int(get_nested(baseline_config, "image.size", 224)),
        split="test",
        batch_size=num_examples,
        num_workers=0,
        project_root=PROJECT_ROOT,
        max_length=int(get_nested(baseline_config, "decoder.max_length", 80)),
        shuffle=False,
    )
    sample_seed = seed if args.sample_seed is None else args.sample_seed
    selected_indices = select_dataset_indices(
        dataset_size=len(base_loader.dataset),
        num_examples=num_examples,
        start_index=args.start_index,
        random_sample=args.random_sample,
        sample_seed=sample_seed,
    )
    selected_dataset = Subset(base_loader.dataset, selected_indices)
    loader = DataLoader(
        selected_dataset,
        batch_size=num_examples,
        shuffle=False,
        num_workers=0,
        collate_fn=base_loader.collate_fn,
    )
    batch = next(iter(loader))
    if batch["image"].shape[0] < num_examples:
        raise RuntimeError(f"Test split contains fewer than {num_examples} examples.")
    images = batch["image"].to(device)

    logger.info("Device diagnostics: %s", get_device_diagnostics())
    logger.info("Device: %s | examples: %d | test indices: %s", device.type, num_examples, selected_indices)
    if args.random_sample:
        logger.info("Random qualitative selection seed: %d", sample_seed)
    baseline_build_config = copy.deepcopy(baseline_config)
    baseline_build_config.setdefault("model", {})["pretrained"] = False
    baseline = build_model_from_config(baseline_build_config, tokenizer)
    baseline.load_state_dict(_load_checkpoint(project_path(args.baseline_checkpoint))["model"], strict=True)
    baseline.to(device)
    baseline_reports = _generate_reports(baseline, images, tokenizer, generation_max_length)
    _release_model(baseline, device)

    ghfe_wrapper = build_ramt_model(
        tokenizer,
        baseline_config,
        ghfe_config,
        project_path(args.graph_tensor),
        "student",
    )
    ghfe_model = ghfe_wrapper.model
    ghfe_model.load_state_dict(_load_checkpoint(project_path(args.ghfe_checkpoint))["model"], strict=True)
    ghfe_model.to(device)
    ghfe_reports = _generate_reports(ghfe_model, images, tokenizer, generation_max_length)
    _release_model(ghfe_model, device)

    teacher = build_ramt_model(
        tokenizer,
        baseline_config,
        ghfe_config,
        project_path(args.graph_tensor),
        "teacher",
    )
    if not isinstance(teacher, RAMTTeacher):
        raise RuntimeError("RAMT model factory did not return a teacher.")
    ramt_checkpoint = _load_checkpoint(project_path(args.ramt_checkpoint))
    load_ramt_weights(teacher, ramt_checkpoint, "teacher")
    teacher.to(device)
    ramt_reports = _generate_reports(teacher, images, tokenizer, generation_max_length)
    attention_maps, active_nodes, active_adjacencies = extract_graph_attention(teacher, images, top_graph_nodes)

    from src.metrics.nlg import evaluate_pair

    ramt_scores = [evaluate_pair(generated, reference)["rouge_l"] for generated, reference in zip(ramt_reports, batch["raw_report"])]
    outcomes = assign_relative_outcomes(ramt_scores)
    output_dir = project_path(args.output_dir)
    manifest_rows: list[dict[str, Any]] = []
    for index in range(num_examples):
        reference = batch["raw_report"][index]
        reference_mentions = extract_observation_mentions(reference)
        reports = {
            "baseline": baseline_reports[index],
            "ghfe": ghfe_reports[index],
            "ramt": ramt_reports[index],
        }
        flags = {
            name: observation_candidate_flags(reference_mentions, extract_observation_mentions(report))
            for name, report in reports.items()
        }
        sample = QualitativeSample(
            study_id=batch["study_id"][index],
            image_id=batch["image_id"][index],
            image_path=Path(batch["image_path"][index]),
            reference=reference,
            baseline_report=baseline_reports[index],
            ghfe_report=ghfe_reports[index],
            ramt_report=ramt_reports[index],
            ramt_rouge_l=ramt_scores[index],
            outcome=outcomes[index],
            attention_map=attention_maps[index],
            active_nodes=active_nodes[index],
            active_adjacency=active_adjacencies[index],
            flags=flags,
        )
        dataset_index = selected_indices[index] + 1
        figure_path = output_dir / outcomes[index] / f"{dataset_index:03d}_{sample.study_id}_{sample.image_id}.png"
        render_qualitative_sample(sample, figure_path)
        manifest_row = sample_to_manifest_row(sample, figure_path)
        manifest_row["dataset_index"] = selected_indices[index]
        manifest_rows.append(manifest_row)

    _release_model(teacher, device)
    payload = {
        "phase": 21,
        "num_examples": len(manifest_rows),
        "successful_count": sum(row["outcome"] == "successful" for row in manifest_rows),
        "failed_count": sum(row["outcome"] == "failed" for row in manifest_rows),
        "selection": (
            f"Random test examples selected with seed {sample_seed}."
            if args.random_sample
            else f"Sequential test examples starting at index {args.start_index}."
        ),
        "selected_test_indices": selected_indices,
        "sample_seed": sample_seed if args.random_sample else None,
        "attention": "Mean graph-node attention; heatmap shows the highest-attention node over the 7x7 visual grid.",
        "candidate_flag_note": (
            "Hallucination and missed-abnormality fields are lexical observation-term mismatch candidates only. "
            "They are not clinical labels and do not account for negation."
        ),
        "checkpoints": {
            "baseline": str(project_path(args.baseline_checkpoint)),
            "ghfe": str(project_path(args.ghfe_checkpoint)),
            "ramt_teacher": str(project_path(args.ramt_checkpoint)),
        },
        "examples": manifest_rows,
    }
    write_json(output_dir / "manifest.json", payload)
    _write_manifest_csv(output_dir / "manifest.csv", manifest_rows)
    logger.info("Wrote %d qualitative comparisons to %s", len(manifest_rows), output_dir)
    return payload


def main() -> int:
    args = parse_args()
    logger = get_logger("qualitative_analysis")
    try:
        payload = run_qualitative_analysis(args)
        print(f"num_examples: {payload['num_examples']}")
        print(f"successful_count: {payload['successful_count']}")
        print(f"failed_count: {payload['failed_count']}")
        print(f"output_dir: {project_path(args.output_dir)}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
