from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "checkpoints" / "torch_cache"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import torch

from src.datasets.iu_xray import create_iu_xray_dataloader
from src.datasets.mimic_cxr import create_mimic_cxr_dataloader
from src.metrics.clinical import ClinicalExample, JsonClinicalLabelExtractor, evaluate_labeled_examples
from src.metrics.nlg import aggregate_scores, evaluate_pair
from src.models.ghfe.ghfe import create_ghfe_model
from src.models.ramt.student import RAMTStudent
from src.models.ramt.teacher import RAMTTeacher
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed
from src.visualization.metrics import generate_evaluation_visualizations


NLG_FIELDS = ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "meteor", "rouge_l"]
CLINICAL_FIELDS = ["precision", "recall", "f1"]
COMPARISON_FIELDS = [
    "model",
    "evaluated_weights",
    "num_examples",
    "empty_generation_count",
    *NLG_FIELDS,
    "clinical_status",
    *CLINICAL_FIELDS,
    "checkpoint",
    "metrics_source",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RAMT student or EMA teacher on IU X-Ray.")
    parser.add_argument("--config", type=Path, default=Path("configs/ramt_m2.yaml"))
    parser.add_argument("--ghfe-config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--graph-tensor", type=Path, default=None)
    parser.add_argument("--split-csv", type=Path, default=None)
    parser.add_argument("--vocab-json", type=Path, default=None)
    parser.add_argument("--model-source", choices=["config", "student", "teacher"], default="config")
    parser.add_argument("--labels-json", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/metrics/ramt_results.json"))
    parser.add_argument("--pairs-csv", type=Path, default=Path("outputs/generated_reports/ramt_test_pairs.csv"))
    parser.add_argument("--comparison-csv", type=Path, default=Path("outputs/metrics/model_comparison.csv"))
    parser.add_argument("--baseline-nlg-json", type=Path, default=Path("outputs/metrics/baseline_nlg.json"))
    parser.add_argument("--baseline-clinical-json", type=Path, default=Path("outputs/metrics/baseline_clinical.json"))
    parser.add_argument("--ghfe-results-csv", type=Path, default=Path("outputs/metrics/ghfe_ablation.csv"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--generation-max-length", type=int, default=None)
    parser.add_argument("--visualization-dir", type=Path, default=Path("outputs/visualizations/evaluation"))
    parser.add_argument("--no-visualizations", action="store_true")
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_ramt_model(
    tokenizer: WordTokenizer,
    baseline_config: dict[str, Any],
    ghfe_config: dict[str, Any],
    graph_tensor: Path,
    source: str,
) -> RAMTStudent | RAMTTeacher:
    base_model = create_ghfe_model(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        graph_tensor_path=graph_tensor,
        pretrained=False,
        freeze_encoder=bool(get_nested(baseline_config, "model.freeze_encoder", True)),
        projection_dim=int(get_nested(ghfe_config, "ghfe.projection_dim", 256)),
        semantic_top_k=int(get_nested(ghfe_config, "ghfe.semantic.top_k", 3)),
        graph_hidden_dim=int(get_nested(ghfe_config, "ghfe.graph.hidden_dim", 128)),
        use_visual=True,
        use_semantic=bool(get_nested(ghfe_config, "ghfe.semantic.enabled", True)),
        use_graph=bool(get_nested(ghfe_config, "ghfe.graph.enabled", True)),
        d_model=int(get_nested(baseline_config, "decoder.d_model", 256)),
        nhead=int(get_nested(baseline_config, "decoder.nhead", 4)),
        num_layers=int(get_nested(baseline_config, "decoder.num_layers", 2)),
        dim_feedforward=int(get_nested(baseline_config, "decoder.dim_feedforward", 512)),
        dropout=float(get_nested(baseline_config, "decoder.dropout", 0.1)),
        max_length=int(get_nested(baseline_config, "decoder.max_length", 80)),
    )
    if source == "student":
        return RAMTStudent(base_model)
    if source == "teacher":
        return RAMTTeacher(base_model)
    raise ValueError(f"Unsupported RAMT evaluation source: {source}")


def load_ramt_weights(
    model: RAMTStudent | RAMTTeacher,
    checkpoint: dict[str, Any],
    source: str,
) -> None:
    state_key = f"{source}_state_dict"
    if state_key not in checkpoint:
        available = sorted(key for key in checkpoint if key.endswith("_state_dict"))
        raise KeyError(f"RAMT checkpoint does not contain {state_key}; available state dicts: {available}")
    model.load_state_dict(checkpoint[state_key], strict=True)
    if isinstance(model, RAMTTeacher):
        model.freeze()


def evaluate_generation(
    model: RAMTStudent | RAMTTeacher,
    dataloader: torch.utils.data.DataLoader,
    tokenizer: WordTokenizer,
    device: torch.device,
    max_batches: int | None,
    generation_max_length: int,
) -> tuple[list[dict[str, Any]], dict[str, float], int]:
    model.eval()
    pair_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, float]] = []
    empty_generation_count = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader, start=1):
            if max_batches is not None and batch_idx > max_batches:
                break
            images = batch["image"].to(device)
            generated_ids = model.generate(images=images, max_length=generation_max_length)
            for item_idx in range(generated_ids.shape[0]):
                generated = tokenizer.decode(generated_ids[item_idx].detach().cpu().tolist())
                reference = batch["raw_report"][item_idx]
                empty_generation_count += int(not generated)
                scores = evaluate_pair(generated, reference)
                metric_rows.append(scores)
                pair_rows.append(
                    {
                        "study_id": batch["study_id"][item_idx],
                        "image_id": batch["image_id"][item_idx],
                        "generated": generated,
                        "reference": reference,
                        **scores,
                    }
                )
    if not pair_rows:
        raise RuntimeError("No test examples were evaluated.")
    return pair_rows, aggregate_scores(metric_rows), empty_generation_count


def evaluate_clinical(
    pair_rows: list[dict[str, Any]],
    labels_json: Path | None,
) -> dict[str, Any]:
    if labels_json is None:
        return {
            "status": "labeler_unavailable",
            "metrics": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "reason": (
                "Official clinical label extraction backend is not configured. "
                "No rule-based or fake fallback labels were generated."
            ),
            "todo": "Provide precomputed official labels with --labels-json to compute Precision/Recall/F1.",
        }
    extractor = JsonClinicalLabelExtractor(labels_json)
    examples = [
        ClinicalExample(
            study_id=row["study_id"],
            image_id=row["image_id"],
            generated=row["generated"],
            reference=row["reference"],
        )
        for row in pair_rows
    ]
    metrics = evaluate_labeled_examples(examples, extractor)
    micro = metrics["micro"]
    return {
        "status": "complete",
        "labels_json": str(labels_json),
        "metrics": metrics,
        "precision": micro["precision"],
        "recall": micro["recall"],
        "f1": micro["f1"],
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def baseline_comparison_row(nlg_path: Path, clinical_path: Path) -> dict[str, Any]:
    nlg = _read_json(nlg_path)
    clinical = _read_json(clinical_path)
    metrics = (nlg or {}).get("metrics") or {}
    clinical_metrics = (clinical or {}).get("metrics") or {}
    micro = clinical_metrics.get("micro") or {}
    return {
        "model": "baseline",
        "evaluated_weights": "model",
        "num_examples": (nlg or {}).get("num_examples"),
        "empty_generation_count": (nlg or {}).get("empty_generation_count"),
        **{field: metrics.get(field) for field in NLG_FIELDS},
        "clinical_status": (clinical or {}).get("status", "metrics_unavailable"),
        "precision": micro.get("precision"),
        "recall": micro.get("recall"),
        "f1": micro.get("f1"),
        "checkpoint": (nlg or {}).get("checkpoint"),
        "metrics_source": str(nlg_path),
    }


def ghfe_comparison_row(path: Path) -> dict[str, Any]:
    selected: dict[str, str] | None = None
    if path.exists():
        with path.open(newline="", encoding="utf-8") as csv_file:
            rows = list(csv.DictReader(csv_file))
        selected = next((row for row in rows if row.get("variant") == "v_ge_se"), None)
    selected = selected or {}
    return {
        "model": "ghfe",
        "evaluated_weights": "v_ge_se",
        "num_examples": selected.get("num_examples"),
        "empty_generation_count": selected.get("empty_generation_count"),
        **{field: selected.get(field) for field in NLG_FIELDS},
        "clinical_status": selected.get("clinical_status", "metrics_unavailable"),
        "precision": selected.get("precision"),
        "recall": selected.get("recall"),
        "f1": selected.get("f1"),
        "checkpoint": selected.get("checkpoint"),
        "metrics_source": str(path),
    }


def ramt_comparison_row(payload: dict[str, Any], output_json: Path) -> dict[str, Any]:
    clinical = payload["clinical"]
    return {
        "model": "ramt",
        "evaluated_weights": payload["evaluated_weights"],
        "num_examples": payload["num_examples"],
        "empty_generation_count": payload["empty_generation_count"],
        **payload["nlg_metrics"],
        "clinical_status": clinical["status"],
        "precision": clinical["precision"],
        "recall": clinical["recall"],
        "f1": clinical["f1"],
        "checkpoint": payload["checkpoint"],
        "metrics_source": str(output_json),
    }


def evaluate_ramt(args: argparse.Namespace) -> dict[str, Any]:
    logger = get_logger("evaluate_ramt")
    ramt_config = load_yaml_config(project_path(args.config), schema="ramt")
    ghfe_config = load_yaml_config(project_path(args.ghfe_config), schema="ghfe")
    baseline_config = load_yaml_config(project_path(args.baseline_config), schema="baseline")
    seed = int(get_nested(ramt_config, "seed", get_nested(baseline_config, "seed", 42)))
    set_seed(seed)
    source = args.model_source
    if source == "config":
        source = str(get_nested(ramt_config, "evaluation.model", "teacher"))
    if source not in {"student", "teacher"}:
        raise ValueError("configs/ramt_m2.yaml evaluation.model must be 'student' or 'teacher'.")

    dataset_name = str(get_nested(ramt_config, "data.dataset", "iu_xray"))
    vocab_source = args.vocab_json or Path(
        get_nested(ramt_config, "data.vocab_json", get_nested(baseline_config, "data.vocab_json"))
    )
    split_source = args.split_csv or Path(
        get_nested(ramt_config, "evaluation.split_csv", "data/splits/test.csv")
    )
    graph_source = args.graph_tensor or Path(
        get_nested(ramt_config, "data.graph_tensor", "data/processed/disease_graph.pt")
    )
    checkpoint_source = args.checkpoint or Path(
        get_nested(ramt_config, "output.checkpoint_dir", "checkpoints/ramt")
    ) / "best.pt"
    tokenizer = WordTokenizer.load_json(project_path(vocab_source))
    device = get_device(str(get_nested(ramt_config, "device", "auto")))
    checkpoint_path = project_path(checkpoint_source)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"RAMT checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_ramt_model(
        tokenizer,
        baseline_config,
        ghfe_config,
        project_path(graph_source),
        source,
    )
    load_ramt_weights(model, checkpoint, source)
    model.to(device)
    model.eval()

    dataloader_factory = create_mimic_cxr_dataloader if dataset_name == "mimic_cxr" else create_iu_xray_dataloader
    dataloader = dataloader_factory(
        split_csv=project_path(split_source),
        tokenizer=tokenizer,
        image_size=int(get_nested(baseline_config, "image.size", 224)),
        split="test",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        project_root=PROJECT_ROOT,
        max_length=int(get_nested(baseline_config, "decoder.max_length", 80)),
        shuffle=False,
    )
    generation_max_length = args.generation_max_length or int(get_nested(baseline_config, "decoder.max_length", 80))
    logger.info("Device diagnostics: %s", get_device_diagnostics())
    logger.info("Device: %s | evaluated RAMT weights: %s", device.type, source)
    logger.info("Checkpoint epoch: %s | val_loss: %s", checkpoint.get("epoch"), checkpoint.get("val_loss"))

    pair_rows, nlg_metrics, empty_generation_count = evaluate_generation(
        model=model,
        dataloader=dataloader,
        tokenizer=tokenizer,
        device=device,
        max_batches=args.max_batches,
        generation_max_length=generation_max_length,
    )
    labels_json = project_path(args.labels_json) if args.labels_json is not None else None
    clinical = evaluate_clinical(pair_rows, labels_json)
    pairs_path = project_path(Path(get_nested(ramt_config, "evaluation.pairs_csv", args.pairs_csv)))
    output_json = project_path(Path(get_nested(ramt_config, "evaluation.output_json", args.output_json)))
    comparison_path = project_path(Path(get_nested(ramt_config, "evaluation.comparison_csv", args.comparison_csv)))
    write_csv(pairs_path, pair_rows, ["study_id", "image_id", "generated", "reference", *NLG_FIELDS])
    payload = {
        "model": "ramt",
        "evaluated_weights": source,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "split_csv": str(project_path(split_source)),
        "dataset": dataset_name,
        "num_examples": len(pair_rows),
        "empty_generation_count": empty_generation_count,
        "generation_max_length": generation_max_length,
        "nlg_metrics": nlg_metrics,
        "clinical": clinical,
        "pairs_csv": str(pairs_path),
    }
    write_json(output_json, payload)
    comparison_rows = [ramt_comparison_row(payload, output_json)]
    if dataset_name == "iu_xray":
        comparison_rows = [
            baseline_comparison_row(project_path(args.baseline_nlg_json), project_path(args.baseline_clinical_json)),
            ghfe_comparison_row(project_path(args.ghfe_results_csv)),
            *comparison_rows,
        ]
    write_csv(comparison_path, comparison_rows, COMPARISON_FIELDS)
    visualization_paths: list[Path] = []
    if not args.no_visualizations:
        try:
            visualization_paths = generate_evaluation_visualizations(
                payload,
                comparison_rows,
                project_path(args.visualization_dir),
            )
        except Exception as exc:
            logger.warning("Evaluation completed, but visualization generation failed: %s", exc)
    payload["visualizations"] = [str(path) for path in visualization_paths]
    write_json(output_json, payload)
    logger.info("NLG metrics: %s", nlg_metrics)
    logger.info("Clinical status: %s", clinical["status"])
    logger.info("Wrote %s, %s and %s", output_json, pairs_path, comparison_path)
    return payload


def main() -> int:
    args = parse_args()
    logger = get_logger("evaluate_ramt")
    try:
        payload = evaluate_ramt(args)
        print(f"evaluated_weights: {payload['evaluated_weights']}")
        for key in NLG_FIELDS:
            print(f"{key}: {payload['nlg_metrics'][key]:.6f}")
        print(f"clinical_status: {payload['clinical']['status']}")
        for key in CLINICAL_FIELDS:
            value = payload["clinical"][key]
            print(f"{key}: {'unavailable' if value is None else f'{value:.6f}'}")
        print(f"num_examples: {payload['num_examples']}")
        for path in payload["visualizations"]:
            print(f"evaluation_visualization: {path}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
