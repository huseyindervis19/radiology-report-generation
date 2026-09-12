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

import torch

from src.datasets.iu_xray import create_iu_xray_dataloader
from src.metrics.nlg import aggregate_scores, evaluate_pair
from src.models.baseline import create_baseline_model
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config, resolve_project_path
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed


METRIC_FIELDS = ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "meteor", "rouge_l"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline checkpoint on IU X-Ray test split.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/baseline/best.pt"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/test.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/metrics/baseline_nlg.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/metrics/baseline_nlg.csv"))
    parser.add_argument("--pairs-csv", type=Path, default=Path("outputs/generated_reports/baseline_test_pairs.csv"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--generation-max-length", type=int, default=None)
    return parser.parse_args()


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device)


def build_model_from_config(config: dict[str, Any], tokenizer: WordTokenizer) -> torch.nn.Module:
    return create_baseline_model(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        pretrained=bool(get_nested(config, "model.pretrained", True)),
        freeze_encoder=bool(get_nested(config, "model.freeze_encoder", True)),
        d_model=int(get_nested(config, "decoder.d_model", 256)),
        nhead=int(get_nested(config, "decoder.nhead", 4)),
        num_layers=int(get_nested(config, "decoder.num_layers", 2)),
        dim_feedforward=int(get_nested(config, "decoder.dim_feedforward", 512)),
        dropout=float(get_nested(config, "decoder.dropout", 0.1)),
        max_length=int(get_nested(config, "decoder.max_length", 80)),
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    logger = get_logger("evaluate")
    config = load_yaml_config(resolve_project_path(args.config, PROJECT_ROOT), schema="baseline")
    args.checkpoint = resolve_project_path(args.checkpoint, PROJECT_ROOT)
    args.split_csv = resolve_project_path(args.split_csv, PROJECT_ROOT)
    args.vocab_json = resolve_project_path(args.vocab_json, PROJECT_ROOT)
    args.output_json = resolve_project_path(args.output_json, PROJECT_ROOT)
    args.output_csv = resolve_project_path(args.output_csv, PROJECT_ROOT)
    args.pairs_csv = resolve_project_path(args.pairs_csv, PROJECT_ROOT)
    set_seed(int(get_nested(config, "seed", 42)))
    tokenizer = WordTokenizer.load_json(args.vocab_json)
    device = get_device(str(get_nested(config, "device", "auto")))
    checkpoint = load_checkpoint(args.checkpoint, device=device)
    model = build_model_from_config(config, tokenizer)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    max_length = args.generation_max_length or int(get_nested(config, "decoder.max_length", 80))
    dataloader = create_iu_xray_dataloader(
        split_csv=args.split_csv,
        tokenizer=tokenizer,
        image_size=int(get_nested(config, "image.size", 224)),
        split="test",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        project_root=PROJECT_ROOT,
        max_length=int(get_nested(config, "decoder.max_length", 80)),
        shuffle=False,
    )

    logger.info("Device diagnostics: %s", get_device_diagnostics())
    logger.info("Device: %s", device.type)
    logger.info("Checkpoint epoch: %s | val_loss: %s", checkpoint.get("epoch"), checkpoint.get("val_loss"))
    logger.info("Test batches: %d | batch_size=%d", len(dataloader), args.batch_size)

    pair_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, float]] = []
    empty_generation_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader, start=1):
            if args.max_batches is not None and batch_idx > args.max_batches:
                break
            images = batch["image"].to(device)
            generated_ids = model.generate(images=images, max_length=max_length)
            for item_idx in range(generated_ids.shape[0]):
                generated = tokenizer.decode(generated_ids[item_idx].detach().cpu().tolist())
                reference = batch["raw_report"][item_idx]
                if not generated:
                    empty_generation_count += 1
                    logger.warning("Empty generation for study_id=%s image_id=%s", batch["study_id"][item_idx], batch["image_id"][item_idx])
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

    aggregate = aggregate_scores(metric_rows)
    payload = {
        "checkpoint": str(args.checkpoint),
        "split_csv": str(args.split_csv),
        "num_examples": len(pair_rows),
        "empty_generation_count": empty_generation_count,
        "metrics": aggregate,
    }
    write_json(args.output_json, payload)
    write_csv(args.output_csv, [{**aggregate, "num_examples": len(pair_rows), "empty_generation_count": empty_generation_count}], ["num_examples", "empty_generation_count", *METRIC_FIELDS])
    write_csv(args.pairs_csv, pair_rows, ["study_id", "image_id", "generated", "reference", *METRIC_FIELDS])

    logger.info("Examples evaluated: %d", len(pair_rows))
    logger.info("Empty generations: %d", empty_generation_count)
    logger.info("Metrics: %s", aggregate)
    logger.info("Wrote %s", args.output_json)
    logger.info("Wrote %s", args.output_csv)
    logger.info("Wrote %s", args.pairs_csv)
    return payload


def main() -> int:
    args = parse_args()
    logger = get_logger("evaluate")
    try:
        payload = evaluate(args)
        for key, value in payload["metrics"].items():
            print(f"{key}: {value:.6f}")
        print(f"num_examples: {payload['num_examples']}")
        print(f"empty_generation_count: {payload['empty_generation_count']}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
