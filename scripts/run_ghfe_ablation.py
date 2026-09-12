from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "checkpoints" / "torch_cache"))

import torch

from src.datasets.iu_xray import create_iu_xray_dataloader
from src.metrics.clinical import ClinicalExample, JsonClinicalLabelExtractor, evaluate_labeled_examples
from src.metrics.nlg import aggregate_scores, evaluate_pair
from src.models.ghfe.ghfe import create_ghfe_model
from src.preprocessing.tokenizer import WordTokenizer
from src.training.baseline_trainer import BaselineTrainer, BaselineTrainerConfig
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed


NLG_FIELDS = ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "meteor", "rouge_l"]
CLINICAL_FIELDS = ["precision", "recall", "f1"]


@dataclass(frozen=True)
class AblationVariant:
    name: str
    use_visual: bool
    use_graph: bool
    use_semantic: bool


ABLATION_VARIANTS = [
    AblationVariant("v", use_visual=True, use_graph=False, use_semantic=False),
    AblationVariant("v_ge", use_visual=True, use_graph=True, use_semantic=False),
    AblationVariant("v_se", use_visual=True, use_graph=False, use_semantic=True),
    AblationVariant("v_ge_se", use_visual=True, use_graph=True, use_semantic=True),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small GHFE ablation over V, V+GE, V+SE and V+GE+SE variants.")
    parser.add_argument("--config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--graph-tensor", type=Path, default=Path("data/processed/disease_graph.pt"))
    parser.add_argument("--labels-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/metrics/ghfe_ablation.csv"))
    parser.add_argument("--config-snapshot", type=Path, default=Path("outputs/metrics/ghfe_ablation_config.json"))
    parser.add_argument("--pairs-dir", type=Path, default=Path("outputs/generated_reports/ghfe_ablation"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int, default=1)
    parser.add_argument("--max-val-batches", type=int, default=1)
    parser.add_argument("--max-eval-batches", type=int, default=2)
    parser.add_argument("--generation-max-length", type=int, default=16)
    parser.add_argument("--pretrained", choices=["config", "true", "false"], default="false")
    return parser.parse_args()


def resolve_bool_arg(value: str, default: bool) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    return default


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def create_loaders(
    baseline_config: dict[str, Any],
    tokenizer: WordTokenizer,
    batch_size: int,
    num_workers: int,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    image_size = int(get_nested(baseline_config, "image.size", 224))
    max_length = int(get_nested(baseline_config, "decoder.max_length", 80))
    splits_dir = PROJECT_ROOT / get_nested(baseline_config, "data.splits_dir")
    train_loader = create_iu_xray_dataloader(
        split_csv=splits_dir / "train.csv",
        tokenizer=tokenizer,
        image_size=image_size,
        split="train",
        batch_size=batch_size,
        num_workers=num_workers,
        project_root=PROJECT_ROOT,
        max_length=max_length,
    )
    val_loader = create_iu_xray_dataloader(
        split_csv=splits_dir / "val.csv",
        tokenizer=tokenizer,
        image_size=image_size,
        split="val",
        batch_size=batch_size,
        num_workers=num_workers,
        project_root=PROJECT_ROOT,
        max_length=max_length,
        shuffle=False,
    )
    test_loader = create_iu_xray_dataloader(
        split_csv=splits_dir / "test.csv",
        tokenizer=tokenizer,
        image_size=image_size,
        split="test",
        batch_size=batch_size,
        num_workers=num_workers,
        project_root=PROJECT_ROOT,
        max_length=max_length,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader


def build_variant_model(
    variant: AblationVariant,
    tokenizer: WordTokenizer,
    baseline_config: dict[str, Any],
    ghfe_config: dict[str, Any],
    graph_tensor: Path,
    pretrained: bool,
) -> torch.nn.Module:
    return create_ghfe_model(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        graph_tensor_path=graph_tensor,
        pretrained=pretrained,
        freeze_encoder=bool(get_nested(baseline_config, "model.freeze_encoder", True)),
        projection_dim=int(get_nested(ghfe_config, "ghfe.projection_dim", 256)),
        semantic_top_k=int(get_nested(ghfe_config, "ghfe.semantic.top_k", 3)),
        graph_hidden_dim=int(get_nested(ghfe_config, "ghfe.graph.hidden_dim", 128)),
        use_visual=variant.use_visual,
        use_graph=variant.use_graph,
        use_semantic=variant.use_semantic,
        d_model=int(get_nested(baseline_config, "decoder.d_model", 256)),
        nhead=int(get_nested(baseline_config, "decoder.nhead", 4)),
        num_layers=int(get_nested(baseline_config, "decoder.num_layers", 2)),
        dim_feedforward=int(get_nested(baseline_config, "decoder.dim_feedforward", 512)),
        dropout=float(get_nested(baseline_config, "decoder.dropout", 0.1)),
        max_length=int(get_nested(baseline_config, "decoder.max_length", 80)),
    )


def evaluate_generation(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    tokenizer: WordTokenizer,
    device: torch.device,
    max_eval_batches: int | None,
    generation_max_length: int,
) -> tuple[list[dict[str, Any]], dict[str, float], int]:
    model.eval()
    pair_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, float]] = []
    empty_generation_count = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader, start=1):
            if max_eval_batches is not None and batch_idx > max_eval_batches:
                break
            images = batch["image"].to(device)
            generated_ids = model.generate(images=images, max_length=generation_max_length)
            for item_idx in range(generated_ids.shape[0]):
                generated = tokenizer.decode(generated_ids[item_idx].detach().cpu().tolist())
                reference = batch["raw_report"][item_idx]
                if not generated:
                    empty_generation_count += 1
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
    return pair_rows, aggregate_scores(metric_rows), empty_generation_count


def clinical_summary(pair_rows: list[dict[str, Any]], labels_json: Path | None) -> tuple[str, dict[str, float | None], str]:
    if labels_json is None:
        return (
            "labeler_unavailable",
            {"precision": None, "recall": None, "f1": None},
            "Official clinical label extraction backend is not configured; no fake clinical labels were generated.",
        )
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
    return "complete", {"precision": micro["precision"], "recall": micro["recall"], "f1": micro["f1"]}, ""


def run_ablation(args: argparse.Namespace) -> list[dict[str, Any]]:
    logger = get_logger("run_ghfe_ablation")
    ghfe_config = load_yaml_config(args.config, schema="ghfe")
    baseline_config = load_yaml_config(args.baseline_config, schema="baseline")
    seed = int(get_nested(ghfe_config, "seed", get_nested(baseline_config, "seed", 42)))
    tokenizer = WordTokenizer.load_json(PROJECT_ROOT / get_nested(baseline_config, "data.vocab_json"))
    num_workers = int(get_nested(baseline_config, "training.num_workers", 0))
    train_loader, val_loader, test_loader = create_loaders(baseline_config, tokenizer, args.batch_size, num_workers)
    device = get_device(str(get_nested(baseline_config, "device", "auto")))
    pretrained = resolve_bool_arg(args.pretrained, bool(get_nested(baseline_config, "model.pretrained", True)))

    snapshot = {
        "note": "FAZ 13 GHFE ablation. Same split, seed and training budget across variants.",
        "seed": seed,
        "device_diagnostics": get_device_diagnostics(),
        "device": device.type,
        "variants": [variant.__dict__ for variant in ABLATION_VARIANTS],
        "budget": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "accumulation_steps": args.accumulation_steps,
            "max_train_batches": args.max_train_batches,
            "max_val_batches": args.max_val_batches,
            "max_eval_batches": args.max_eval_batches,
            "generation_max_length": args.generation_max_length,
            "pretrained": pretrained,
        },
        "baseline_config": baseline_config,
        "ghfe_config": ghfe_config,
        "clinical_labeler": "json" if args.labels_json else "unavailable",
    }
    write_json(args.config_snapshot, snapshot)
    logger.info("Device diagnostics: %s", get_device_diagnostics())
    logger.info("Device: %s", device.type)
    logger.info("Config snapshot: %s", args.config_snapshot)

    rows: list[dict[str, Any]] = []
    for variant in ABLATION_VARIANTS:
        logger.info("Running ablation variant: %s", variant.name)
        set_seed(seed)
        model = build_variant_model(variant, tokenizer, baseline_config, ghfe_config, args.graph_tensor, pretrained)
        trainer_config = BaselineTrainerConfig(
            epochs=args.epochs,
            accumulation_steps=args.accumulation_steps,
            lr_decoder=float(get_nested(baseline_config, "training.lr_decoder", 1e-4)),
            lr_encoder=float(get_nested(baseline_config, "training.lr_encoder", 1e-5)),
            grad_clip_norm=float(get_nested(baseline_config, "training.grad_clip_norm", 1.0)),
            checkpoint_dir=PROJECT_ROOT / "checkpoints" / "ghfe_ablation" / variant.name,
            generated_reports_dir=PROJECT_ROOT / "outputs" / "generated_reports",
            tensorboard_dir=PROJECT_ROOT / "runs" / "ghfe_ablation" / variant.name,
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches,
            generation_max_length=args.generation_max_length,
            generated_report_prefix=f"ghfe_ablation_{variant.name}",
        )
        trainer = BaselineTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            tokenizer=tokenizer,
            device=device,
            config=trainer_config,
            raw_config={"baseline": baseline_config, "ghfe": ghfe_config, "variant": variant.__dict__},
        )
        train_metrics = trainer.train()
        pair_rows, nlg_metrics, empty_generation_count = evaluate_generation(
            model=model,
            test_loader=test_loader,
            tokenizer=tokenizer,
            device=device,
            max_eval_batches=args.max_eval_batches,
            generation_max_length=args.generation_max_length,
        )
        args.pairs_dir.mkdir(parents=True, exist_ok=True)
        pairs_path = args.pairs_dir / f"{variant.name}_pairs.csv"
        write_csv(pairs_path, pair_rows, ["study_id", "image_id", "generated", "reference", *NLG_FIELDS])
        clinical_status, clinical_metrics, clinical_note = clinical_summary(pair_rows, args.labels_json)
        row = {
            "variant": variant.name,
            "use_visual": variant.use_visual,
            "use_graph": variant.use_graph,
            "use_semantic": variant.use_semantic,
            "seed": seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "accumulation_steps": args.accumulation_steps,
            "max_train_batches": args.max_train_batches,
            "max_val_batches": args.max_val_batches,
            "max_eval_batches": args.max_eval_batches,
            "train_loss": train_metrics["train_loss"],
            "val_loss": train_metrics["val_loss"],
            "num_examples": len(pair_rows),
            "empty_generation_count": empty_generation_count,
            **nlg_metrics,
            "clinical_status": clinical_status,
            "precision": clinical_metrics["precision"],
            "recall": clinical_metrics["recall"],
            "f1": clinical_metrics["f1"],
            "clinical_note": clinical_note,
            "checkpoint": str(trainer_config.checkpoint_dir / "best.pt"),
            "pairs_csv": str(pairs_path),
        }
        rows.append(row)
        logger.info("%s metrics: %s", variant.name, row)
    fieldnames = [
        "variant",
        "use_visual",
        "use_graph",
        "use_semantic",
        "seed",
        "epochs",
        "batch_size",
        "accumulation_steps",
        "max_train_batches",
        "max_val_batches",
        "max_eval_batches",
        "train_loss",
        "val_loss",
        "num_examples",
        "empty_generation_count",
        *NLG_FIELDS,
        "clinical_status",
        *CLINICAL_FIELDS,
        "clinical_note",
        "checkpoint",
        "pairs_csv",
    ]
    write_csv(args.output_csv, rows, fieldnames)
    logger.info("Wrote ablation CSV: %s", args.output_csv)
    return rows


def main() -> int:
    args = parse_args()
    logger = get_logger("run_ghfe_ablation")
    try:
        rows = run_ablation(args)
        for row in rows:
            print(
                f"{row['variant']}: train_loss={row['train_loss']:.6f} val_loss={row['val_loss']:.6f} "
                f"bleu_4={row['bleu_4']:.6f} rouge_l={row['rouge_l']:.6f} clinical_status={row['clinical_status']}"
            )
        print(f"output_csv: {args.output_csv}")
        print(f"config_snapshot: {args.config_snapshot}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
