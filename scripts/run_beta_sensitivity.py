from __future__ import annotations

import argparse
import csv
import gc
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

from scripts.evaluate_ramt import NLG_FIELDS, build_ramt_model, evaluate_clinical, evaluate_generation, write_csv, write_json
from src.datasets.iu_xray import create_iu_xray_dataloader
from src.datasets.ramt_semi_supervised import create_ramt_dataloader
from src.models.ramt.student import RAMTStudent
from src.models.ramt.teacher import create_teacher_from_student
from src.preprocessing.tokenizer import WordTokenizer
from src.training.ramt_trainer import RAMTTrainer, RAMTTrainerConfig
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed


DEFAULT_BETAS = [0.05, 0.2, 1.0, 5.0, 20.0]
CSV_FIELDS = [
    "beta",
    "seed",
    "epochs",
    "batch_size",
    "accumulation_steps",
    "max_train_batches",
    "max_val_batches",
    "max_eval_batches",
    "evaluated_weights",
    "train_total",
    "train_Ls",
    "train_Lr",
    "train_Li",
    "train_lambda",
    "val_loss",
    "num_examples",
    "empty_generation_count",
    *NLG_FIELDS,
    "clinical_status",
    "precision",
    "recall",
    "f1",
    "checkpoint",
    "config_snapshot",
    "pairs_csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run M2-friendly RAMT beta sensitivity experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/ramt_m2.yaml"))
    parser.add_argument("--ghfe-config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--graph-tensor", type=Path, default=Path("data/processed/disease_graph.pt"))
    parser.add_argument("--labels-json", type=Path, default=None)
    parser.add_argument("--betas", type=float, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--accumulation-steps", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--generation-max-length", type=int, default=None)
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/metrics/beta_sensitivity.csv"))
    parser.add_argument("--snapshot-dir", type=Path, default=Path("outputs/metrics/beta_sensitivity_configs"))
    parser.add_argument("--pairs-dir", type=Path, default=Path("outputs/generated_reports/beta_sensitivity"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/beta_sensitivity"))
    parser.add_argument("--tensorboard-dir", type=Path, default=Path("runs/beta_sensitivity"))
    parser.add_argument("--rouge-figure", type=Path, default=Path("outputs/visualizations/beta_vs_rouge_l.png"))
    parser.add_argument("--f1-figure", type=Path, default=Path("outputs/visualizations/beta_vs_f1.png"))
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_betas(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("At least one beta value is required.")
    if any(value <= 0.0 for value in values):
        raise ValueError(f"All beta values must be positive, got {values}")
    if len(set(values)) != len(values):
        raise ValueError(f"Beta values must be unique, got {values}")
    return values


def beta_slug(beta: float) -> str:
    return f"beta_{beta:g}".replace(".", "p")


def resolve_budget(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, int]:
    return {
        "epochs": args.epochs if args.epochs is not None else int(get_nested(config, "sensitivity.epochs", 1)),
        "accumulation_steps": (
            args.accumulation_steps
            if args.accumulation_steps is not None
            else int(get_nested(config, "sensitivity.accumulation_steps", 1))
        ),
        "max_train_batches": (
            args.max_train_batches
            if args.max_train_batches is not None
            else int(get_nested(config, "sensitivity.max_train_batches", 1))
        ),
        "max_val_batches": (
            args.max_val_batches
            if args.max_val_batches is not None
            else int(get_nested(config, "sensitivity.max_val_batches", 1))
        ),
        "max_eval_batches": (
            args.max_eval_batches
            if args.max_eval_batches is not None
            else int(get_nested(config, "sensitivity.max_eval_batches", 2))
        ),
        "generation_max_length": (
            args.generation_max_length
            if args.generation_max_length is not None
            else int(get_nested(config, "sensitivity.generation_max_length", 16))
        ),
    }


def validate_budget(budget: dict[str, int]) -> None:
    non_positive = {name: value for name, value in budget.items() if value <= 0}
    if non_positive:
        raise ValueError(f"Sensitivity budget values must be positive: {non_positive}")


def plot_beta_metric(rows: list[dict[str, Any]], metric: str, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    betas = [float(row["beta"]) for row in rows]
    values = [row.get(metric) for row in rows]
    figure = plt.figure(figsize=(7, 4.5))
    axis = figure.add_axes((0.12, 0.15, 0.83, 0.78))
    available = [(beta, float(value)) for beta, value in zip(betas, values) if value not in (None, "")]
    if available:
        axis.plot(
            [item[0] for item in available],
            [item[1] for item in available],
            marker="o",
            linewidth=2,
            color="#176B87",
        )
    else:
        axis.text(
            0.5,
            0.5,
            "Clinical labeler unavailable\nF1 was not calculated",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    axis.set_xscale("log")
    axis.set_xticks(betas, labels=[f"{value:g}" for value in betas])
    axis.set_xlabel("Beta")
    axis.set_ylabel("ROUGE-L" if metric == "rouge_l" else "Clinical F1")
    axis.set_title("RAMT Beta Sensitivity")
    axis.grid(True, alpha=0.25)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def create_loaders(
    baseline_config: dict[str, Any],
    ramt_config: dict[str, Any],
    tokenizer: WordTokenizer,
    seed: int,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    batch_size = int(get_nested(ramt_config, "ramt.physical_batch_size", 4))
    labeled_per_batch = int(get_nested(ramt_config, "ramt.labeled_per_batch", 1))
    unlabeled_per_batch = int(get_nested(ramt_config, "ramt.unlabeled_per_batch", 3))
    num_workers = int(get_nested(baseline_config, "training.num_workers", 0))
    image_size = int(get_nested(baseline_config, "image.size", 224))
    max_length = int(get_nested(baseline_config, "decoder.max_length", 80))
    splits_dir = PROJECT_ROOT / get_nested(baseline_config, "data.splits_dir")
    common = {
        "tokenizer": tokenizer,
        "image_size": image_size,
        "batch_size": batch_size,
        "seed": seed,
        "num_workers": num_workers,
        "project_root": PROJECT_ROOT,
        "max_length": max_length,
    }
    train_loader = create_ramt_dataloader(
        split_csv=splits_dir / "train.csv",
        labeled_fraction=float(get_nested(ramt_config, "ramt.labeled_fraction", 0.25)),
        labeled_per_batch=labeled_per_batch,
        unlabeled_per_batch=unlabeled_per_batch,
        split="train",
        **common,
    )
    val_loader = create_ramt_dataloader(split_csv=splits_dir / "val.csv", split="val", **common)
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


def run_beta_sensitivity(args: argparse.Namespace) -> list[dict[str, Any]]:
    logger = get_logger("beta_sensitivity")
    ramt_config = load_yaml_config(project_path(args.config), schema="ramt")
    ghfe_config = load_yaml_config(project_path(args.ghfe_config), schema="ghfe")
    baseline_config = load_yaml_config(project_path(args.baseline_config), schema="baseline")
    configured_betas = get_nested(ramt_config, "sensitivity.betas", DEFAULT_BETAS)
    betas = validate_betas(args.betas if args.betas is not None else [float(value) for value in configured_betas])
    budget = resolve_budget(args, ramt_config)
    validate_budget(budget)
    seed = int(get_nested(ramt_config, "seed", get_nested(baseline_config, "seed", 42)))
    tokenizer = WordTokenizer.load_json(PROJECT_ROOT / get_nested(baseline_config, "data.vocab_json"))
    device = get_device(str(get_nested(ramt_config, "device", "auto")))
    evaluated_weights = str(get_nested(ramt_config, "sensitivity.evaluation_model", "teacher"))
    if evaluated_weights not in {"student", "teacher"}:
        raise ValueError("sensitivity.evaluation_model must be 'student' or 'teacher'.")
    labels_json = project_path(args.labels_json) if args.labels_json is not None else None
    graph_tensor = project_path(args.graph_tensor)
    output_csv = project_path(args.output_csv)
    snapshot_dir = project_path(args.snapshot_dir)
    pairs_dir = project_path(args.pairs_dir)
    checkpoint_root = project_path(args.checkpoint_dir)
    tensorboard_root = project_path(args.tensorboard_dir)
    batch_size = int(get_nested(ramt_config, "ramt.physical_batch_size", 4))

    logger.info("Device diagnostics: %s", get_device_diagnostics())
    logger.info("Device: %s | betas: %s | budget: %s", device.type, betas, budget)
    rows: list[dict[str, Any]] = []
    for beta in betas:
        slug = beta_slug(beta)
        logger.info("Starting sensitivity run %s", slug)
        set_seed(seed)
        train_loader, val_loader, test_loader = create_loaders(baseline_config, ramt_config, tokenizer, seed)
        student = build_ramt_model(tokenizer, baseline_config, ghfe_config, graph_tensor, "student")
        if not isinstance(student, RAMTStudent):
            raise RuntimeError("Sensitivity model factory did not return RAMTStudent.")
        teacher = create_teacher_from_student(student)
        run_checkpoint_dir = checkpoint_root / slug
        run_tensorboard_dir = tensorboard_root / slug
        snapshot_path = snapshot_dir / f"{slug}.json"
        pairs_path = pairs_dir / f"{slug}_pairs.csv"
        snapshot = {
            "phase": 20,
            "experiment": "RAMT beta sensitivity",
            "beta": beta,
            "seed": seed,
            "device": device.type,
            "device_diagnostics": get_device_diagnostics(),
            "splits": {
                "train": str(PROJECT_ROOT / get_nested(baseline_config, "data.splits_dir") / "train.csv"),
                "val": str(PROJECT_ROOT / get_nested(baseline_config, "data.splits_dir") / "val.csv"),
                "test": str(PROJECT_ROOT / get_nested(baseline_config, "data.splits_dir") / "test.csv"),
            },
            "budget": {**budget, "batch_size": batch_size},
            "evaluated_weights": evaluated_weights,
            "clinical_labeler": "precomputed_json" if labels_json is not None else "unavailable",
            "baseline_config": baseline_config,
            "ghfe_config": ghfe_config,
            "ramt_config": ramt_config,
        }
        write_json(snapshot_path, snapshot)
        trainer_config = RAMTTrainerConfig(
            epochs=budget["epochs"],
            accumulation_steps=budget["accumulation_steps"],
            lr_decoder=float(get_nested(baseline_config, "training.lr_decoder", 1e-4)),
            lr_encoder=float(get_nested(baseline_config, "training.lr_encoder", 1e-5)),
            grad_clip_norm=float(get_nested(baseline_config, "training.grad_clip_norm", 1.0)),
            ema_alpha=float(get_nested(ramt_config, "ramt.ema_alpha", 0.99)),
            beta=beta,
            rampup_epochs=int(get_nested(ramt_config, "consistency.rampup_epochs", 5)),
            report_weight=float(get_nested(ramt_config, "consistency.report_weight", 1.0)),
            report_temperature=float(get_nested(ramt_config, "consistency.report_temperature", 1.0)),
            feature_weight=float(get_nested(ramt_config, "consistency.feature_weight", 1.0)),
            feature_mode=str(get_nested(ramt_config, "consistency.feature_mode", "mse")),
            checkpoint_dir=run_checkpoint_dir,
            tensorboard_dir=run_tensorboard_dir,
            max_train_batches=budget["max_train_batches"],
            max_val_batches=budget["max_val_batches"],
        )
        trainer = RAMTTrainer(
            student=student,
            teacher=teacher,
            train_loader=train_loader,
            val_loader=val_loader,
            tokenizer=tokenizer,
            device=device,
            config=trainer_config,
            raw_config={**snapshot, "snapshot_path": str(snapshot_path)},
        )
        train_metrics = trainer.train()
        evaluation_model = trainer.teacher if evaluated_weights == "teacher" else trainer.student
        pair_rows, nlg_metrics, empty_generation_count = evaluate_generation(
            model=evaluation_model,
            dataloader=test_loader,
            tokenizer=tokenizer,
            device=device,
            max_batches=budget["max_eval_batches"],
            generation_max_length=budget["generation_max_length"],
        )
        write_csv(pairs_path, pair_rows, ["study_id", "image_id", "generated", "reference", *NLG_FIELDS])
        clinical = evaluate_clinical(pair_rows, labels_json)
        row = {
            "beta": beta,
            "seed": seed,
            "epochs": budget["epochs"],
            "batch_size": batch_size,
            "accumulation_steps": budget["accumulation_steps"],
            "max_train_batches": budget["max_train_batches"],
            "max_val_batches": budget["max_val_batches"],
            "max_eval_batches": budget["max_eval_batches"],
            "evaluated_weights": evaluated_weights,
            "train_total": train_metrics["total"],
            "train_Ls": train_metrics["Ls"],
            "train_Lr": train_metrics["Lr"],
            "train_Li": train_metrics["Li"],
            "train_lambda": train_metrics["lambda"],
            "val_loss": train_metrics["val_loss"],
            "num_examples": len(pair_rows),
            "empty_generation_count": empty_generation_count,
            **nlg_metrics,
            "clinical_status": clinical["status"],
            "precision": clinical["precision"],
            "recall": clinical["recall"],
            "f1": clinical["f1"],
            "checkpoint": str(run_checkpoint_dir / "best.pt"),
            "config_snapshot": str(snapshot_path),
            "pairs_csv": str(pairs_path),
        }
        rows.append(row)
        write_csv(output_csv, rows, CSV_FIELDS)
        logger.info("Completed %s | ROUGE-L=%s | F1=%s", slug, row["rouge_l"], row["f1"])

        del trainer, student, teacher, evaluation_model, train_loader, val_loader, test_loader
        gc.collect()
        if device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    plot_beta_metric(rows, "rouge_l", project_path(args.rouge_figure))
    plot_beta_metric(rows, "f1", project_path(args.f1_figure))
    logger.info("Wrote %s", output_csv)
    return rows


def main() -> int:
    args = parse_args()
    logger = get_logger("beta_sensitivity")
    try:
        rows = run_beta_sensitivity(args)
        for row in rows:
            f1 = "unavailable" if row["f1"] is None else f"{row['f1']:.6f}"
            print(f"beta={row['beta']:g} rouge_l={row['rouge_l']:.6f} f1={f1}")
        print(f"output_csv: {project_path(args.output_csv)}")
        print(f"rouge_figure: {project_path(args.rouge_figure)}")
        print(f"f1_figure: {project_path(args.f1_figure)}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
