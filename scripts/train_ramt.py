from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "checkpoints" / "torch_cache"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

from src.datasets.ramt_semi_supervised import create_ramt_dataloader
from src.models.ghfe.ghfe import create_ghfe_model
from src.models.ramt.student import create_student
from src.models.ramt.teacher import create_teacher_from_student
from src.preprocessing.tokenizer import WordTokenizer
from src.training.ramt_trainer import RAMTTrainer, RAMTTrainerConfig
from src.utils.config import get_nested, load_yaml_config, resolve_project_path
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed
from src.visualization.metrics import generate_training_visualizations, write_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train full RAMT on IU X-Ray.")
    parser.add_argument("--config", type=Path, default=Path("configs/ramt_m2.yaml"))
    parser.add_argument("--ghfe-config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--graph-tensor", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--labeled-per-batch", type=int, default=None)
    parser.add_argument("--unlabeled-per-batch", type=int, default=None)
    parser.add_argument("--accumulation-steps", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--feature-mode", choices=["mse", "correlation"], default=None)
    parser.add_argument("--pretrained", choices=["config", "true", "false"], default="config")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from a RAMT checkpoint.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics/training"))
    parser.add_argument("--visualization-dir", type=Path, default=Path("outputs/visualizations/training"))
    parser.add_argument("--no-visualizations", action="store_true")
    return parser.parse_args()


def resolve_bool_arg(value: str, default: bool) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    return default


def main() -> int:
    args = parse_args()
    logger = get_logger("train_ramt")
    try:
        ramt_config = load_yaml_config(resolve_project_path(args.config, PROJECT_ROOT), schema="ramt")
        ghfe_config = load_yaml_config(resolve_project_path(args.ghfe_config, PROJECT_ROOT), schema="ghfe")
        baseline_config = load_yaml_config(resolve_project_path(args.baseline_config, PROJECT_ROOT), schema="baseline")
        seed = int(get_nested(ramt_config, "seed", get_nested(baseline_config, "seed", 42)))
        set_seed(seed)

        vocab_path = get_nested(ramt_config, "data.vocab_json", get_nested(baseline_config, "data.vocab_json"))
        tokenizer = WordTokenizer.load_json(resolve_project_path(vocab_path, PROJECT_ROOT))
        image_size = int(get_nested(ramt_config, "data.image_size", get_nested(baseline_config, "image.size", 224)))
        max_length = int(get_nested(baseline_config, "decoder.max_length", 80))
        batch_size = args.batch_size or int(get_nested(ramt_config, "ramt.physical_batch_size", 4))
        labeled_per_batch = args.labeled_per_batch or int(get_nested(ramt_config, "ramt.labeled_per_batch", 1))
        unlabeled_per_batch = args.unlabeled_per_batch or int(get_nested(ramt_config, "ramt.unlabeled_per_batch", 3))
        accumulation_steps = args.accumulation_steps or int(
            get_nested(ramt_config, "training.accumulation_steps", get_nested(baseline_config, "training.accumulation_steps", 4))
        )
        num_workers = int(
            get_nested(ramt_config, "data.num_workers", get_nested(baseline_config, "training.num_workers", 0))
        )
        splits_path = get_nested(ramt_config, "data.splits_dir", get_nested(baseline_config, "data.splits_dir"))
        splits_dir = resolve_project_path(splits_path, PROJECT_ROOT)

        train_loader = create_ramt_dataloader(
            split_csv=splits_dir / "train.csv",
            tokenizer=tokenizer,
            image_size=image_size,
            batch_size=batch_size,
            labeled_fraction=float(get_nested(ramt_config, "ramt.labeled_fraction", 0.25)),
            labeled_per_batch=labeled_per_batch,
            unlabeled_per_batch=unlabeled_per_batch,
            seed=seed,
            num_workers=num_workers,
            project_root=PROJECT_ROOT,
            max_length=max_length,
            split="train",
        )
        val_loader = create_ramt_dataloader(
            split_csv=splits_dir / "val.csv",
            tokenizer=tokenizer,
            image_size=image_size,
            batch_size=batch_size,
            labeled_fraction=float(get_nested(ramt_config, "ramt.labeled_fraction", 0.25)),
            seed=seed,
            num_workers=num_workers,
            project_root=PROJECT_ROOT,
            max_length=max_length,
            split="val",
        )

        pretrained = resolve_bool_arg(args.pretrained, bool(get_nested(baseline_config, "model.pretrained", True)))
        graph_path = args.graph_tensor or Path(
            get_nested(ramt_config, "data.graph_tensor", "data/processed/disease_graph.pt")
        )
        model = create_ghfe_model(
            vocab_size=tokenizer.vocab_size,
            pad_id=tokenizer.pad_id,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            graph_tensor_path=resolve_project_path(graph_path, PROJECT_ROOT),
            pretrained=pretrained,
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
            max_length=max_length,
        )
        student = create_student(model)
        teacher = create_teacher_from_student(student)
        device = get_device(str(get_nested(ramt_config, "device", "auto")))
        trainer_config = RAMTTrainerConfig(
            epochs=args.epochs or int(get_nested(ramt_config, "training.epochs", get_nested(baseline_config, "training.epochs", 10))),
            accumulation_steps=accumulation_steps,
            lr_decoder=float(get_nested(ramt_config, "training.lr_decoder", get_nested(baseline_config, "training.lr_decoder", 1e-4))),
            lr_encoder=float(get_nested(ramt_config, "training.lr_encoder", get_nested(baseline_config, "training.lr_encoder", 1e-5))),
            grad_clip_norm=float(get_nested(ramt_config, "training.grad_clip_norm", get_nested(baseline_config, "training.grad_clip_norm", 1.0))),
            ema_alpha=float(get_nested(ramt_config, "ramt.ema_alpha", 0.99)),
            beta=args.beta if args.beta is not None else float(get_nested(ramt_config, "consistency.beta", 0.2)),
            rampup_epochs=int(get_nested(ramt_config, "consistency.rampup_epochs", 5)),
            report_weight=float(get_nested(ramt_config, "consistency.report_weight", 1.0)),
            report_temperature=float(get_nested(ramt_config, "consistency.report_temperature", 1.0)),
            feature_weight=float(get_nested(ramt_config, "consistency.feature_weight", 1.0)),
            feature_mode=args.feature_mode or str(get_nested(ramt_config, "consistency.feature_mode", "mse")),
            checkpoint_dir=resolve_project_path(get_nested(ramt_config, "output.checkpoint_dir", "checkpoints/ramt"), PROJECT_ROOT),
            tensorboard_dir=resolve_project_path(get_nested(ramt_config, "output.tensorboard_dir", "runs/ramt"), PROJECT_ROOT),
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches,
        )
        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info(
            "RAMT batch: %d (%d labeled + %d unlabeled) | accumulation: %d",
            batch_size,
            labeled_per_batch,
            unlabeled_per_batch,
            accumulation_steps,
        )
        logger.info(
            "EMA alpha: %.4f | beta: %.4f | ramp-up epochs: %d | feature mode: %s",
            trainer_config.ema_alpha,
            trainer_config.beta,
            trainer_config.rampup_epochs,
            trainer_config.feature_mode,
        )
        trainer = RAMTTrainer(
            student=student,
            teacher=teacher,
            train_loader=train_loader,
            val_loader=val_loader,
            tokenizer=tokenizer,
            device=device,
            config=trainer_config,
            raw_config={"baseline": baseline_config, "ghfe": ghfe_config, "ramt": ramt_config},
        )
        if args.resume is not None:
            trainer.load_checkpoint(resolve_project_path(args.resume, PROJECT_ROOT))
        metrics = trainer.train()
        history_paths = write_training_history(
            trainer.history,
            resolve_project_path(args.metrics_dir, PROJECT_ROOT),
        )
        visualization_paths: list[Path] = []
        if not args.no_visualizations:
            try:
                visualization_paths = generate_training_visualizations(
                    trainer.history,
                    resolve_project_path(args.visualization_dir, PROJECT_ROOT),
                )
            except Exception as exc:
                logger.warning("Training completed, but visualization generation failed: %s", exc)
        print(f"device: {device.type}")
        for name in ("total", "Ls", "Lr", "Li", "lambda", "beta", "val_loss"):
            print(f"{name}: {metrics[name]:.6f}")
        print(f"optimizer_steps: {trainer.optimizer_steps}")
        print(f"ema_steps: {trainer.ema_steps}")
        print(f"last_checkpoint: {trainer_config.checkpoint_dir / 'last.pt'}")
        print(f"best_checkpoint: {trainer_config.checkpoint_dir / 'best.pt'}")
        print(f"training_history_csv: {history_paths[0]}")
        print(f"training_history_json: {history_paths[1]}")
        for path in visualization_paths:
            print(f"training_visualization: {path}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
