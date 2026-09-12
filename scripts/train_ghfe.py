from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "checkpoints" / "torch_cache"))

from src.datasets.iu_xray import create_iu_xray_dataloader
from src.models.baseline import create_baseline_model
from src.models.ghfe.ghfe import create_ghfe_model
from src.preprocessing.tokenizer import WordTokenizer
from src.training.baseline_trainer import BaselineTrainer, BaselineTrainerConfig
from src.utils.config import get_nested, load_yaml_config, resolve_project_path
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GHFE IU X-Ray report generator.")
    parser.add_argument("--config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--graph-tensor", type=Path, default=Path("data/processed/disease_graph.pt"))
    parser.add_argument("--model-type", choices=["baseline", "ghfe"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--accumulation-steps", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--generation-max-length", type=int, default=24)
    parser.add_argument("--pretrained", choices=["config", "true", "false"], default="config")
    return parser.parse_args()


def resolve_bool_arg(value: str, default: bool) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    return default


def main() -> int:
    args = parse_args()
    logger = get_logger("train_ghfe")
    try:
        ghfe_config = load_yaml_config(resolve_project_path(args.config, PROJECT_ROOT), schema="ghfe")
        baseline_config = load_yaml_config(resolve_project_path(args.baseline_config, PROJECT_ROOT), schema="baseline")
        seed = int(get_nested(ghfe_config, "seed", get_nested(baseline_config, "seed", 42)))
        set_seed(seed)
        tokenizer = WordTokenizer.load_json(PROJECT_ROOT / get_nested(baseline_config, "data.vocab_json"))
        image_size = int(get_nested(baseline_config, "image.size", 224))
        max_length = int(get_nested(baseline_config, "decoder.max_length", 80))
        batch_size = args.batch_size or int(get_nested(baseline_config, "training.batch_size", 4))
        accumulation_steps = args.accumulation_steps or int(get_nested(baseline_config, "training.accumulation_steps", 4))
        num_workers = int(get_nested(baseline_config, "training.num_workers", 0))
        model_type = args.model_type or ("ghfe" if bool(get_nested(ghfe_config, "ghfe.enabled", True)) else "baseline")

        train_loader = create_iu_xray_dataloader(
            split_csv=PROJECT_ROOT / get_nested(baseline_config, "data.splits_dir") / "train.csv",
            tokenizer=tokenizer,
            image_size=image_size,
            split="train",
            batch_size=batch_size,
            num_workers=num_workers,
            project_root=PROJECT_ROOT,
            max_length=max_length,
        )
        val_loader = create_iu_xray_dataloader(
            split_csv=PROJECT_ROOT / get_nested(baseline_config, "data.splits_dir") / "val.csv",
            tokenizer=tokenizer,
            image_size=image_size,
            split="val",
            batch_size=batch_size,
            num_workers=num_workers,
            project_root=PROJECT_ROOT,
            max_length=max_length,
            shuffle=False,
        )

        pretrained = resolve_bool_arg(args.pretrained, bool(get_nested(baseline_config, "model.pretrained", True)))
        common_model_kwargs = dict(
            vocab_size=tokenizer.vocab_size,
            pad_id=tokenizer.pad_id,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            pretrained=pretrained,
            freeze_encoder=bool(get_nested(baseline_config, "model.freeze_encoder", True)),
            d_model=int(get_nested(baseline_config, "decoder.d_model", 256)),
            nhead=int(get_nested(baseline_config, "decoder.nhead", 4)),
            num_layers=int(get_nested(baseline_config, "decoder.num_layers", 2)),
            dim_feedforward=int(get_nested(baseline_config, "decoder.dim_feedforward", 512)),
            dropout=float(get_nested(baseline_config, "decoder.dropout", 0.1)),
            max_length=max_length,
        )
        if model_type == "ghfe":
            model = create_ghfe_model(
                graph_tensor_path=resolve_project_path(args.graph_tensor, PROJECT_ROOT),
                projection_dim=int(get_nested(ghfe_config, "ghfe.projection_dim", 256)),
                semantic_top_k=int(get_nested(ghfe_config, "ghfe.semantic.top_k", 3)),
                graph_hidden_dim=int(get_nested(ghfe_config, "ghfe.graph.hidden_dim", 128)),
                use_visual=True,
                use_semantic=bool(get_nested(ghfe_config, "ghfe.semantic.enabled", True)),
                use_graph=bool(get_nested(ghfe_config, "ghfe.graph.enabled", True)),
                **common_model_kwargs,
            )
            artifact_name = "ghfe"
        else:
            model = create_baseline_model(**common_model_kwargs)
            artifact_name = "baseline_from_ghfe_script"

        device = get_device(str(get_nested(baseline_config, "device", "auto")))
        trainer_config = BaselineTrainerConfig(
            epochs=args.epochs or int(get_nested(baseline_config, "training.epochs", 10)),
            accumulation_steps=accumulation_steps,
            lr_decoder=float(get_nested(baseline_config, "training.lr_decoder", 1e-4)),
            lr_encoder=float(get_nested(baseline_config, "training.lr_encoder", 1e-5)),
            grad_clip_norm=float(get_nested(baseline_config, "training.grad_clip_norm", 1.0)),
            checkpoint_dir=PROJECT_ROOT / "checkpoints" / artifact_name,
            generated_reports_dir=PROJECT_ROOT / "outputs" / "generated_reports",
            tensorboard_dir=PROJECT_ROOT / "runs" / artifact_name,
            max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches,
            generation_max_length=args.generation_max_length,
            generated_report_prefix=artifact_name,
        )
        raw_config = {"baseline": baseline_config, "ghfe": ghfe_config, "model_type": model_type}
        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Model type: %s", model_type)
        logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))
        logger.info("Batch size: %d | Accumulation steps: %d", batch_size, accumulation_steps)

        trainer = BaselineTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            tokenizer=tokenizer,
            device=device,
            config=trainer_config,
            raw_config=raw_config,
        )
        metrics = trainer.train()
        logger.info("Training complete | train_loss=%.6f | val_loss=%.6f", metrics["train_loss"], metrics["val_loss"])
        print(f"model_type: {model_type}")
        print(f"train_loss: {metrics['train_loss']:.6f}")
        print(f"val_loss: {metrics['val_loss']:.6f}")
        print(f"last_checkpoint: {trainer_config.checkpoint_dir / 'last.pt'}")
        print(f"best_checkpoint: {trainer_config.checkpoint_dir / 'best.pt'}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
