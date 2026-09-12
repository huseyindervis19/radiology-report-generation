from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "checkpoints" / "torch_cache"))

import torch

from src.datasets.iu_xray import create_iu_xray_dataloader
from src.models.ghfe.ghfe import create_ghfe_model
from src.models.ramt.ema import update_teacher_ema
from src.models.ramt.student import RAMTStudent
from src.models.ramt.teacher import create_teacher_from_student
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test RAMT Mean Teacher + EMA setup.")
    parser.add_argument("--config", type=Path, default=Path("configs/ramt_m2.yaml"))
    parser.add_argument("--ghfe-config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/val.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--graph-tensor", type=Path, default=Path("data/processed/disease_graph.pt"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--pretrained", choices=["config", "true", "false"], default="false")
    return parser.parse_args()


def resolve_bool_arg(value: str, default: bool) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    return default


def max_parameter_diff(left: torch.nn.Module, right: torch.nn.Module) -> float:
    max_diff = 0.0
    for left_param, right_param in zip(left.parameters(), right.parameters()):
        diff = (left_param.detach() - right_param.detach()).abs().max().item()
        max_diff = max(max_diff, diff)
    return max_diff


def first_trainable_parameter(module: torch.nn.Module) -> torch.nn.Parameter:
    for param in module.parameters():
        if param.requires_grad:
            return param
    raise RuntimeError("Student has no trainable parameters.")


def main() -> int:
    args = parse_args()
    logger = get_logger("smoke_test_mean_teacher")
    try:
        ramt_config = load_yaml_config(args.config, schema="ramt")
        ghfe_config = load_yaml_config(args.ghfe_config, schema="ghfe")
        baseline_config = load_yaml_config(args.baseline_config, schema="baseline")
        set_seed(int(get_nested(ramt_config, "seed", 42)))
        tokenizer = WordTokenizer.load_json(args.vocab_json)
        max_length = int(get_nested(baseline_config, "decoder.max_length", 80))
        dataloader = create_iu_xray_dataloader(
            split_csv=args.split_csv,
            tokenizer=tokenizer,
            image_size=args.image_size,
            split="val",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            project_root=PROJECT_ROOT,
            max_length=max_length,
            shuffle=False,
        )
        device = get_device(str(get_nested(baseline_config, "device", "auto")))
        pretrained = resolve_bool_arg(args.pretrained, bool(get_nested(baseline_config, "model.pretrained", True)))
        base_model = create_ghfe_model(
            vocab_size=tokenizer.vocab_size,
            pad_id=tokenizer.pad_id,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            graph_tensor_path=args.graph_tensor,
            pretrained=pretrained,
            freeze_encoder=bool(get_nested(baseline_config, "model.freeze_encoder", True)),
            projection_dim=int(get_nested(ghfe_config, "ghfe.projection_dim", 256)),
            semantic_top_k=int(get_nested(ghfe_config, "ghfe.semantic.top_k", 3)),
            graph_hidden_dim=int(get_nested(ghfe_config, "ghfe.graph.hidden_dim", 128)),
            d_model=int(get_nested(baseline_config, "decoder.d_model", 256)),
            nhead=int(get_nested(baseline_config, "decoder.nhead", 4)),
            num_layers=int(get_nested(baseline_config, "decoder.num_layers", 2)),
            dim_feedforward=int(get_nested(baseline_config, "decoder.dim_feedforward", 512)),
            dropout=float(get_nested(baseline_config, "decoder.dropout", 0.1)),
            max_length=max_length,
        )
        student = RAMTStudent(base_model).to(device)
        teacher = create_teacher_from_student(student).to(device)
        teacher.freeze()

        batch = next(iter(dataloader))
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        with torch.no_grad():
            teacher_logits = teacher(images=images, input_ids=input_ids)
        initial_diff = max_parameter_diff(student, teacher)

        with torch.no_grad():
            first_trainable_parameter(student).add_(0.1)
        diff_before_ema = max_parameter_diff(student, teacher)
        alpha = float(get_nested(ramt_config, "ramt.ema_alpha", 0.99))
        update_teacher_ema(student=student, teacher=teacher, alpha=alpha)
        diff_after_ema = max_parameter_diff(student, teacher)

        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Teacher logits shape: %s", tuple(teacher_logits.shape))
        logger.info("Initial max parameter diff: %.8f", initial_diff)
        logger.info("Diff before EMA: %.8f | after EMA: %.8f | alpha: %.4f", diff_before_ema, diff_after_ema, alpha)
        logger.info("Teacher trainable parameters: %d", sum(param.requires_grad for param in teacher.parameters()))
        print(f"Device: {device.type}")
        print(f"Teacher logits shape: {tuple(teacher_logits.shape)}")
        print(f"Initial max parameter diff: {initial_diff:.8f}")
        print(f"Diff before EMA: {diff_before_ema:.8f}")
        print(f"Diff after EMA: {diff_after_ema:.8f}")
        print(f"EMA alpha: {alpha:.4f}")
        print(f"Teacher trainable parameters: {sum(param.requires_grad for param in teacher.parameters())}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
