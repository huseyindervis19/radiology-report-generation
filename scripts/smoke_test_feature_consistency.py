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

from src.datasets.ramt_semi_supervised import create_ramt_dataloader
from src.losses.feature_consistency import FeatureConsistencyLoss
from src.models.ghfe.ghfe import create_ghfe_model
from src.models.ramt.student import RAMTStudent
from src.models.ramt.teacher import create_teacher_from_student
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test RAMT feature consistency loss Li.")
    parser.add_argument("--config", type=Path, default=Path("configs/ramt_m2.yaml"))
    parser.add_argument("--ghfe-config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/train.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--graph-tensor", type=Path, default=Path("data/processed/disease_graph.pt"))
    parser.add_argument("--mode", choices=["mse", "correlation"], default=None)
    parser.add_argument("--pretrained", choices=["config", "true", "false"], default="false")
    return parser.parse_args()


def resolve_bool_arg(value: str, default: bool) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    return default


def grad_norm(module: torch.nn.Module) -> float:
    total = 0.0
    for param in module.parameters():
        if param.grad is not None:
            total += float(param.grad.detach().norm().cpu())
    return total


def main() -> int:
    args = parse_args()
    logger = get_logger("smoke_test_feature_consistency")
    try:
        ramt_config = load_yaml_config(args.config, schema="ramt")
        ghfe_config = load_yaml_config(args.ghfe_config, schema="ghfe")
        baseline_config = load_yaml_config(args.baseline_config, schema="baseline")
        seed = int(get_nested(ramt_config, "seed", 42))
        set_seed(seed)
        tokenizer = WordTokenizer.load_json(args.vocab_json)
        max_length = int(get_nested(baseline_config, "decoder.max_length", 80))
        dataloader = create_ramt_dataloader(
            split_csv=args.split_csv,
            tokenizer=tokenizer,
            image_size=int(get_nested(baseline_config, "image.size", 224)),
            batch_size=int(get_nested(ramt_config, "ramt.physical_batch_size", 4)),
            labeled_fraction=float(get_nested(ramt_config, "ramt.labeled_fraction", 0.25)),
            labeled_per_batch=int(get_nested(ramt_config, "ramt.labeled_per_batch", 1)),
            unlabeled_per_batch=int(get_nested(ramt_config, "ramt.unlabeled_per_batch", 3)),
            seed=seed,
            num_workers=int(get_nested(baseline_config, "training.num_workers", 0)),
            project_root=PROJECT_ROOT,
            max_length=max_length,
            split="train",
        )
        device = get_device(str(get_nested(ramt_config, "device", get_nested(baseline_config, "device", "auto"))))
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
        batch = next(iter(dataloader))
        student_images = batch["student_image"].to(device)
        teacher_images = batch["teacher_image"].to(device)
        mode = args.mode or str(get_nested(ramt_config, "consistency.feature_mode", "mse"))

        student.train()
        teacher.eval()
        student_features = student.extract_features(student_images).vhybrid
        with torch.no_grad():
            teacher_features = teacher.extract_features(teacher_images).vhybrid
        criterion = FeatureConsistencyLoss(
            mode=mode,
            weight=float(get_nested(ramt_config, "consistency.feature_weight", 1.0)),
        )
        loss = criterion(student_features, teacher_features)
        loss.backward()
        student_grad_norm = grad_norm(student)
        teacher_grad_norm = grad_norm(teacher)

        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Mode: %s", mode)
        logger.info("Student feature shape: %s", tuple(student_features.shape))
        logger.info("Teacher feature shape: %s", tuple(teacher_features.shape))
        logger.info("Li: %.8f", float(loss.detach().cpu()))
        logger.info("Student grad norm: %.8f | Teacher grad norm: %.8f", student_grad_norm, teacher_grad_norm)
        print(f"Device: {device.type}")
        print(f"Mode: {mode}")
        print(f"Student feature shape: {tuple(student_features.shape)}")
        print(f"Teacher feature shape: {tuple(teacher_features.shape)}")
        print(f"Li: {float(loss.detach().cpu()):.8f}")
        print(f"Student grad norm: {student_grad_norm:.8f}")
        print(f"Teacher grad norm: {teacher_grad_norm:.8f}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
