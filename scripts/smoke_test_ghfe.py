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
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger


VARIANTS = {
    "v": {"use_visual": True, "use_graph": False, "use_semantic": False},
    "v_se": {"use_visual": True, "use_graph": False, "use_semantic": True},
    "v_ge": {"use_visual": True, "use_graph": True, "use_semantic": False},
    "v_ge_se": {"use_visual": True, "use_graph": True, "use_semantic": True},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test GHFE report generator variants.")
    parser.add_argument("--config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/val.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--graph-tensor", type=Path, default=Path("data/processed/disease_graph.pt"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--generation-max-length", type=int, default=8)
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
    logger = get_logger("smoke_test_ghfe")
    try:
        baseline_config = load_yaml_config(args.baseline_config, schema="baseline")
        ghfe_config = load_yaml_config(args.config, schema="ghfe")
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
        batch = next(iter(dataloader))
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)

        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Input image shape: %s", tuple(images.shape))
        logger.info("Input token shape: %s", tuple(input_ids.shape))

        for name, flags in VARIANTS.items():
            model = create_ghfe_model(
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
                **flags,
            ).to(device)
            model.eval()
            with torch.no_grad():
                features = model.extract_features(images)
                logits = model(images=images, input_ids=input_ids)
                generated = model.generate(images=images, max_length=args.generation_max_length)
            logger.info("%s | Vhybrid shape: %s | logits shape: %s", name, tuple(features.vhybrid.shape), tuple(logits.shape))
            print(f"{name}: Vhybrid={tuple(features.vhybrid.shape)} logits={tuple(logits.shape)} generated={tuple(generated.shape)}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
