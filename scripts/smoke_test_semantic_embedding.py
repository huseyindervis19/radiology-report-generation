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
from src.models.ghfe.semantic_embedding import create_semantic_embedding
from src.models.visual_encoder import create_visual_encoder
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test GHFE Semantic Embedding branch on IU X-Ray visual features.")
    parser.add_argument("--config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/val.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--top-k", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("smoke_test_semantic_embedding")
    try:
        baseline_config = load_yaml_config(args.baseline_config, schema="baseline")
        ghfe_config = load_yaml_config(args.config, schema="ghfe")
        tokenizer = WordTokenizer.load_json(args.vocab_json)
        dataloader = create_iu_xray_dataloader(
            split_csv=args.split_csv,
            tokenizer=tokenizer,
            image_size=args.image_size,
            split="val",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            project_root=PROJECT_ROOT,
            max_length=int(get_nested(baseline_config, "decoder.max_length", 80)),
            shuffle=False,
        )
        device = get_device(str(get_nested(baseline_config, "device", "auto")))
        encoder = create_visual_encoder(
            pretrained=bool(get_nested(baseline_config, "model.pretrained", True)),
            freeze_encoder=True,
        ).to(device)
        semantic_embedding = create_semantic_embedding(
            visual_dim=1024,
            hidden_dim=int(get_nested(ghfe_config, "ghfe.projection_dim", 256)),
            term_dim=int(get_nested(ghfe_config, "ghfe.projection_dim", 256)),
            top_k=args.top_k or int(get_nested(ghfe_config, "ghfe.semantic.top_k", 3)),
            dropout=float(get_nested(baseline_config, "decoder.dropout", 0.1)),
        ).to(device)
        encoder.eval()
        semantic_embedding.eval()

        batch = next(iter(dataloader))
        images = batch["image"].to(device)
        with torch.no_grad():
            vf = encoder(images)
            output = semantic_embedding(vf, debug=True)

        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Input image shape: %s", tuple(images.shape))
        logger.info("Vf shape: %s", tuple(vf.shape))
        logger.info("Vs shape: %s", tuple(output.vs.shape))
        logger.info("Term logits shape: %s", tuple(output.term_logits.shape))
        logger.info("Term probabilities shape: %s", tuple(output.term_probs.shape))
        logger.info("Top-K indices shape: %s", tuple(output.topk_indices.shape))
        logger.info("Top-K terms: %s", output.topk_terms)
        print(f"Device: {device.type}")
        print(f"Vf shape: {tuple(vf.shape)}")
        print(f"Vs shape: {tuple(output.vs.shape)}")
        print(f"Top-K terms: {output.topk_terms}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
