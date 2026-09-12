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
from src.models.ghfe.graph_embedding import create_graph_embedding
from src.models.visual_encoder import create_visual_encoder
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test GHFE Graph Embedding branch on IU X-Ray visual features.")
    parser.add_argument("--config", type=Path, default=Path("configs/ghfe_m2.yaml"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/val.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/processed/vocab.json"))
    parser.add_argument("--graph-tensor", type=Path, default=Path("data/processed/disease_graph.pt"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = get_logger("smoke_test_graph_embedding")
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
        graph_embedding = create_graph_embedding(
            graph_tensor_path=args.graph_tensor,
            visual_dim=1024,
            node_feature_dim=int(get_nested(ghfe_config, "ghfe.graph.hidden_dim", 128)),
            hidden_dim=int(get_nested(ghfe_config, "ghfe.graph.hidden_dim", 128)),
            dropout=float(get_nested(baseline_config, "decoder.dropout", 0.1)),
        ).to(device)
        encoder.eval()
        graph_embedding.eval()

        batch = next(iter(dataloader))
        images = batch["image"].to(device)
        with torch.no_grad():
            vf = encoder(images)
            output = graph_embedding(vf)

        logger.info("Device diagnostics: %s", get_device_diagnostics())
        logger.info("Device: %s", device.type)
        logger.info("Input image shape: %s", tuple(images.shape))
        logger.info("Vf shape: %s", tuple(vf.shape))
        logger.info("Vg shape: %s", tuple(output.vg.shape))
        logger.info("Graph node features shape: %s", tuple(output.graph_node_features.shape))
        logger.info("Attention weights shape: %s", tuple(output.attention_weights.shape))
        logger.info("Graph nodes: %s", output.node_names)
        print(f"Device: {device.type}")
        print(f"Vf shape: {tuple(vf.shape)}")
        print(f"Vg shape: {tuple(output.vg.shape)}")
        print(f"Graph node features shape: {tuple(output.graph_node_features.shape)}")
        print(f"Attention weights shape: {tuple(output.attention_weights.shape)}")
        print(f"Graph node count: {len(output.node_names)}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
