from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "checkpoints" / "torch_cache"))

import torch
from PIL import Image

from src.datasets.mimic_cxr import (
    create_mimic_cxr_dataloader,
    prepare_mimic_cxr,
    write_prepared_splits,
)
from src.metrics.nlg import aggregate_scores, evaluate_pair
from src.models.baseline import create_baseline_model
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config, resolve_project_path
from src.utils.device import get_device, get_device_diagnostics
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MIMIC-CXR small-subset pipeline smoke test.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_m2.yaml"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/mimic_cxr/splits/test.csv"))
    parser.add_argument("--vocab-json", type=Path, default=Path("data/mimic_cxr/vocab.json"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-batches", type=int, default=1)
    parser.add_argument("--generation-max-length", type=int, default=16)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use a temporary official-schema fixture; validates code only, not model quality.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/metrics/mimic_cxr_smoke.json"),
    )
    return parser.parse_args()


def create_synthetic_subset(root: Path) -> tuple[Path, Path]:
    split_rows = []
    metadata_rows = []
    for index, split in enumerate(("train", "validate", "test"), start=1):
        subject = f"1{index}000001"
        study = f"5000000{index}"
        dicom = f"synthetic-{split}"
        split_rows.append({"dicom_id": dicom, "study_id": study, "subject_id": subject, "split": split})
        metadata_rows.append({"dicom_id": dicom, "ViewPosition": "PA"})
        image_dir = root / "jpg" / "files" / f"p{subject[:2]}" / f"p{subject}" / f"s{study}"
        image_dir.mkdir(parents=True, exist_ok=True)
        Image.new("L", (96, 96), color=96 + index * 24).save(image_dir / f"{dicom}.jpg")
        report_dir = root / "reports" / "files" / f"p{subject[:2]}" / f"p{subject}"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / f"s{study}.txt").write_text(
            "FINDINGS: No focal airspace opacity.\nIMPRESSION: No acute cardiopulmonary process.\n",
            encoding="utf-8",
        )

    def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    split_csv = root / "mimic-cxr-2.0.0-split.csv"
    metadata_csv = root / "mimic-cxr-2.0.0-metadata.csv"
    write_csv(split_csv, split_rows)
    write_csv(metadata_csv, metadata_rows)
    prepared, _ = prepare_mimic_cxr(metadata_csv, split_csv, root / "jpg", root / "reports")
    output_dir = root / "splits"
    write_prepared_splits(prepared, output_dir)
    tokenizer = WordTokenizer.build(
        (row["processed_target_report"] for row in prepared["train"]),
        max_length=32,
    )
    vocab_json = root / "vocab.json"
    tokenizer.save_json(vocab_json)
    return output_dir / "test.csv", vocab_json


def run_smoke(args: argparse.Namespace) -> dict[str, object]:
    config = load_yaml_config(resolve_project_path(args.config, PROJECT_ROOT), schema="baseline")
    seed = int(get_nested(config, "seed", 42))
    set_seed(seed)
    tokenizer = WordTokenizer.load_json(resolve_project_path(args.vocab_json, PROJECT_ROOT))
    device = get_device(str(get_nested(config, "device", "auto")))
    dataloader = create_mimic_cxr_dataloader(
        split_csv=resolve_project_path(args.split_csv, PROJECT_ROOT),
        tokenizer=tokenizer,
        image_size=int(get_nested(config, "image.size", 224)),
        split="test",
        batch_size=args.batch_size,
        num_workers=0,
        project_root=PROJECT_ROOT,
        max_length=int(get_nested(config, "decoder.max_length", 80)),
        shuffle=False,
    )
    model = create_baseline_model(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        pretrained=args.pretrained,
        freeze_encoder=True,
        d_model=int(get_nested(config, "decoder.d_model", 256)),
        nhead=int(get_nested(config, "decoder.nhead", 4)),
        num_layers=int(get_nested(config, "decoder.num_layers", 2)),
        dim_feedforward=int(get_nested(config, "decoder.dim_feedforward", 512)),
        dropout=float(get_nested(config, "decoder.dropout", 0.1)),
        max_length=int(get_nested(config, "decoder.max_length", 80)),
    ).to(device)
    model.eval()
    rows: list[dict[str, float]] = []
    forward_shape: tuple[int, ...] | None = None
    generated_shape: tuple[int, ...] | None = None
    with torch.no_grad():
        for batch_index, batch in enumerate(dataloader, start=1):
            if batch_index > args.max_batches:
                break
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            logits = model(images, input_ids)
            generated = model.generate(images, max_length=args.generation_max_length)
            forward_shape = tuple(logits.shape)
            generated_shape = tuple(generated.shape)
            for index in range(generated.shape[0]):
                prediction = tokenizer.decode(generated[index].cpu().tolist())
                rows.append(evaluate_pair(prediction, batch["raw_report"][index]))
    if not rows or forward_shape is None or generated_shape is None:
        raise RuntimeError("No MIMIC-CXR smoke batches were processed.")
    payload: dict[str, object] = {
        "device": device.type,
        "num_examples": len(rows),
        "forward_shape": list(forward_shape),
        "generated_shape": list(generated_shape),
        "metrics": aggregate_scores(rows),
        "device_diagnostics": get_device_diagnostics(),
        "data_mode": "synthetic_schema_fixture" if getattr(args, "synthetic", False) else "mimic_cxr",
    }
    output_json = resolve_project_path(args.output_json, PROJECT_ROOT)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main() -> int:
    logger = get_logger("smoke_test_mimic_cxr")
    try:
        args = parse_args()
        if args.synthetic:
            with tempfile.TemporaryDirectory(prefix="mimic_cxr_smoke_") as directory:
                args.split_csv, args.vocab_json = create_synthetic_subset(Path(directory))
                payload = run_smoke(args)
        else:
            payload = run_smoke(args)
        logger.info("MIMIC-CXR smoke: %s", payload)
        print(f"Device: {payload['device']}")
        print(f"Forward: {tuple(payload['forward_shape'])}")
        print(f"Generated: {tuple(payload['generated_shape'])}")
        print(f"Examples evaluated: {payload['num_examples']}")
    except Exception as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
