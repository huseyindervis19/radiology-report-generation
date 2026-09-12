from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.report import preprocess_report
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import get_nested, load_yaml_config, resolve_project_path
from src.utils.logger import get_logger


DEFAULT_INPUT_CSV = Path("data/processed/reports.csv")
DEFAULT_SPLITS_DIR = Path("data/splits")
DEFAULT_VOCAB_JSON = Path("data/processed/vocab.json")
DEFAULT_CONFIG = Path("configs/baseline_m2.yaml")


def read_seed_from_config(config_path: Path, default: int = 42) -> int:
    if not config_path.exists():
        return default
    config = load_yaml_config(config_path, schema="baseline")
    return int(get_nested(config, "seed", default))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def add_preprocessed_columns(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    processed_rows = []
    for row in rows:
        processed = dict(row)
        processed["processed_findings"] = preprocess_report(row.get("findings", ""))
        processed["processed_impression"] = preprocess_report(row.get("impression", ""))
        processed["processed_target_report"] = preprocess_report(row.get("target_report", ""))
        processed_rows.append(processed)
    return [row for row in processed_rows if row["processed_target_report"]]


def split_by_study(
    rows: list[dict[str, str]],
    seed: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    study_ids = sorted({row["study_id"] for row in rows})
    rng = random.Random(seed)
    rng.shuffle(study_ids)

    train_count = int(len(study_ids) * train_ratio)
    val_count = int(len(study_ids) * val_ratio)
    train_ids = set(study_ids[:train_count])
    val_ids = set(study_ids[train_count : train_count + val_count])
    test_ids = set(study_ids[train_count + val_count :])

    train_rows = [row for row in rows if row["study_id"] in train_ids]
    val_rows = [row for row in rows if row["study_id"] in val_ids]
    test_rows = [row for row in rows if row["study_id"] in test_ids]
    return train_rows, val_rows, test_rows


def assert_no_study_overlap(*splits: list[dict[str, str]]) -> None:
    study_sets = [{row["study_id"] for row in split} for split in splits]
    names = ["train", "val", "test"]
    for left_idx in range(len(study_sets)):
        for right_idx in range(left_idx + 1, len(study_sets)):
            overlap = study_sets[left_idx] & study_sets[right_idx]
            if overlap:
                raise RuntimeError(
                    f"Study overlap between {names[left_idx]} and {names[right_idx]}: {sorted(overlap)[:5]}"
                )


def create_splits(
    input_csv: Path,
    splits_dir: Path,
    vocab_json: Path,
    seed: int,
    max_length: int,
    min_freq: int,
    max_vocab_size: int | None,
) -> WordTokenizer:
    logger = get_logger("create_splits")
    rows = add_preprocessed_columns(read_csv(input_csv))
    if not rows:
        raise RuntimeError(f"No usable rows found in {input_csv}")

    train_rows, val_rows, test_rows = split_by_study(rows, seed=seed)
    assert_no_study_overlap(train_rows, val_rows, test_rows)

    fieldnames = list(rows[0].keys())
    write_csv(splits_dir / "train.csv", train_rows, fieldnames)
    write_csv(splits_dir / "val.csv", val_rows, fieldnames)
    write_csv(splits_dir / "test.csv", test_rows, fieldnames)

    tokenizer = WordTokenizer.build(
        (row["processed_target_report"] for row in train_rows),
        min_freq=min_freq,
        max_vocab_size=max_vocab_size,
        max_length=max_length,
    )
    tokenizer.save_json(vocab_json)

    train_ids = {row["study_id"] for row in train_rows}
    val_ids = {row["study_id"] for row in val_rows}
    test_ids = {row["study_id"] for row in test_rows}
    logger.info("Seed: %d", seed)
    logger.info("Rows total/train/val/test: %d/%d/%d/%d", len(rows), len(train_rows), len(val_rows), len(test_rows))
    logger.info("Study total/train/val/test: %d/%d/%d/%d", len(train_ids | val_ids | test_ids), len(train_ids), len(val_ids), len(test_ids))
    logger.info("train/val overlap: %d", len(train_ids & val_ids))
    logger.info("train/test overlap: %d", len(train_ids & test_ids))
    logger.info("val/test overlap: %d", len(val_ids & test_ids))
    logger.info("Vocab size: %d", tokenizer.vocab_size)
    logger.info(
        "Special token ids: %s",
        {token: tokenizer.token_to_id[token] for token in ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]},
    )
    if train_rows:
        sample_text = train_rows[0]["processed_target_report"]
        sample_ids = tokenizer.encode(sample_text, max_length=max_length)
        logger.info("Sample processed report: %s", sample_text[:240])
        logger.info("Sample token ids: %s", sample_ids[:24])
        logger.info("Sample decoded text: %s", tokenizer.decode(sample_ids)[:240])

    return tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create IU X-Ray study-level splits and train-only word vocabulary.")
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--vocab-json", type=Path, default=DEFAULT_VOCAB_JSON)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=80)
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--max-vocab-size", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = resolve_project_path(args.config, PROJECT_ROOT)
    seed = args.seed if args.seed is not None else read_seed_from_config(config_path)
    try:
        create_splits(
            input_csv=resolve_project_path(args.input_csv, PROJECT_ROOT),
            splits_dir=resolve_project_path(args.splits_dir, PROJECT_ROOT),
            vocab_json=resolve_project_path(args.vocab_json, PROJECT_ROOT),
            seed=seed,
            max_length=args.max_length,
            min_freq=args.min_freq,
            max_vocab_size=args.max_vocab_size,
        )
    except Exception as exc:
        logger = get_logger("create_splits")
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
