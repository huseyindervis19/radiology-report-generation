import csv
from pathlib import Path

from scripts.create_splits import create_splits
from src.preprocessing.report import preprocess_report
from src.preprocessing.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, WordTokenizer


def test_preprocess_report_preserves_medical_negation():
    text = "No pneumothorax.\x00\nThere is   no pleural effusion."
    assert preprocess_report(text) == "no pneumothorax. there is no pleural effusion."


def test_word_tokenizer_round_trip_and_max_length():
    tokenizer = WordTokenizer.build(["no pneumothorax. heart size is normal."], max_length=6)

    encoded = tokenizer.encode("no pneumothorax. heart size is normal.")
    decoded = tokenizer.decode(encoded)

    assert tokenizer.token_to_id[PAD_TOKEN] == 0
    assert tokenizer.token_to_id[BOS_TOKEN] == 1
    assert tokenizer.token_to_id[EOS_TOKEN] == 2
    assert tokenizer.token_to_id[UNK_TOKEN] == 3
    assert encoded[0] == tokenizer.bos_id
    assert encoded[-1] == tokenizer.eos_id
    assert decoded == "no pneumothorax. heart"


def write_reports_csv(path: Path) -> None:
    rows = [
        ("S1", "I1", "img1.png", "No pneumothorax.", "Normal chest.", "No pneumothorax. Normal chest."),
        ("S2", "I2", "img2.png", "Mild opacity.", "Opacity present.", "Mild opacity. Opacity present."),
        ("S3", "I3", "img3.png", "No edema.", "Clear lungs.", "No edema. Clear lungs."),
        ("S4", "I4", "img4.png", "Low volume.", "No effusion.", "Low volume. No effusion."),
        ("S5", "I5", "img5.png", "Normal heart.", "No acute disease.", "Normal heart. No acute disease."),
        ("S6", "I6", "img6.png", "No consolidation.", "Stable exam.", "No consolidation. Stable exam."),
        ("S7", "I7", "img7.png", "Clear lungs.", "No pneumonia.", "Clear lungs. No pneumonia."),
        ("S8", "I8", "img8.png", "Small effusion.", "Effusion.", "Small effusion. Effusion."),
        ("S9", "I9", "img9.png", "No fracture.", "Normal.", "No fracture. Normal."),
        ("S10", "I10", "img10.png", "Cardiomegaly.", "Enlarged heart.", "Cardiomegaly. Enlarged heart."),
    ]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["study_id", "image_id", "image_path", "findings", "impression", "target_report"])
        writer.writerows(rows)


def test_create_splits_are_study_level_and_vocab_uses_train_only(tmp_path):
    input_csv = tmp_path / "reports.csv"
    splits_dir = tmp_path / "splits"
    vocab_json = tmp_path / "vocab.json"
    write_reports_csv(input_csv)

    tokenizer = create_splits(
        input_csv=input_csv,
        splits_dir=splits_dir,
        vocab_json=vocab_json,
        seed=7,
        max_length=12,
        min_freq=1,
        max_vocab_size=None,
    )

    split_rows = {}
    for split in ("train", "val", "test"):
        with (splits_dir / f"{split}.csv").open(newline="", encoding="utf-8") as csv_file:
            split_rows[split] = list(csv.DictReader(csv_file))

    train_ids = {row["study_id"] for row in split_rows["train"]}
    val_ids = {row["study_id"] for row in split_rows["val"]}
    test_ids = {row["study_id"] for row in split_rows["test"]}

    assert len(split_rows["train"]) == 7
    assert len(split_rows["val"]) == 2
    assert len(split_rows["test"]) == 1
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert "processed_target_report" in split_rows["train"][0]
    assert vocab_json.exists()

    train_text = " ".join(row["processed_target_report"] for row in split_rows["train"])
    val_test_text = " ".join(row["processed_target_report"] for row in split_rows["val"] + split_rows["test"])
    train_only_tokens = set(train_text.replace(".", " .").lower().split())
    heldout_only_tokens = set(val_test_text.replace(".", " .").lower().split()) - train_only_tokens
    for token in heldout_only_tokens:
        assert token not in tokenizer.token_to_id
