import csv
from pathlib import Path

import torch

from scripts.build_disease_graph import build_and_save_graph, build_cooccurrence_graph, extract_observation_mentions
from src.metrics.clinical import CHEXPERT_OBSERVATIONS


def test_extract_observation_mentions_uses_medical_terms():
    mentions = extract_observation_mentions("There is cardiomegaly with pleural effusion and no pneumothorax.")

    assert "Cardiomegaly" in mentions
    assert "Pleural Effusion" in mentions
    assert "Pneumothorax" in mentions


def test_build_cooccurrence_graph_counts_train_rows_only():
    rows = [
        {"processed_target_report": "cardiomegaly with pleural effusion."},
        {"processed_target_report": "pleural effusion and pneumothorax."},
        {"processed_target_report": "no acute cardiopulmonary abnormality."},
    ]

    graph, node_counts, adjacency = build_cooccurrence_graph(rows, edge_threshold=0.0)

    assert graph.number_of_nodes() == len(CHEXPERT_OBSERVATIONS)
    assert node_counts["Cardiomegaly"] == 1
    assert node_counts["Pleural Effusion"] == 2
    assert graph.has_edge("Cardiomegaly", "Pleural Effusion")
    assert adjacency.shape == (14, 14)
    assert torch.allclose(adjacency, adjacency.T)


def write_train_csv(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["study_id", "processed_target_report"])
        writer.writeheader()
        writer.writerow({"study_id": "S1", "processed_target_report": "cardiomegaly and pleural effusion."})
        writer.writerow({"study_id": "S2", "processed_target_report": "pleural effusion and pneumothorax."})


def test_build_and_save_graph_outputs_files(tmp_path: Path):
    train_csv = tmp_path / "train.csv"
    graphml_path = tmp_path / "disease_graph.graphml"
    tensor_path = tmp_path / "disease_graph.pt"
    png_path = tmp_path / "disease_graph.png"
    write_train_csv(train_csv)

    graph = build_and_save_graph(
        train_csv=train_csv,
        graphml_path=graphml_path,
        tensor_path=tensor_path,
        png_path=png_path,
        edge_threshold=0.0,
        config={"seed": 42},
    )
    payload = torch.load(tensor_path, map_location="cpu")

    assert graph.number_of_nodes() == 14
    assert graphml_path.exists()
    assert tensor_path.exists()
    assert png_path.exists()
    assert payload["adjacency"].shape == (14, 14)
    assert payload["node_names"] == CHEXPERT_OBSERVATIONS
