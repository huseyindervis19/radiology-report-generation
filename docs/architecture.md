# RAMT Architecture

## Scope

The repository implements an IU X-Ray medical report generation pipeline through
FAZ 23. It contains a DenseNet121 + Transformer baseline, GHFE visual/semantic/
graph fusion, RAMT student/EMA-teacher training, and a MIMIC-CXR adapter.

## Data Flow

1. `scripts/download_iu_xray.py` downloads the OpenI archives.
2. `scripts/prepare_iu_xray.py` parses XML reports into
   `data/processed/reports.csv`.
3. `scripts/create_splits.py` creates study-level train/val/test CSV files and a
   train-only vocabulary.
4. `src/datasets/iu_xray.py` loads deterministic validation/test samples and
   augmented training samples.
5. `src/datasets/ramt_semi_supervised.py` creates seeded labeled/unlabeled RAMT
   batches with independent student and teacher image views.

Dataset archives, processed data, checkpoints, logs, and generated outputs are
ignored by Git. A fresh clone therefore requires the data preparation steps.

## Model Layers

- **Baseline:** DenseNet121 spatial features feed a Transformer report decoder.
- **Semantic branch:** CheXpert-style observation prototypes produce a semantic
  feature map with the visual spatial shape.
- **Graph branch:** A train-split disease co-occurrence graph is encoded without
  a PyTorch Geometric dependency.
- **GHFE:** Visual, semantic, and graph maps are projected and fused into
  `Vhybrid` for the decoder.
- **RAMT:** A trainable student and frozen teacher share the GHFE architecture.
  The teacher is updated by EMA immediately after each optimizer step.

RAMT uses `L = Ls + lambda * (Lr + beta * Li)`. Supervised loss `Ls` uses only
labeled samples; report and feature consistency use the complete mixed batch.

## Configuration

The canonical configs are:

- `configs/baseline_m2.yaml`
- `configs/ghfe_m2.yaml`
- `configs/ramt_m2.yaml`

`src/utils/config_validation.py` validates required types, numeric ranges,
decoder dimensions, RAMT batch composition, and evaluation modes before the main
training and evaluation entry points construct models. CLI paths are resolved
relative to the repository root unless an absolute path is supplied.

## Checkpoints

Baseline/GHFE checkpoints store the model, optimizer, epoch, metrics, config, and
tokenizer metadata. RAMT checkpoints additionally store separate student and
teacher state dictionaries plus optimizer and EMA step counters.

`scripts/train_ramt.py --resume CHECKPOINT --epochs N` treats `N` as the target
total epoch count. Resume restores both networks, optimizer state, best validation
loss, and counters, then starts at `checkpoint_epoch + 1`.

## Device Portability

`src/utils/device.py` supports explicit `cpu`, `mps`, and `cuda`, with `auto`
selecting CUDA, then MPS, then CPU. Checkpoints load with the selected map
location. CPU is the deterministic CI/test reference. MPS and CUDA floating-point
results can differ slightly because backend kernels differ.

For local Apple Silicon training, the default config freezes DenseNet121, uses
`num_workers: 0`, and relies on gradient accumulation. If MPS memory is exhausted,
reduce physical batch size and image/model dimensions before increasing the
effective batch with accumulation.

## MIMIC-CXR Adapter

`src/datasets/mimic_cxr.py` joins the official MIMIC-CXR-JPG split and metadata
files, audits subject/study isolation, parses report sections, selects one frontal
image per study when available, and writes the normalized CSV contract consumed by
the existing model and RAMT loaders. The source `validate` split is written as
`val.csv`; its original value remains in `official_split`.

Reports and JPG files may use separate roots. Both follow the PhysioNet
`files/pXX/pSUBJECT/` hierarchy. Dataset access, report parsing, path construction,
and view selection remain outside model modules. `configs/ramt_cuda.yaml` changes
device, data paths, batch budget, workers, and output paths without changing model
code. Full MIMIC training is not a local M2 workflow.
