# Experiments

## Reproducibility Contract

All comparable runs must use the same split CSV files, vocabulary, seed, image
size, generation length, checkpoint selection rule, and evaluation budget.
`set_seed` seeds Python, NumPy, PyTorch, and CUDA when available. Exact bitwise
identity is expected only on the same software/backend stack.

Record the following with every result:

- Git commit when the project is used inside a Git checkout
- Python, PyTorch, torchvision, and device versions
- Baseline, GHFE, and RAMT config snapshots
- Seed and training/evaluation batch limits
- Evaluated weights (`student` or EMA `teacher`)
- Checkpoint path and epoch

## Canonical Runs

| ID | Model | Command | Primary output |
| --- | --- | --- | --- |
| EXP-01 | Baseline | `python scripts/train_baseline.py` | `checkpoints/baseline/best.pt` |
| EXP-02 | Baseline NLG | `python scripts/evaluate.py` | `outputs/metrics/baseline_nlg.json` |
| EXP-03 | GHFE | `python scripts/train_ghfe.py` | `checkpoints/ghfe/best.pt` |
| EXP-04 | GHFE ablation | `python scripts/run_ghfe_ablation.py` | `outputs/metrics/ghfe_ablation.csv` |
| EXP-05 | RAMT | `python scripts/train_ramt.py` | `checkpoints/ramt/best.pt` |
| EXP-06 | RAMT NLG | `python scripts/evaluate_ramt.py` | `outputs/metrics/ramt_results.json` |
| EXP-07 | Beta sensitivity | `python scripts/run_beta_sensitivity.py` | `outputs/metrics/beta_sensitivity.csv` |
| EXP-08 | Qualitative | `python scripts/run_qualitative_analysis.py` | `outputs/visualizations/qualitative/manifest.json` |

For M2 smoke runs, add `--epochs 1 --max-train-batches 1
--max-val-batches 1 --pretrained false` where supported. Smoke metrics verify
execution and tensor contracts; they are not research results.

## Resume Verification

Run a one-epoch RAMT job, then continue to a total of two epochs:

```bash
python scripts/train_ramt.py --epochs 1 --max-train-batches 1 --max-val-batches 1 --pretrained false
python scripts/train_ramt.py --epochs 2 --max-train-batches 1 --max-val-batches 1 --pretrained false --resume checkpoints/ramt/last.pt
```

The second checkpoint must report `epoch: 2`; optimizer and EMA counters must
both increase. `tests/test_ramt_trainer.py` performs the same contract test with a
small CPU model.

## Clinical Metrics

The repository does not bundle an official clinical labeler. Clinical precision,
recall, and F1 remain unavailable unless externally produced compatible labels
are passed to the evaluation scripts. Lexical observation matching used for graph
construction and qualitative flags is not a substitute for clinical evaluation.

## Validation

```bash
python scripts/verify_project.py
python scripts/verify_project.py --with-model-smokes
```

The first command runs the complete pytest suite. The second also runs all model
smoke entry points and may require prepared IU X-Ray artifacts and cached model
weights.

## MIMIC-CXR Experiments

Use `prepare_mimic_cxr.py --max-studies-per-split N` for the first bounded data
check. The leakage audit JSON, prepared row counts, official split file version,
and data roots must be recorded before training. Do not compare MIMIC metrics with
IU X-Ray rows in the same model-comparison table.

`smoke_test_mimic_cxr.py` executes DataLoader, baseline forward, generation, and
NLG evaluation on a small test subset. `--synthetic` verifies only the software
contract when credentialed data is unavailable. Full runs use
`configs/ramt_cuda.yaml` on a CUDA server; no full MIMIC training result is claimed
from an M2 smoke run.
