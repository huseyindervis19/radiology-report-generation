#!/usr/bin/env bash
# ==============================================================================
# Turnkey, Resume-Safe SCI/SCIE Experiment Runner (CUDA GPU / MPS / CPU)
# Runs all advisor-requested experiments (Items 2, 3, 5, 7, 8), evaluates every
# checkpoint on test + val splits, and aggregates Markdown/CSV/LaTeX tables.
#
# Usage:
#   bash scripts/run_sci_experiments.sh                   # Full 16-experiment suite (6 epochs)
#   bash scripts/run_sci_experiments.sh --only_pilot      # Only primary model (abl5_full_pathloss)
#   bash scripts/run_sci_experiments.sh --smoke_test      # ~2 min end-to-end verification
#   bash scripts/run_sci_experiments.sh --splits_dir data/splits_mimic_official --epochs 8
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Resolve Python binary cleanly (prefer .venv, fallback python3 / python)
if [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
elif [ -x "venv/bin/python" ]; then
    PYTHON_BIN="venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    PYTHON_BIN="python"
fi

# Defaults
SPLITS_DIR="data/splits_mimic_sci"
EPOCHS=6
SMOKE_TEST=0
ONLY_PILOT=0
FORCE=0
BATCH_SIZE=""
GRAD_ACCUM=""
AMP_FLAG=""
MAX_EVAL_SAMPLES=-1
EXTRA_TRAIN_FLAGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --splits_dir) SPLITS_DIR="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --batch_size) BATCH_SIZE="$2"; shift 2 ;;
        --grad_accum) GRAD_ACCUM="$2"; shift 2 ;;
        --smoke_test) SMOKE_TEST=1; shift ;;
        --only_pilot) ONLY_PILOT=1; shift ;;
        --force) FORCE=1; shift ;;
        *) echo "[!] Unknown option: $1"; exit 1 ;;
    esac
done

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_cache}"

# Auto-detect hardware and pick optimal batch_size / grad_accum / AMP
read -r HW_TYPE HW_VRAM < <($PYTHON_BIN -c "
import torch
if torch.cuda.is_available():
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print('cuda', round(vram_gb, 1))
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print('mps', 16.0)
else:
    print('cpu', 8.0)
")

if [ -z "$BATCH_SIZE" ]; then
    if [ "$HW_TYPE" = "cuda" ]; then
        AMP_FLAG="--amp"
        if $PYTHON_BIN -c "import sys; sys.exit(0 if float('$HW_VRAM') >= 22.0 else 1)"; then
            BATCH_SIZE=16; GRAD_ACCUM=1
        elif $PYTHON_BIN -c "import sys; sys.exit(0 if float('$HW_VRAM') >= 11.0 else 1)"; then
            BATCH_SIZE=8; GRAD_ACCUM=2
        else
            BATCH_SIZE=4; GRAD_ACCUM=4
        fi
    else
        BATCH_SIZE=4; GRAD_ACCUM=4
    fi
elif [ "$HW_TYPE" = "cuda" ]; then
    AMP_FLAG="--amp"
fi

if [ -z "$GRAD_ACCUM" ]; then GRAD_ACCUM=2; fi

if [ "$SMOKE_TEST" -eq 1 ]; then
    CKPT_ROOT="checkpoints_sci_smoke"
    OUT_ROOT="outputs/sci_smoke"
    EPOCHS=1
    BATCH_SIZE=2
    GRAD_ACCUM=1
    MAX_EVAL_SAMPLES=6
    EXTRA_TRAIN_FLAGS="--max_train_batches 2 --max_val_batches 2 --val_eval_samples 2"
else
    CKPT_ROOT="checkpoints_sci"
    OUT_ROOT="outputs/sci_experiments"
fi

mkdir -p "$CKPT_ROOT" "$OUT_ROOT" logs_sci

# Ensure splits exist (auto-build patient-grouped splits if missing)
if [ ! -f "$SPLITS_DIR/train.csv" ] || [ ! -f "$SPLITS_DIR/test.csv" ]; then
    echo "[*] Building portable splits in $SPLITS_DIR..."
    $PYTHON_BIN scripts/prepare_sci_splits.py --output_dir "$SPLITS_DIR"
fi

echo "=============================================================================="
echo "  SCI/SCIE EXPERIMENT SUITE"
echo "  Hardware: $HW_TYPE (${HW_VRAM} GB) | batch_size=$BATCH_SIZE | grad_accum=$GRAD_ACCUM | amp='$AMP_FLAG'"
echo "  Splits:   $SPLITS_DIR | Epochs: $EPOCHS | Output: $OUT_ROOT"
echo "=============================================================================="

run_exp() {
    local exp_name="$1"
    shift
    local exp_ckpt="$CKPT_ROOT/$exp_name"
    local teacher_ckpt="$exp_ckpt/best_teacher"
    local eval_json="$OUT_ROOT/${exp_name}_eval.json"

    if [ "$FORCE" -eq 0 ] && [ -f "$eval_json" ] && [ -d "$teacher_ckpt" ]; then
        echo "[SKIP] $exp_name already trained & evaluated ($eval_json)"
        return 0
    fi

    echo ""
    echo ">>> RUNNING EXPERIMENT: $exp_name"
    if [ "$FORCE" -eq 1 ] || [ ! -f "$teacher_ckpt/model.safetensors" ]; then
        $PYTHON_BIN -u vlm_pipeline/train_blip_ramt.py \
            --splits_dir "$SPLITS_DIR" \
            --output_dir "$exp_ckpt" \
            --epochs "$EPOCHS" \
            --batch_size "$BATCH_SIZE" \
            --grad_accum "$GRAD_ACCUM" \
            $AMP_FLAG \
            $EXTRA_TRAIN_FLAGS \
            "$@" 2>&1 | tee "logs_sci/${exp_name}_train.log"
    else
        echo "    [RESUME] Checkpoint found at $teacher_ckpt, skipping training."
    fi

    $PYTHON_BIN -u scripts/evaluate_experiment_suite.py \
        --checkpoint "$teacher_ckpt" \
        --splits_dir "$SPLITS_DIR" \
        --output_dir "$OUT_ROOT" \
        --exp_name "$exp_name" \
        --max_samples "$MAX_EVAL_SAMPLES" 2>&1 | tee "logs_sci/${exp_name}_eval.log"
}

if [ "$SMOKE_TEST" -eq 1 ]; then
    run_exp "abl1_blip_base" --supervised_only --labeled_fraction 0.25 --consistency_weight 0.0 --mlc_weight 0.0 --pathology_token_boost 1.0
    run_exp "abl5_full_pathloss" --labeled_fraction 0.25 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "kg_none" --labeled_fraction 0.25 --use_ghfe --graph_mode none --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "kg_prior" --labeled_fraction 0.25 --use_ghfe --graph_mode prior --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "kg_empirical" --labeled_fraction 0.25 --use_ghfe --graph_mode empirical --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
elif [ "$ONLY_PILOT" -eq 1 ]; then
    run_exp "abl5_full_pathloss" --labeled_fraction 0.25 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
else
    # --- Madde 2 & 7: Expanded 6-Row Ablation (25% labeled - RAMT protocol) ---
    run_exp "abl1_blip_base"      --supervised_only --labeled_fraction 0.25 --consistency_weight 0.0 --mlc_weight 0.0  --pathology_token_boost 1.0
    run_exp "abl2_blip_ramt"      --labeled_fraction 0.25                   --consistency_weight 1.0 --mlc_weight 0.0  --pathology_token_boost 1.0
    run_exp "abl3_blip_ghfe"      --supervised_only --labeled_fraction 0.25 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 1.0
    run_exp "abl4_blip_ramt_ghfe" --labeled_fraction 0.25                   --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 1.0
    run_exp "abl5_full_pathloss"  --labeled_fraction 0.25                   --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0

    # --- Madde 3: Label Fraction Sweep (10%, 25%, 50%, 100%) ---
    # Note: abl5_full_pathloss above already serves as the 25% Semi-Supervised run (no duplicate training needed).
    run_exp "frac10_sup"        --supervised_only --labeled_fraction 0.10 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "frac10_semi"                         --labeled_fraction 0.10 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "frac25_sup"        --supervised_only --labeled_fraction 0.25 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "frac50_sup"        --supervised_only --labeled_fraction 0.50 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "frac50_semi"                         --labeled_fraction 0.50 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "full100_blip_base" --supervised_only --labeled_fraction 1.00                            --consistency_weight 0.0 --mlc_weight 0.0  --pathology_token_boost 1.0
    run_exp "frac100_sup"       --supervised_only --labeled_fraction 1.00 --use_ghfe --graph_mode hybrid --consistency_weight 0.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "frac100_semi"                        --labeled_fraction 1.00 --use_ghfe --graph_mode hybrid --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0

    # --- Madde 8: Knowledge Graph Ablation (25% labeled - RAMT protocol) ---
    run_exp "kg_none"      --labeled_fraction 0.25 --use_ghfe --graph_mode none      --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "kg_prior"     --labeled_fraction 0.25 --use_ghfe --graph_mode prior     --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
    run_exp "kg_empirical" --labeled_fraction 0.25 --use_ghfe --graph_mode empirical --consistency_weight 1.0 --mlc_weight 0.35 --pathology_token_boost 2.0
fi

echo ""
echo ">>> AGGREGATING TABLES INTO $OUT_ROOT/SCI_ALL_TABLES.md ..."
$PYTHON_BIN scripts/aggregate_sci_results.py --input_dir "$OUT_ROOT"
echo ">>> GENERATING ALL PUBLICATION FIGURES INTO $OUT_ROOT/plots ..."
$PYTHON_BIN scripts/generate_all_sci_plots.py --exp_dir "$OUT_ROOT" --ckpt_dir "$CKPT_ROOT" --splits_dir "$SPLITS_DIR" --out_dir "$OUT_ROOT/plots"
echo "=============================================================================="
echo "  [✓] ALL REQUESTED SCI EXPERIMENTS, TABLES & PLOTS COMPLETE!"
echo "  Tables: $OUT_ROOT/SCI_ALL_TABLES.md"
echo "  Plots:  $OUT_ROOT/plots/"
echo "=============================================================================="
