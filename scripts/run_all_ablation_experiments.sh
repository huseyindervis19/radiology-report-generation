#!/usr/bin/env bash
# ==============================================================================
# Toplu Ablasyon ve Model Karşılaştırma Eğitim Betiği
# MIMIC-CXR Frontal Dataset (Tüm Case'ler Eşit Epoch ile Sırayla Çalıştırılır)
# Kullanım:
#   bash scripts/run_all_ablation_experiments.sh [EPOCH_SAYISI]
# Örnek:
#   bash scripts/run_all_ablation_experiments.sh 4
# ==============================================================================

set -e

EPOCHS=${1:-4}
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON_BIN=".venv/bin/python"
SPLITS_DIR="data/splits_mimic_frontal"

if [ ! -f "$PYTHON_BIN" ]; then
    echo "[!] Sanal ortam (.venv) bulunamadı. Lütfen önce .venv ortamını kontrol edin."
    exit 1
fi

mkdir -p logs checkpoints outputs/v2

echo "=============================================================================="
echo "[*] TÜM MODEL CASE'LERİ EĞİTİM DÖNGÜSÜ BAŞLATILIYOR"
echo "[*] Hedef Epoch: $EPOCHS"
echo "[*] Proje Dizini: $PROJECT_ROOT"
echo "[*] Veri Bölütleri: $SPLITS_DIR"
echo "=============================================================================="

# ------------------------------------------------------------------------------
# CASE 1: BASE Model (Sadece Temel Model, Grafsız ve Yarı-Denetimsiz)
# ------------------------------------------------------------------------------
echo ""
echo ">>> [1/5] CASE 1: BASE Model Başlatılıyor..."
$PYTHON_BIN -u vlm_pipeline/train_blip_ramt.py \
  --epochs "$EPOCHS" \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 5e-5 \
  --consistency_weight 0.0 \
  --mlc_weight 0.0 \
  --splits_dir "$SPLITS_DIR" \
  --output_dir checkpoints/ablation_base_model \
  2>&1 | tee logs/train_ablation_base.log
echo "[✓] CASE 1 Tamamlandı!"

# ------------------------------------------------------------------------------
# CASE 2: BASE + GHFE (Temel Model + 14-Patoloji Bilgi Grafı)
# ------------------------------------------------------------------------------
echo ""
echo ">>> [2/5] CASE 2: BASE + GHFE Başlatılıyor..."
$PYTHON_BIN -u vlm_pipeline/train_blip_ramt.py \
  --epochs "$EPOCHS" \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 5e-5 \
  --use_ghfe \
  --consistency_weight 0.0 \
  --mlc_weight 0.5 \
  --splits_dir "$SPLITS_DIR" \
  --output_dir checkpoints/ablation_base_ghfe \
  2>&1 | tee logs/train_ablation_base_ghfe.log
echo "[✓] CASE 2 Tamamlandı!"

# ------------------------------------------------------------------------------
# CASE 3: RAMT w/o GHFE (Yarı-Denetimli Öğretmen-Öğrenci, Grafsız)
# ------------------------------------------------------------------------------
echo ""
echo ">>> [3/5] CASE 3: RAMT w/o GHFE Başlatılıyor..."
$PYTHON_BIN -u vlm_pipeline/train_blip_ramt.py \
  --epochs "$EPOCHS" \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 5e-5 \
  --unlabeled_fraction 0.70 \
  --consistency_weight 1.0 \
  --mlc_weight 0.0 \
  --splits_dir "$SPLITS_DIR" \
  --output_dir checkpoints/ablation_ramt_wo_ghfe \
  2>&1 | tee logs/train_ablation_ramt_wo_ghfe.log
echo "[✓] CASE 3 Tamamlandı!"

# ------------------------------------------------------------------------------
# CASE 4: BLIP-RAMT + ViT-GHFE (Faz-1: Tam Yarı-Denetimli + Bilgi Grafı)
# ------------------------------------------------------------------------------
echo ""
echo ">>> [4/5] CASE 4: BLIP-RAMT + ViT-GHFE (Faz-1) Başlatılıyor..."
$PYTHON_BIN -u vlm_pipeline/train_blip_ramt.py \
  --epochs "$EPOCHS" \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 5e-5 \
  --use_ghfe \
  --unlabeled_fraction 0.70 \
  --consistency_weight 1.0 \
  --mlc_weight 0.5 \
  --splits_dir "$SPLITS_DIR" \
  --output_dir checkpoints/blip_ramt_mimic_frontal_semisup \
  2>&1 | tee logs/train_phase1_ramt_ghfe.log
echo "[✓] CASE 4 Tamamlandı!"

# ------------------------------------------------------------------------------
# CASE 5: BLIP-RAMT + ViT-GHFE + SCST (Faz-2: CIDEr-D Pekiştirmeli Dizi Öğrenimi)
# ------------------------------------------------------------------------------
echo ""
echo ">>> [5/5] CASE 5: BLIP-RAMT + ViT-GHFE + SCST (Faz-2) Başlatılıyor..."
$PYTHON_BIN -u vlm_pipeline/train_frontal_scst_blip_ramt.py \
  --epochs "$EPOCHS" \
  --batch_size 4 \
  --grad_accum 4 \
  --lr 1e-5 \
  --init_checkpoint checkpoints/blip_ramt_mimic_frontal_semisup/best_teacher \
  --splits_dir "$SPLITS_DIR" \
  --output_dir checkpoints/blip_ramt_mimic_frontal_scst \
  2>&1 | tee logs/train_phase2_scst.log
echo "[✓] CASE 5 Tamamlandı!"

echo ""
echo "=============================================================================="
echo "[✓] TEBRİKLER! TÜM 5 MODEL CASE'İ BAŞARIYLA EĞİTİLDİ!"
echo "Şimdi test setinde karşılaştırmak için benchmark komutlarını çalıştırabilirsiniz."
echo "=============================================================================="

