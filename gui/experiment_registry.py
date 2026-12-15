"""
Central Experiment Registry, Hardware Detection, and Status Helpers
for the Real-Time Qt Control Center (16 unique SCI/SCIE experiments, 25% RAMT protocol).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PRESETS: dict[str, dict[str, str]] = {
    "mimic": {
        "title": "MIMIC-CXR (data/splits_mimic_sci)",
        "splits_dir": "data/splits_mimic_sci",
        "ckpt_dir": "checkpoints_sci",
        "out_dir": "outputs/sci_experiments",
    },
    "iu_xray": {
        "title": "IU X-Ray (data/splits_iu_sci)",
        "splits_dir": "data/splits_iu_sci",
        "ckpt_dir": "checkpoints_sci_iu",
        "out_dir": "outputs/sci_experiments_iu",
    },
}


@dataclass(frozen=True)
class ExperimentSpec:
    exp_name: str
    group: str          # "Ablasyon" | "Etiket Oranı" | "Bilgi Grafı"
    label: str
    graph_desc: str
    learning_desc: str
    labeled_pct: str
    path_boost: str
    extra_args: tuple[str, ...]


SCI_EXPERIMENTS: list[ExperimentSpec] = [
    # --- Madde 2 & 7: Bileşen Ablasyonu (%25 Etiketli - RAMT Protokolü) ---
    ExperimentSpec(
        "abl1_blip_base", "Ablasyon", "BLIP (Temel — Grafsız, Yalnız Denetimli)",
        "Grafsız", "Tam Denetimli", "%25", "1.0x",
        ("--supervised_only", "--labeled_fraction", "0.25", "--consistency_weight", "0.0", "--mlc_weight", "0.0", "--pathology_token_boost", "1.0"),
    ),
    ExperimentSpec(
        "abl2_blip_ramt", "Ablasyon", "BLIP + RAMT (Grafsız, Yarı-Denetimli)",
        "Grafsız", "Yarı-Denetimli", "%25", "1.0x",
        ("--labeled_fraction", "0.25", "--consistency_weight", "1.0", "--mlc_weight", "0.0", "--pathology_token_boost", "1.0"),
    ),
    ExperimentSpec(
        "abl3_blip_ghfe", "Ablasyon", "BLIP + ViT-GHFE [Hibrit] (Yalnız Denetimli)",
        "Hibrit Graf", "Tam Denetimli", "%25", "1.0x",
        ("--supervised_only", "--labeled_fraction", "0.25", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "0.0", "--mlc_weight", "0.35", "--pathology_token_boost", "1.0"),
    ),
    ExperimentSpec(
        "abl4_blip_ramt_ghfe", "Ablasyon", "BLIP + RAMT + ViT-GHFE [Hibrit] (Yarı-Denetimli)",
        "Hibrit Graf", "Yarı-Denetimli", "%25", "1.0x",
        ("--labeled_fraction", "0.25", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "1.0", "--mlc_weight", "0.35", "--pathology_token_boost", "1.0"),
    ),
    ExperimentSpec(
        "abl5_full_pathloss", "Ablasyon", "BLIP + RAMT + ViT-GHFE [Hibrit] + Patoloji Kaybı (Ana Model)",
        "Hibrit Graf", "Yarı-Denetimli", "%25", "2.0x",
        ("--labeled_fraction", "0.25", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "1.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),

    # --- Madde 3: Etiketli Veri Oranları (%10, %25, %50, %100) ---
    ExperimentSpec(
        "frac10_sup", "Etiket Oranı", "BLIP + ViT-GHFE [Hibrit] + Patoloji Kaybı (Yalnız Denetimli)",
        "Hibrit Graf", "Tam Denetimli", "%10", "2.0x",
        ("--supervised_only", "--labeled_fraction", "0.10", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "0.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),
    ExperimentSpec(
        "frac10_semi", "Etiket Oranı", "BLIP + RAMT + ViT-GHFE [Hibrit] + Patoloji Kaybı (Yarı-Denetimli)",
        "Hibrit Graf", "Yarı-Denetimli", "%10", "2.0x",
        ("--labeled_fraction", "0.10", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "1.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),
    ExperimentSpec(
        "frac25_sup", "Etiket Oranı", "BLIP + ViT-GHFE [Hibrit] + Patoloji Kaybı (Yalnız Denetimli)",
        "Hibrit Graf", "Tam Denetimli", "%25", "2.0x",
        ("--supervised_only", "--labeled_fraction", "0.25", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "0.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),
    ExperimentSpec(
        "frac50_sup", "Etiket Oranı", "BLIP + ViT-GHFE [Hibrit] + Patoloji Kaybı (Yalnız Denetimli)",
        "Hibrit Graf", "Tam Denetimli", "%50", "2.0x",
        ("--supervised_only", "--labeled_fraction", "0.50", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "0.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),
    ExperimentSpec(
        "frac50_semi", "Etiket Oranı", "BLIP + RAMT + ViT-GHFE [Hibrit] + Patoloji Kaybı (Yarı-Denetimli)",
        "Hibrit Graf", "Yarı-Denetimli", "%50", "2.0x",
        ("--labeled_fraction", "0.50", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "1.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),
    ExperimentSpec(
        "full100_blip_base", "Etiket Oranı", "BLIP (Temel — Grafsız, Tam Denetimli Üst Sınır)",
        "Grafsız", "Tam Denetimli", "%100", "1.0x",
        ("--supervised_only", "--labeled_fraction", "1.00", "--consistency_weight", "0.0", "--mlc_weight", "0.0", "--pathology_token_boost", "1.0"),
    ),
    ExperimentSpec(
        "frac100_sup", "Etiket Oranı", "BLIP + ViT-GHFE [Hibrit] + Patoloji Kaybı (Tam Denetimli)",
        "Hibrit Graf", "Tam Denetimli", "%100", "2.0x",
        ("--supervised_only", "--labeled_fraction", "1.00", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "0.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),
    ExperimentSpec(
        "frac100_semi", "Etiket Oranı", "BLIP + RAMT + ViT-GHFE [Hibrit] + Patoloji Kaybı (Mean-Teacher)",
        "Hibrit Graf", "Mean-Teacher", "%100", "2.0x",
        ("--labeled_fraction", "1.00", "--use_ghfe", "--graph_mode", "hybrid", "--consistency_weight", "1.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),

    # --- Madde 8: Bilgi Grafı Ablasyonu (%25 Etiketli) ---
    ExperimentSpec(
        "kg_none", "Bilgi Grafı", "BLIP + RAMT + ViT-GHFE [KG Yok / Semantik] + Patoloji Kaybı",
        "Graf Yok (none)", "Yarı-Denetimli", "%25", "2.0x",
        ("--labeled_fraction", "0.25", "--use_ghfe", "--graph_mode", "none", "--consistency_weight", "1.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),
    ExperimentSpec(
        "kg_prior", "Bilgi Grafı", "BLIP + RAMT + ViT-GHFE [Klinik Öncül] + Patoloji Kaybı",
        "Öncül (prior)", "Yarı-Denetimli", "%25", "2.0x",
        ("--labeled_fraction", "0.25", "--use_ghfe", "--graph_mode", "prior", "--consistency_weight", "1.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),
    ExperimentSpec(
        "kg_empirical", "Bilgi Grafı", "BLIP + RAMT + ViT-GHFE [Empirik Graf] + Patoloji Kaybı",
        "Empirik (empirical)", "Yarı-Denetimli", "%25", "2.0x",
        ("--labeled_fraction", "0.25", "--use_ghfe", "--graph_mode", "empirical", "--consistency_weight", "1.0", "--mlc_weight", "0.35", "--pathology_token_boost", "2.0"),
    ),
]

EXP_BY_NAME: dict[str, ExperimentSpec] = {e.exp_name: e for e in SCI_EXPERIMENTS}

PRESET_GROUPS: dict[str, list[str]] = {
    "all": [e.exp_name for e in SCI_EXPERIMENTS],
    "pilot": ["abl5_full_pathloss"],
    "ablation": ["abl1_blip_base", "abl2_blip_ramt", "abl3_blip_ghfe", "abl4_blip_ramt_ghfe", "abl5_full_pathloss"],
    "fractions": ["frac10_sup", "frac10_semi", "frac25_sup", "abl5_full_pathloss", "frac50_sup", "frac50_semi", "full100_blip_base", "frac100_sup", "frac100_semi"],
    "kg": ["kg_none", "kg_prior", "kg_empirical", "abl5_full_pathloss"],
}


def detect_hardware() -> dict[str, Any]:
    """Detects compute backend and recommends optimal batch_size/grad_accum/AMP settings."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
            if vram_gb >= 22.0:
                bs, ga = 16, 1
            elif vram_gb >= 11.0:
                bs, ga = 8, 2
            else:
                bs, ga = 4, 4
            return {
                "backend": "cuda",
                "device_name": name,
                "vram_gb": vram_gb,
                "default_batch_size": bs,
                "default_grad_accum": ga,
                "default_amp": True,
            }
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {
                "backend": "mps",
                "device_name": "Apple Silicon MPS",
                "vram_gb": 16.0,
                "default_batch_size": 4,
                "default_grad_accum": 4,
                "default_amp": False,
            }
    except Exception:
        pass
    return {
        "backend": "cpu",
        "device_name": "CPU",
        "vram_gb": 0.0,
        "default_batch_size": 4,
        "default_grad_accum": 4,
        "default_amp": False,
    }


def query_live_gpu_stats() -> str:
    """Queries live CUDA GPU utilization & VRAM via nvidia-smi (fast, non-blocking)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=1.5,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                name, util, used, total = parts[0], parts[1], float(parts[2]) / 1024.0, float(parts[3]) / 1024.0
                return f"{name}\nKullanım: %{util} | VRAM: {used:.1f} / {total:.1f} GB"
    except Exception:
        pass
    hw = detect_hardware()
    if hw["backend"] == "mps":
        return "Apple Silicon MPS\nBirleşik Bellek Aktif"
    if hw["backend"] == "cuda":
        return f"{hw['device_name']}\nVRAM: {hw['vram_gb']} GB"
    return "CPU Modu\n(GPU Bulunamadı)"


def get_experiment_status(exp_name: str, ckpt_root: Path, out_root: Path) -> tuple[str, str]:
    """Returns (status_text, hex_color) for an experiment."""
    ckpt_ok = (ckpt_root / exp_name / "best_teacher" / "model.safetensors").exists()
    eval_ok = (out_root / f"{exp_name}_eval.json").exists()
    if ckpt_ok and eval_ok:
        return "Tamamlandı ✓", "#10B981"
    if ckpt_ok:
        return "Eğitildi (Eval Bekliyor)", "#F59E0B"
    return "Bekliyor", "#94A3B8"


def discover_checkpoints(base_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Finds all available best_teacher checkpoints under checkpoints_sci/, checkpoints_sci_iu/, and checkpoints/."""
    root = base_dir or BASE_DIR
    found: list[tuple[str, Path]] = []
    for folder_name in ["checkpoints_sci", "checkpoints_sci_iu", "checkpoints"]:
        parent = root / folder_name
        if not parent.exists():
            continue
        for sub in sorted(parent.iterdir()):
            if not sub.is_dir():
                continue
            teacher = sub / "best_teacher"
            if (teacher / "model.safetensors").exists() or (teacher / "config.json").exists():
                found.append((f"{folder_name}/{sub.name}", teacher))
    return found


def describe_checkpoint(ckpt_path: str | Path) -> dict[str, str]:
    """Returns human-readable model name, architecture, training config, and banner string."""
    teacher_dir = Path(ckpt_path)
    exp_dir = teacher_dir.parent
    exp_name = exp_dir.name
    parent_folder = exp_dir.parent.name
    short_name = f"{parent_folder}/{exp_name}"

    spec = EXP_BY_NAME.get(exp_name)
    run_cfg: dict[str, Any] = {}
    if (exp_dir / "run_config.json").exists():
        try:
            run_cfg = json.loads((exp_dir / "run_config.json").read_text(encoding="utf-8"))
        except Exception:
            run_cfg = {}

    ghfe_cfg: dict[str, Any] = {}
    if (teacher_dir / "ghfe_config.json").exists():
        try:
            ghfe_cfg = json.loads((teacher_dir / "ghfe_config.json").read_text(encoding="utf-8"))
        except Exception:
            ghfe_cfg = {}

    has_ghfe_wt = (teacher_dir / "ghfe_teacher.pt").exists() or (teacher_dir / "ghfe_student.pt").exists()
    has_mv_wt = (teacher_dir / "multiview_fusion_teacher.pt").exists() or (teacher_dir / "multiview_fusion_student.pt").exists()

    graph_mode_tr = {
        "none": "KG Yok / Semantik",
        "prior": "Klinik Öncül",
        "empirical": "Empirik Graf",
        "hybrid": "Hibrit",
    }

    if spec is not None:
        arch = spec.label
    elif run_cfg:
        use_ghfe = bool(run_cfg.get("use_ghfe", has_ghfe_wt))
        sup_only = bool(run_cfg.get("supervised_only", False))
        cons_w = float(run_cfg.get("consistency_weight", 0.0 if sup_only else 1.0))
        boost = float(run_cfg.get("pathology_token_boost", 1.0))
        g_mode = str(ghfe_cfg.get("graph_mode") or run_cfg.get("graph_mode") or "hybrid")
        parts = ["BLIP"]
        if not sup_only and cons_w > 0:
            parts.append("RAMT")
        if use_ghfe or has_ghfe_wt:
            parts.append(f"ViT-GHFE [{graph_mode_tr.get(g_mode, g_mode)}]")
        if boost > 1.01:
            parts.append("Patoloji Kaybı")
        mode_tag = "Tam Denetimli" if (sup_only or cons_w <= 0) else "Yarı-Denetimli"
        arch = f"{' + '.join(parts)} ({mode_tag})"
    else:
        # Legacy checkpoint under checkpoints/
        lname = exp_name.lower()
        parts = ["BLIP"]
        if any(k in lname for k in ("ramt", "semisup", "scst")):
            parts.append("RAMT")
        if has_mv_wt or "multiview" in lname:
            parts.append("MultiView")
        if has_ghfe_wt:
            g_mode = str(ghfe_cfg.get("graph_mode") or "hybrid")
            parts.append(f"ViT-GHFE [{graph_mode_tr.get(g_mode, g_mode)}]")
        else:
            parts.append("Grafsız (ViT-GHFE Yok)")
        if "scst" in lname:
            parts.append("SCST-RL")
        arch = f"{' + '.join(parts)} [Eski Checkpoint]"

    detail_items: list[str] = []
    if run_cfg:
        lf = run_cfg.get("labeled_fraction")
        if lf is None and "unlabeled_fraction" in run_cfg:
            lf = 1.0 - float(run_cfg["unlabeled_fraction"])
        if lf is not None:
            detail_items.append(f"%{int(round(float(lf) * 100))} Etiketli")
        boost_v = run_cfg.get("pathology_token_boost")
        if boost_v is not None:
            detail_items.append(f"Boost {float(boost_v):.1f}x")
        sp_dir = str(run_cfg.get("splits_dir", "")).lower()
        if "iu" in sp_dir:
            detail_items.append("IU X-Ray")
        elif "mimic" in sp_dir:
            detail_items.append("MIMIC-CXR")
    elif parent_folder == "checkpoints_sci_iu":
        detail_items.append("IU X-Ray")
    elif parent_folder == "checkpoints_sci":
        detail_items.append("MIMIC-CXR")

    details = " · ".join(detail_items)
    banner = f"Aktif Model: {short_name}  |  Yapı: {arch}"
    if details:
        banner += f"  |  {details}"

    return {
        "short_name": short_name,
        "architecture": arch,
        "details": details,
        "banner_text": banner,
    }


def inspect_dataset_status(base_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Inspects local files & split readiness for both MIMIC-CXR and IU X-Ray datasets."""
    root = base_dir or BASE_DIR

    # --- MIMIC-CXR ---
    mimic_dir = root / "data" / "mimic"
    req_meta = [
        "mimic-cxr-2.0.0-metadata.csv.gz",
        "mimic-cxr-2.0.0-chexpert.csv.gz",
        "mimic-cxr-2.0.0-split.csv.gz",
        "mimic-cxr-reports.zip",
    ]
    meta_ok = sum(1 for fn in req_meta if (mimic_dir / fn).exists() and (mimic_dir / fn).stat().st_size > 1024)
    mimic_img_dir = mimic_dir / "resized_images" / "256"
    mimic_imgs = sum(1 for p in mimic_img_dir.glob("*.jpg") if p.stat().st_size > 500) if mimic_img_dir.exists() else 0

    mimic_splits = root / "data" / "splits_mimic_sci"
    mimic_summary: dict[str, Any] = {}
    if (mimic_splits / "split_summary.json").exists():
        try:
            mimic_summary = json.loads((mimic_splits / "split_summary.json").read_text(encoding="utf-8"))
        except Exception:
            mimic_summary = {}

    mimic_info = {
        "meta_ok": meta_ok,
        "meta_total": len(req_meta),
        "images": mimic_imgs,
        "splits_ready": (mimic_splits / "train.csv").exists() and (mimic_splits / "test.csv").exists(),
        "graph_ready": (mimic_splits / "empirical_disease_graph.pt").exists(),
        "summary": mimic_summary,
    }

    # --- IU X-Ray ---
    iu_kaggle = root / "data" / "kaggle_iu_xray"
    iu_openi = root / "data" / "iu_xray"
    kaggle_csv = (iu_kaggle / "cleaned_dataset.csv").exists()
    openi_csv = (iu_openi / "cleaned_dataset.csv").exists()

    def _count_res_imgs(base_p: Path) -> int:
        r_root = base_p / "resized_images"
        if not r_root.exists():
            return 0
        for res in ("256", "512", "299", "320"):
            d = r_root / res
            if d.exists():
                return sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        return 0

    iu_kaggle_imgs = _count_res_imgs(iu_kaggle)
    iu_openi_imgs = _count_res_imgs(iu_openi)

    iu_splits = root / "data" / "splits_iu_sci"
    iu_summary: dict[str, Any] = {}
    if (iu_splits / "split_summary.json").exists():
        try:
            iu_summary = json.loads((iu_splits / "split_summary.json").read_text(encoding="utf-8"))
        except Exception:
            iu_summary = {}

    iu_info = {
        "kaggle_ready": kaggle_csv and iu_kaggle_imgs > 0,
        "kaggle_images": iu_kaggle_imgs,
        "openi_ready": openi_csv and iu_openi_imgs > 0,
        "openi_images": iu_openi_imgs,
        "images": max(iu_kaggle_imgs, iu_openi_imgs),
        "splits_ready": (iu_splits / "train.csv").exists() and (iu_splits / "test.csv").exists(),
        "graph_ready": (iu_splits / "empirical_disease_graph.pt").exists(),
        "summary": iu_summary,
    }

    return {"mimic": mimic_info, "iu_xray": iu_info}
