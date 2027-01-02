"""
Training Pipeline for Frontal Semi-Supervised BLIP-RAMT + ViT-GHFE Architecture.
Supports controlled ablations, label-fraction sweeps (10%/25%/50%/100%, Supervised vs
Semi-Supervised), Knowledge Graph ablations (none/prior/empirical/hybrid), CUDA AMP,
and full cross-machine portability.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import functools
import json
import math
import os
import random
import re
import sys
import time

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from transformers import BlipProcessor, get_linear_schedule_with_warmup
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.blip_ramt import BLIPMeanTeacher, gaussian_rampup  # noqa: E402
from vlm_pipeline.report_generator import resolve_image_path  # noqa: E402
from vlm_pipeline.vit_ghfe import (  # noqa: E402
    DEFAULT_DISEASE_NODES,
    NEGATION_PREFIX_REGEX,
    extract_clinical_disease_names,
    extract_clinical_disease_vector,
)


CLINICAL_PATHOLOGY_KEYWORDS = [
    "cardiomegaly", "enlarged", "effusion", "effusions", "opacity", "opacities",
    "edema", "consolidation", "consolidative", "atelectasis", "atelectatic",
    "pneumonia", "pneumothorax", "nodule", "nodules", "nodular", "mass", "lesion",
    "scoliosis", "dextroscoliosis", "levoscoliosis", "kyphosis", "spondylosis",
    "degenerative", "osteophyte", "osteophytes", "fracture", "granuloma",
    "calcified", "calcification", "hyperinflated", "hyperexpanded", "emphysema",
    "emphysematous", "blunting", "congestion", "infiltrate", "infiltrates",
    "scarring", "fibrosis", "thickening", "sternotomy", "cabg", "clips",
    "catheter", "tracheostomy", "tortuous", "atherosclerotic", "bibasilar",
    "interstitial", "alveolar", "hemidiaphragm", "hernia", "hypoinflated",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_pathology_keyword_token_map(tokenizer) -> dict[str, list[int]]:
    keyword_map: dict[str, list[int]] = {}
    special = set(getattr(tokenizer, "all_special_ids", []))
    for word in CLINICAL_PATHOLOGY_KEYWORDS:
        ids = [int(tid) for tid in tokenizer.encode(word, add_special_tokens=False) if tid not in special]
        if ids:
            keyword_map[word.lower()] = ids
    return keyword_map


def build_pathology_token_set(tokenizer) -> set[int]:
    token_ids: set[int] = set()
    for ids in build_pathology_keyword_token_map(tokenizer).values():
        token_ids.update(ids)
    return token_ids


def extract_positive_pathology_token_ids(
    report_text: str,
    tokenizer,
    keyword_token_map: dict[str, list[int]],
) -> set[int]:
    """
    Returns subword token IDs only for pathology keywords that appear in
    non-negated clauses (avoids boosting 'no pleural effusion' / 'no pneumothorax').
    """
    if not report_text or not str(report_text).strip():
        return set()
    positive_ids: set[int] = set()
    text = str(report_text).lower()
    clauses = re.split(r"[.;!?]+|\bbut\b|\bhowever\b", text)
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        for kw, tids in keyword_token_map.items():
            for match in re.finditer(rf"\b{re.escape(kw)}\b", clause):
                prefix = clause[max(0, match.start() - 65):match.start()]
                if not NEGATION_PREFIX_REGEX.search(prefix):
                    positive_ids.update(tids)
                    break
    return positive_ids


def compute_clinical_entity_f1(pred_text: str, ref_text: str) -> float:
    pred_set = extract_clinical_disease_names(pred_text)
    ref_set = extract_clinical_disease_names(ref_text)
    if not pred_set and not ref_set:
        return 1.0
    tp = len(pred_set & ref_set)
    fp = len(pred_set - ref_set)
    fn = len(ref_set - pred_set)
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def clean_generated_report(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"^chest\s*x\s*[-–—]?\s*ray\s*report\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*[\.\,\:\;\-]+\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class DualViewIUXRayDataset(Dataset):
    """Portable Frontal MIMIC-CXR Dataset supporting stratified labeled/unlabeled and supervised-only splits."""

    def __init__(
        self,
        csv_path: str,
        prompt_prefix: str = "chest x-ray report:",
        unlabeled_fraction: float = 0.0,
        supervised_only: bool = False,
        clean_frontal_text: bool = True,
        seed: int = 42,
        is_train: bool = True,
    ):
        self.df = pd.read_csv(csv_path)
        self.prompt_prefix = prompt_prefix.strip()
        self.df = self.df[self.df["image_path"].notna()].reset_index(drop=True)
        self.unlabeled_fraction = float(unlabeled_fraction)
        self.supervised_only = bool(supervised_only)
        self.clean_frontal_text = bool(clean_frontal_text)
        self.is_train = is_train

        def _pick_report(row) -> str:
            if self.clean_frontal_text and "frontal_clean_report" in row and pd.notna(row["frontal_clean_report"]):
                r = str(row["frontal_clean_report"]).strip()
                if r and r.lower() != "nan":
                    return r
            rep = str(row.get("target_report", "")).strip()
            if not rep or rep.lower() == "nan":
                rep = str(row.get("processed_target_report", "")).strip()
            return rep

        self.reports = [_pick_report(row) for _, row in self.df.iterrows()]
        self.disease_vectors = [extract_clinical_disease_vector(r) for r in self.reports]
        self.is_pathological = [any(v > 0.5 for v in vec[1:]) for vec in self.disease_vectors]

        if self.unlabeled_fraction > 0.0:
            rng = np.random.RandomState(seed)
            path_indices = [i for i, p in enumerate(self.is_pathological) if p]
            norm_indices = [i for i, p in enumerate(self.is_pathological) if not p]

            n_unlab_path = int(round(len(path_indices) * self.unlabeled_fraction))
            n_unlab_norm = int(round(len(norm_indices) * self.unlabeled_fraction))

            unlabeled_indices = set()
            if n_unlab_path > 0 and path_indices:
                unlabeled_indices.update(rng.choice(path_indices, size=n_unlab_path, replace=False).tolist())
            if n_unlab_norm > 0 and norm_indices:
                unlabeled_indices.update(rng.choice(norm_indices, size=n_unlab_norm, replace=False).tolist())

            if self.supervised_only:
                keep_idx = [i for i in range(len(self.df)) if i not in unlabeled_indices]
                self.df = self.df.iloc[keep_idx].reset_index(drop=True)
                self.reports = [self.reports[i] for i in keep_idx]
                self.disease_vectors = [self.disease_vectors[i] for i in keep_idx]
                self.is_pathological = [self.is_pathological[i] for i in keep_idx]
                self.is_labeled = [True] * len(self.df)
                print(
                    f"[*] Supervised-Only Subset Active: {len(self.df)} labeled "
                    f"({100*(1-self.unlabeled_fraction):.1f}% of train, unlabeled dropped)",
                    flush=True,
                )
            else:
                self.is_labeled = [i not in unlabeled_indices for i in range(len(self.df))]
                n_unlabeled = len(unlabeled_indices)
                print(
                    f"[*] Stratified Semi-Supervised Split Active: "
                    f"{len(self.df) - n_unlabeled} labeled ({100*(1-self.unlabeled_fraction):.1f}%), "
                    f"{n_unlabeled} unlabeled ({100*self.unlabeled_fraction:.1f}%)",
                    flush=True,
                )
        else:
            self.is_labeled = [True] * len(self.df)

        self.student_augment = transforms.Compose([
            transforms.RandomRotation(degrees=5),
            transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.97, 1.03)),
            transforms.ColorJitter(brightness=0.15, contrast=0.25),
            transforms.RandomAutocontrast(p=0.3),
        ])
        self.teacher_augment = transforms.Compose([
            transforms.RandomRotation(degrees=2),
            transforms.RandomAffine(degrees=0, translate=(0.01, 0.01), scale=(0.99, 1.01)),
        ])

    def compute_mlc_pos_weight(self) -> torch.Tensor:
        """Computes per-class positive weight (neg/pos clamped to [1.0, 8.0]) on labeled training cases."""
        lab_vecs = [self.disease_vectors[i] for i, lab in enumerate(self.is_labeled) if lab]
        if not lab_vecs:
            return torch.tensor([1.0] + [3.5] * 13, dtype=torch.float32)
        arr = np.asarray(lab_vecs, dtype=np.float32)
        pos = arr.sum(axis=0)
        neg = len(arr) - pos
        ratio = np.where(pos > 0, neg / np.maximum(pos, 1.0), 4.0)
        ratio = np.clip(ratio, 1.0, 8.0)
        ratio[0] = min(float(ratio[0]), 2.5)
        return torch.tensor(ratio, dtype=torch.float32)

    def get_sample_weights(self, pathology_multiplier: float = 1.8):
        weights = []
        for idx in range(len(self.df)):
            if not self.is_labeled[idx]:
                weights.append(1.5)
            else:
                weights.append(pathology_multiplier if self.is_pathological[idx] else 1.0)
        return weights

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = resolve_image_path(row["image_path"], BASE_DIR)
        try:
            clean_image = Image.open(img_path).convert("RGB")
        except Exception:
            clean_image = Image.new("RGB", (224, 224), color="black")

        if self.is_train:
            student_image = self.student_augment(clean_image)
            teacher_image = self.teacher_augment(clean_image)
        else:
            student_image = clean_image
            teacher_image = clean_image

        is_lab = self.is_labeled[idx]
        raw_report = self.reports[idx]

        if is_lab:
            full_text = f"{self.prompt_prefix} {raw_report}"
            disease_vec = self.disease_vectors[idx]
        else:
            full_text = self.prompt_prefix
            disease_vec = [0.0] * 14

        return teacher_image, student_image, full_text, raw_report, is_lab, disease_vec


def collate_dual_views(
    batch,
    processor,
    pathology_token_ids: set[int] = None,
    pathology_token_boost: float = 1.0,
    prompt_prefix_len: int = 1,
    pathology_keyword_map: dict[str, list[int]] = None,
):
    teacher_images, student_images, texts, raw_reports, is_labeled_list, disease_vecs = zip(*batch)
    teacher_inputs = processor(images=list(teacher_images), return_tensors="pt")
    student_inputs = processor(
        images=list(student_images),
        text=list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    prompt_only = processor.tokenizer(
        ["chest x-ray report:"] * len(batch),
        return_tensors="pt",
        padding=True,
    )

    bos_id = getattr(processor.tokenizer, "bos_token_id", None) or 30522
    input_ids = student_inputs.input_ids.clone()
    input_ids[:, 0] = bos_id

    labels = input_ids.clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    # Mask fixed prompt prefix tokens so CE loss optimizes report body tokens only
    mask_len = min(prompt_prefix_len, labels.size(1) - 1)
    if mask_len > 0:
        labels[:, :mask_len] = -100

    token_weights = torch.ones_like(labels, dtype=torch.float32)
    if pathology_token_boost > 1.0:
        if pathology_keyword_map is not None:
            for row_idx, (is_lab, raw_rep) in enumerate(zip(is_labeled_list, raw_reports)):
                if not is_lab:
                    continue
                pos_tids = extract_positive_pathology_token_ids(
                    raw_rep, processor.tokenizer, pathology_keyword_map
                )
                for tid in pos_tids:
                    token_weights[row_idx, labels[row_idx] == tid] = pathology_token_boost
        elif pathology_token_ids:
            for tid in pathology_token_ids:
                token_weights[labels == tid] = pathology_token_boost

    return {
        "pixel_values_teacher": teacher_inputs.pixel_values,
        "pixel_values_student": student_inputs.pixel_values,
        "input_ids": input_ids,
        "attention_mask": student_inputs.attention_mask,
        "prompt_input_ids": prompt_only.input_ids,
        "labels": labels,
        "token_weights": token_weights,
        "is_labeled": torch.tensor(is_labeled_list, dtype=torch.bool),
        "disease_labels": torch.tensor(disease_vecs, dtype=torch.float32),
        "raw_reports": list(raw_reports),
    }


@torch.no_grad()
def evaluate_validation_nlg(
    model: BLIPMeanTeacher,
    val_dataset: DualViewIUXRayDataset,
    processor: BlipProcessor,
    device: torch.device,
    num_eval_samples: int = 40,
    use_teacher: bool = True,
) -> dict[str, float]:
    net = model.teacher if use_teacher else model.student
    ghfe = model.teacher_ghfe if use_teacher else model.student_ghfe
    net.eval()
    if ghfe is not None:
        ghfe.eval()

    path_idx = [i for i, p in enumerate(val_dataset.is_pathological) if p]
    norm_idx = [i for i, p in enumerate(val_dataset.is_pathological) if not p]
    total_val = max(1, len(path_idx) + len(norm_idx))
    n_eval = min(num_eval_samples, total_val)
    n_norm = min(len(norm_idx), max(1, int(round(n_eval * len(norm_idx) / total_val))))
    n_path = min(len(path_idx), max(1, n_eval - n_norm))
    chosen = path_idx[:n_path] + norm_idx[:n_norm]

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    smoother = SmoothingFunction().method1

    rl_scores, b4_scores, cf1_scores, preds_seen = [], [], [], []
    for idx in chosen:
        row = val_dataset.df.iloc[idx]
        img_path = resolve_image_path(row["image_path"], BASE_DIR)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            continue

        inputs = processor(images=img, text="chest x-ray report:", return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        input_ids = inputs["input_ids"].to(device)

        gen_ids = model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            use_teacher=use_teacher,
            num_beams=4,
            max_length=130,
            min_length=28,
            repetition_penalty=1.12,
            no_repeat_ngram_size=4,
            length_penalty=1.25,
            early_stopping=True,
        )
        pred = clean_generated_report(processor.decode(gen_ids[0], skip_special_tokens=True))
        preds_seen.append(pred.lower().strip())
        gt = clean_generated_report(val_dataset.reports[idx])

        ref_tok = gt.lower().split()
        hyp_tok = pred.lower().split()
        if not hyp_tok:
            rl_scores.append(0.0); b4_scores.append(0.0); cf1_scores.append(0.0)
            continue

        rl = scorer.score(gt.lower(), pred.lower())["rougeL"].fmeasure
        b4 = sentence_bleu([ref_tok], hyp_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)
        cf1 = compute_clinical_entity_f1(pred, gt)

        rl_scores.append(rl); b4_scores.append(b4); cf1_scores.append(cf1)

    val_unique_ratio = len(set(preds_seen)) / max(1, len(preds_seen))
    return {
        "val_rouge_l": float(np.mean(rl_scores)) if rl_scores else 0.0,
        "val_bleu_4": float(np.mean(b4_scores)) if b4_scores else 0.0,
        "val_clinical_f1": float(np.mean(cf1_scores)) if cf1_scores else 0.0,
        "val_unique_ratio": float(val_unique_ratio),
    }


def train_blip_ramt(args):
    set_seed(args.seed)

    if args.labeled_fraction is not None:
        args.unlabeled_fraction = round(max(0.0, min(1.0, 1.0 - float(args.labeled_fraction))), 4)
    if args.supervised_only:
        args.consistency_weight = 0.0

    device = torch.device("cuda") if torch.cuda.is_available() else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    )
    print(f"[*] Training Device: {device}", flush=True)

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    if use_amp:
        print(f"[*] CUDA AMP Enabled (dtype={amp_dtype})", flush=True)

    splits_root = Path(args.splits_dir)
    if not splits_root.is_absolute():
        splits_root = BASE_DIR / splits_root
    train_csv = splits_root / "train.csv"
    val_csv = splits_root / "val.csv"

    emp_graph = args.empirical_graph_path.strip()
    if not emp_graph:
        cand_emp = splits_root / "empirical_disease_graph.pt"
        if cand_emp.exists():
            emp_graph = str(cand_emp)

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    best_student_dir = out_dir / "best_student"
    best_teacher_dir = out_dir / "best_teacher"
    best_student_dir.mkdir(parents=True, exist_ok=True)
    best_teacher_dir.mkdir(parents=True, exist_ok=True)

    history_file = out_dir / "history.csv"
    step_log_file = out_dir / "steps.csv"
    with open(step_log_file, "w", encoding="utf-8") as f:
        f.write("global_step,epoch,step,total_loss,sup_loss,cons_loss,feat_loss,mlc_loss,lr\n")
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    global_train_step = 0

    print(f"[*] Initializing BLIP-RAMT Processor & Mean-Teacher from '{args.base_model}'...", flush=True)
    processor = BlipProcessor.from_pretrained(args.base_model)
    pathology_keyword_map = build_pathology_keyword_token_map(processor.tokenizer)
    pathology_token_ids = set().union(*pathology_keyword_map.values()) if pathology_keyword_map else set()
    prompt_prefix_len = 1 + len(processor.tokenizer(args.prompt_prefix.strip(), add_special_tokens=False).input_ids)
    print(f"[*] Negation-Aware Pathology Token Boosting: {len(pathology_keyword_map)} keywords / {len(pathology_token_ids)} tokens ({args.pathology_token_boost}x) | Prompt mask len: {prompt_prefix_len}", flush=True)

    print(f"[*] Loading splits from '{splits_root}' (seed={args.seed})...", flush=True)
    train_dataset = DualViewIUXRayDataset(
        str(train_csv),
        prompt_prefix=args.prompt_prefix,
        unlabeled_fraction=args.unlabeled_fraction,
        supervised_only=args.supervised_only,
        clean_frontal_text=args.clean_frontal_text,
        seed=args.seed,
        is_train=True,
    )
    val_dataset = DualViewIUXRayDataset(
        str(val_csv),
        prompt_prefix=args.prompt_prefix,
        unlabeled_fraction=0.0,
        supervised_only=False,
        clean_frontal_text=args.clean_frontal_text,
        seed=args.seed,
        is_train=False,
    )

    pos_weight = train_dataset.compute_mlc_pos_weight()
    model = BLIPMeanTeacher(
        model_name_or_path=args.base_model,
        ema_alpha=args.ema_alpha,
        temperature=args.temperature,
        unfreeze_vision_layers=args.unfreeze_vision_layers,
        use_ghfe=args.use_ghfe,
        ghfe_hidden_dim=args.ghfe_hidden_dim,
        ghfe_top_k=args.ghfe_top_k,
        graph_mode=args.graph_mode,
        empirical_graph_path=emp_graph or None,
        append_concept_tokens=args.append_concept_tokens,
        beta_feature=args.beta_feature,
        mlc_weight=args.mlc_weight if args.use_ghfe else 0.0,
        mlc_pos_weight=pos_weight,
    ).to(device)

    if args.init_checkpoint:
        init_p = Path(args.init_checkpoint)
        if not init_p.is_absolute():
            init_p = BASE_DIR / init_p
        if init_p.exists():
            print(f"[*] Warm-starting BLIP-RAMT from checkpoint: {init_p}", flush=True)
            if (init_p / "model.safetensors").exists():
                from safetensors.torch import load_file
                sd = load_file(init_p / "model.safetensors")
                model.student.load_state_dict(sd, strict=False)
                model.teacher.load_state_dict(sd, strict=False)
            elif (init_p / "pytorch_model.bin").exists():
                sd = torch.load(init_p / "pytorch_model.bin", map_location=device)
                model.student.load_state_dict(sd, strict=False)
                model.teacher.load_state_dict(sd, strict=False)
            for cand in ["ghfe_teacher.pt", "ghfe_student.pt"]:
                if (init_p / cand).exists() and model.student_ghfe is not None:
                    ghfe_sd = torch.load(init_p / cand, map_location=device)
                    model.student_ghfe.load_state_dict(ghfe_sd, strict=False)
                    model.teacher_ghfe.load_state_dict(ghfe_sd, strict=False)
                    break

    num_workers = (0 if os.name == "nt" else (4 if device.type == "cuda" else 0)) if args.num_workers < 0 else args.num_workers
    pin_mem = device.type == "cuda"
    collate_fn = functools.partial(
        collate_dual_views,
        processor=processor,
        pathology_token_ids=pathology_token_ids,
        pathology_token_boost=args.pathology_token_boost,
        prompt_prefix_len=prompt_prefix_len,
        pathology_keyword_map=pathology_keyword_map,
    )
    val_collate_fn = functools.partial(
        collate_dual_views,
        processor=processor,
        pathology_token_ids=pathology_token_ids,
        pathology_token_boost=1.0,
        prompt_prefix_len=prompt_prefix_len,
    )

    if args.weighted_sampling:
        print(f"[*] Applying Negation-Aware Pathology-Weighted Sampler (Multiplier={args.pathology_multiplier}x)...", flush=True)
        sample_weights = train_dataset.get_sample_weights(pathology_multiplier=args.pathology_multiplier)
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_dataset), replacement=True)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, sampler=sampler,
            collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_mem,
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_mem,
        )

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=val_collate_fn,
        num_workers=num_workers, pin_memory=pin_mem,
    )

    vision_params = [p for p in model.student.vision_model.parameters() if p.requires_grad]
    text_params = [p for n, p in model.student.named_parameters() if not n.startswith("vision_model") and p.requires_grad]
    lr_vision = args.lr * 0.25
    param_groups = [
        {"params": text_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": vision_params, "lr": lr_vision, "weight_decay": 0.01},
    ]
    if args.use_ghfe and model.student_ghfe is not None:
        param_groups.append({"params": model.student_ghfe.parameters(), "lr": args.lr * 1.5, "weight_decay": 0.01})
    optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = max(1, (args.max_train_batches or len(train_loader)) // args.grad_accum)
    total_steps = max(1, steps_per_epoch * max(1, args.epochs))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps,
    )

    effective_batches = args.max_train_batches or len(train_loader)
    rampup_total_batches = max(1, int(args.rampup_epochs * effective_batches))

    best_val_loss = float("inf")
    best_val_composite = -1.0
    history_records = []
    ghfe_meta = {
        "graph_mode": args.graph_mode,
        "append_concept_tokens": args.append_concept_tokens,
        "hidden_dim": args.ghfe_hidden_dim,
        "top_k": args.ghfe_top_k,
    }

    for epoch in range(1, args.epochs + 1):
        model.student.train()
        if model.student_ghfe is not None:
            model.student_ghfe.train()

        total_train_loss = total_sup_loss = total_pseudo_loss = total_cons_loss = total_feat_loss = total_mlc_loss = 0.0
        train_steps_done = 0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            t_step_start = time.time()
            if args.max_train_batches and step > args.max_train_batches:
                break

            global_batch_idx = (epoch - 1) * effective_batches + step
            ramp_factor = gaussian_rampup(global_batch_idx, rampup_total_batches)
            cons_weight = args.consistency_weight * ramp_factor

            amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
            with amp_ctx:
                loss_dict = model.forward_train(
                    pixel_values_student=batch["pixel_values_student"].to(device, non_blocking=pin_mem),
                    pixel_values_teacher=batch["pixel_values_teacher"].to(device, non_blocking=pin_mem),
                    input_ids=batch["input_ids"].to(device, non_blocking=pin_mem),
                    labels=batch["labels"].to(device, non_blocking=pin_mem),
                    is_labeled=batch["is_labeled"].to(device, non_blocking=pin_mem),
                    consistency_weight=cons_weight,
                    pseudo_label_weight=args.pseudo_label_weight,
                    beta_feature=args.beta_feature,
                    disease_labels=batch["disease_labels"].to(device, non_blocking=pin_mem),
                    token_weights=batch["token_weights"].to(device, non_blocking=pin_mem),
                    prompt_input_ids=batch["prompt_input_ids"].to(device, non_blocking=pin_mem),
                    enable_unlabeled_generation=(epoch >= 3 or bool(args.init_checkpoint)),
                )
                loss = loss_dict["loss"] / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_train_loss += loss_dict["loss"].item()
            total_sup_loss += loss_dict["sup_loss"].item()
            total_pseudo_loss += loss_dict["pseudo_loss"].item()
            total_cons_loss += loss_dict["consistency_loss"].item()
            total_feat_loss += loss_dict.get("feature_cons_loss", torch.tensor(0.0)).item()
            total_mlc_loss += loss_dict.get("mlc_loss", torch.tensor(0.0)).item()
            train_steps_done += 1

            is_last_batch = (step == len(train_loader)) or (args.max_train_batches and step == args.max_train_batches)
            if step % args.grad_accum == 0 or is_last_batch:
                all_student_params = list(model.student.parameters()) + (
                    list(model.student_ghfe.parameters()) if model.student_ghfe is not None else []
                )
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_student_params, 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                if args.consistency_weight > 0.0:
                    model.update_teacher()

            t_step_elapsed = time.time() - t_step_start
            if step == 1 or step % 10 == 0 or is_last_batch:
                lr_curr = scheduler.get_last_lr()[0]
                global_train_step += 1
                with open(step_log_file, "a", encoding="utf-8") as f:
                    f.write(
                        f"{global_train_step},{epoch},{step},"
                        f"{loss_dict['loss'].item():.4f},{loss_dict['sup_loss'].item():.4f},"
                        f"{loss_dict['consistency_loss'].item():.4f},"
                        f"{loss_dict.get('feature_cons_loss', torch.tensor(0.0)).item():.4f},"
                        f"{loss_dict.get('mlc_loss', torch.tensor(0.0)).item():.4f},{lr_curr:.3e}\n"
                    )
                print(
                    f"Epoch [{epoch}/{args.epochs}] Step [{step}/{effective_batches}] "
                    f"Loss: {loss_dict['loss'].item():.4f} (Ls: {loss_dict['sup_loss'].item():.4f}, "
                    f"Cons: {loss_dict['consistency_loss'].item():.4f}, MLC: {loss_dict.get('mlc_loss', torch.tensor(0.0)).item():.4f}) "
                    f"[{t_step_elapsed:.1f}s] LR: {lr_curr:.2e}",
                    flush=True,
                )

            del loss, loss_dict, batch
            if (step % 20 == 0 or step == 1) and device.type == "mps":
                torch.mps.empty_cache()

        # Validation
        eval_teacher = args.consistency_weight > 0.0
        val_net = model.teacher if eval_teacher else model.student
        val_ghfe = model.teacher_ghfe if eval_teacher else model.student_ghfe
        val_net.eval()
        if val_ghfe is not None:
            val_ghfe.eval()

        total_val_loss = 0.0
        val_steps_done = 0
        with torch.no_grad():
            for v_step, batch in enumerate(val_loader, start=1):
                if args.max_val_batches and v_step > args.max_val_batches:
                    break
                amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
                with amp_ctx:
                    outputs = model._forward_network(
                        val_net, val_ghfe,
                        pixel_values=batch["pixel_values_teacher"].to(device),
                        input_ids=batch["input_ids"].to(device),
                        labels=batch["labels"].to(device),
                    )
                total_val_loss += outputs.loss.item()
                val_steps_done += 1

        avg_val_loss = total_val_loss / max(1, val_steps_done)
        avg_train_loss = total_train_loss / max(1, train_steps_done)
        avg_sup = total_sup_loss / max(1, train_steps_done)
        avg_cons = total_cons_loss / max(1, train_steps_done)
        avg_feat = total_feat_loss / max(1, train_steps_done)
        avg_mlc = total_mlc_loss / max(1, train_steps_done)

        val_nlg = evaluate_validation_nlg(
            model, val_dataset, processor, device,
            num_eval_samples=args.val_eval_samples, use_teacher=eval_teacher,
        )
        val_composite = val_nlg["val_rouge_l"] + 1.5 * val_nlg["val_bleu_4"] + 0.8 * val_nlg["val_clinical_f1"]

        print(
            f"---> Epoch {epoch} Complete | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val ROUGE-L: {100*val_nlg['val_rouge_l']:.2f}% | Val BLEU-4: {100*val_nlg['val_bleu_4']:.2f}% | "
            f"Val Clinical-F1: {100*val_nlg['val_clinical_f1']:.2f}% | Uniq: {100*val_nlg['val_unique_ratio']:.0f}%",
            flush=True,
        )

        history_records.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "sup_loss": round(avg_sup, 4),
            "cons_loss": round(avg_cons, 4),
            "feat_loss": round(avg_feat, 4),
            "mlc_loss": round(avg_mlc, 4),
            "val_rouge_l": round(val_nlg["val_rouge_l"] * 100, 2),
            "val_bleu_4": round(val_nlg["val_bleu_4"] * 100, 2),
            "val_clinical_f1": round(val_nlg["val_clinical_f1"] * 100, 2),
            "val_unique_ratio": round(val_nlg["val_unique_ratio"] * 100, 1),
            "lr": f"{scheduler.get_last_lr()[0]:.2e}",
        })
        pd.DataFrame(history_records).to_csv(history_file, index=False)

        best_val_loss = min(best_val_loss, avg_val_loss)
        loss_gap = max(0.0, avg_val_loss - best_val_loss)
        overfit_factor = math.exp(-1.5 * loss_gap)
        effective_composite = (val_composite if avg_val_loss < 2.2 else (val_composite * 0.25)) * overfit_factor
        if val_nlg["val_unique_ratio"] < 0.25:
            effective_composite *= 0.1
        if effective_composite > best_val_composite or epoch == 1:
            best_val_composite = effective_composite
            print("[✓] Saving best checkpoint...", flush=True)
            model.student.save_pretrained(best_student_dir)
            processor.save_pretrained(best_student_dir)
            save_teacher_net = model.teacher if eval_teacher else model.student
            save_teacher_net.save_pretrained(best_teacher_dir)
            processor.save_pretrained(best_teacher_dir)
            if args.use_ghfe and model.student_ghfe is not None:
                torch.save(model.student_ghfe.state_dict(), best_student_dir / "ghfe_student.pt")
                save_ghfe_t = model.teacher_ghfe if (eval_teacher and model.teacher_ghfe is not None) else model.student_ghfe
                torch.save(save_ghfe_t.state_dict(), best_teacher_dir / "ghfe_teacher.pt")
                (best_student_dir / "ghfe_config.json").write_text(json.dumps(ghfe_meta, indent=2), encoding="utf-8")
                (best_teacher_dir / "ghfe_config.json").write_text(json.dumps(ghfe_meta, indent=2), encoding="utf-8")

    print(f"[✓] Training Complete! Best Teacher: {best_teacher_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Frontal BLIP-RAMT + ViT-GHFE (SCI Suite)")
    parser.add_argument("--base_model", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--init_checkpoint", type=str, default="", help="Optional warm-start checkpoint (default: empty)")
    parser.add_argument("--output_dir", type=str, default=str(BASE_DIR / "checkpoints_sci" / "pilot"))
    parser.add_argument("--splits_dir", type=str, default=str(BASE_DIR / "data" / "splits_mimic_sci"))
    parser.add_argument("--prompt_prefix", type=str, default="chest x-ray report:")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--ema_alpha", type=float, default=0.99)
    parser.add_argument("--consistency_weight", type=float, default=1.0)
    parser.add_argument("--beta_feature", type=float, default=0.2)
    parser.add_argument("--mlc_weight", type=float, default=0.35)
    parser.add_argument("--rampup_epochs", type=float, default=3.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--unfreeze_vision_layers", type=int, default=4)

    parser.add_argument("--weighted_sampling", action="store_true", default=True)
    parser.add_argument("--no_weighted_sampling", dest="weighted_sampling", action="store_false")
    parser.add_argument("--pathology_multiplier", type=float, default=1.8)
    parser.add_argument("--pathology_token_boost", type=float, default=1.0)

    parser.add_argument("--use_ghfe", action="store_true", default=False, help="Enable ViT-GHFE module (default: False)")
    parser.add_argument("--graph_mode", type=str, choices=["none", "prior", "empirical", "hybrid"], default="hybrid")
    parser.add_argument("--empirical_graph_path", type=str, default="")
    parser.add_argument("--append_concept_tokens", action="store_true", default=True)
    parser.add_argument("--no_append_concept_tokens", dest="append_concept_tokens", action="store_false")
    parser.add_argument("--ghfe_hidden_dim", type=int, default=256)
    parser.add_argument("--ghfe_top_k", type=int, default=14)

    parser.add_argument("--labeled_fraction", type=float, default=None, help="Labeled ratio in (0,1]; overrides unlabeled_fraction")
    parser.add_argument("--unlabeled_fraction", type=float, default=0.75)
    parser.add_argument("--supervised_only", action="store_true", default=False, help="Train ONLY on labeled subset without unlabeled data")
    parser.add_argument("--pseudo_label_weight", type=float, default=0.0)

    parser.add_argument("--clean_frontal_text", action="store_true", default=True)
    parser.add_argument("--no_clean_frontal_text", dest="clean_frontal_text", action="store_false")

    parser.add_argument("--amp", action="store_true", default=False, help="Enable CUDA mixed precision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_eval_samples", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=-1)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", type=int, default=None)
    args = parser.parse_args()
    train_blip_ramt(args)
