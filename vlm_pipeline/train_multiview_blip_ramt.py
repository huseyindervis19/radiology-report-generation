#!/usr/bin/env python3
"""
Multi-View BLIP-RAMT + ViT-GHFE Training Pipeline.
Trains Dual-View (Frontal + Lateral) Chest X-Ray Report Generation with:
  - Cross-View Attention Fusion between Frontal & Lateral projections.
  - ViT-GHFE Medical Knowledge Graph & Continuous Semantic Disease Prior.
  - Mean-Teacher Framework with EMA consistency.
  - Pathology-Weighted Sampling to prevent Normal Template Mode Collapse.
  - Memory-safe Apple Silicon MPS optimization.
"""

import os
import sys
import copy
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from transformers import BlipProcessor, get_linear_schedule_with_warmup

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.multiview_blip_ramt import MultiViewBLIPMeanTeacher


class MultiViewIUXRayDataset(Dataset):
    """
    Dataset loader for paired Frontal and Lateral Chest Radiographs.
    """
    def __init__(
        self,
        csv_path: str,
        prompt_prefix: str = "chest x-ray report:",
    ):
        self.df = pd.read_csv(csv_path)
        self.prompt_prefix = prompt_prefix.strip()

        # Clinical Data Augmentation for Student
        self.student_augment = transforms.Compose([
            transforms.RandomRotation(degrees=4),
            transforms.RandomAffine(degrees=0, translate=(0.02, 0.02), scale=(0.98, 1.02)),
            transforms.ColorJitter(brightness=0.15, contrast=0.25),
            transforms.RandomAutocontrast(p=0.3),
        ])

    def get_sample_weights(self, pathology_multiplier: float = 4.5):
        """Calculates sampling weights to balance normal vs pathological cases."""
        weights = []
        pathology_terms = [
            'cardiomegaly', 'opacity', 'opacities', 'atelectasis', 'effusion',
            'nodule', 'nodules', 'mass', 'edema', 'consolidation', 'pneumonia',
            'pneumothorax', 'fracture', 'scoliosis', 'granuloma', 'thickening',
            'scarring', 'enlarged', 'prominence', 'collapse', 'lesion', 'hernia'
        ]
        for _, row in self.df.iterrows():
            rep = str(row.get('target_report', '')).lower()
            is_neg = any(neg in rep for neg in ['no acute', 'no active', 'normal', 'unremarkable', 'negative'])
            is_path = any(p in rep for p in pathology_terms) and not is_neg
            weights.append(pathology_multiplier if is_path else 1.0)
        return weights

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        f_path = Path(row["frontal_image_path"])
        l_path = Path(row["lateral_image_path"])
        has_dual = bool(row["has_dual_view"])

        # Load Frontal
        try:
            clean_f = Image.open(f_path).convert("RGB")
        except Exception:
            clean_f = Image.new("RGB", (224, 224), color="black")

        # Load Lateral
        try:
            clean_l = Image.open(l_path).convert("RGB") if has_dual else clean_f
        except Exception:
            clean_l = clean_f

        # Student augmented views
        student_f = self.student_augment(clean_f)
        student_l = self.student_augment(clean_l) if has_dual else student_f

        report = str(row.get("target_report", "")).strip()
        full_text = f"{self.prompt_prefix} {report}"

        return clean_f, clean_l, student_f, student_l, has_dual, full_text


def collate_multiview(batch, processor):
    clean_f, clean_l, stud_f, stud_l, has_duals, texts = zip(*batch)

    # Process Teacher images (clean)
    inputs_t_f = processor(images=list(clean_f), return_tensors="pt")
    inputs_t_l = processor(images=list(clean_l), return_tensors="pt")

    # Process Student images (augmented) and texts
    inputs_s_f = processor(images=list(stud_f), return_tensors="pt")
    inputs_s_l = processor(images=list(stud_l), return_tensors="pt")

    text_inputs = processor.tokenizer(
        list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    labels = text_inputs.input_ids.clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100

    return {
        "pixel_values_frontal_teacher": inputs_t_f.pixel_values,
        "pixel_values_lateral_teacher": inputs_t_l.pixel_values,
        "pixel_values_frontal_student": inputs_s_f.pixel_values,
        "pixel_values_lateral_student": inputs_s_l.pixel_values,
        "has_dual_view": torch.tensor(has_duals, dtype=torch.bool),
        "input_ids": text_inputs.input_ids,
        "labels": labels,
    }


def train_multiview(args):
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training Device: {device}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = BlipProcessor.from_pretrained(args.base_model)

    train_csv = Path(args.splits_dir) / "train.csv"
    val_csv = Path(args.splits_dir) / "val.csv"

    print(f"[*] Loading datasets from {args.splits_dir}...", flush=True)
    train_ds = MultiViewIUXRayDataset(str(train_csv))
    val_ds = MultiViewIUXRayDataset(str(val_csv))

    print(f"[*] Train studies: {len(train_ds)}, Val studies: {len(val_ds)}", flush=True)

    # Pathology Weighted Sampler
    if args.weighted_sampling:
        sample_weights = train_ds.get_sample_weights(pathology_multiplier=args.pathology_multiplier)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            collate_fn=lambda b: collate_multiview(b, processor),
            num_workers=0
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_multiview(b, processor),
            num_workers=0
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_multiview(b, processor),
        num_workers=0
    )

    # Initialize Multi-View BLIP Mean-Teacher
    model = MultiViewBLIPMeanTeacher(
        model_name_or_path=args.base_model,
        ema_alpha=args.ema_alpha,
        unfreeze_vision_layers=args.unfreeze_vision_layers,
        use_ghfe=args.use_ghfe,
        ghfe_hidden_dim=args.ghfe_hidden_dim,
        ghfe_top_k=args.ghfe_top_k,
    ).to(device)

    # Optional Initialization from Existing Pre-Trained Weights
    if args.init_checkpoint:
        init_p = Path(args.init_checkpoint)
        if init_p.exists():
            print(f"[*] Warm-starting from existing weights: {init_p}", flush=True)
            # Load BLIP backbone
            state_dict = torch.load(init_p / "pytorch_model.bin", map_location=device) if (init_p / "pytorch_model.bin").exists() else None
            if state_dict is None and (init_p / "model.safetensors").exists():
                from safetensors.torch import load_file
                state_dict = load_file(init_p / "model.safetensors")
            if state_dict is not None:
                model.student.load_state_dict(state_dict, strict=False)
                model.teacher.load_state_dict(state_dict, strict=False)
                print("[✓] Loaded pre-trained BLIP backbone", flush=True)

            # Load GHFE weights if available
            ghfe_f = init_p / "ghfe_student.pt"
            if not ghfe_f.exists():
                ghfe_f = init_p / "ghfe_teacher.pt"
            if ghfe_f.exists() and model.student_ghfe is not None:
                ghfe_st = torch.load(ghfe_f, map_location=device)
                model.student_ghfe.load_state_dict(ghfe_st, strict=False)
                model.teacher_ghfe.load_state_dict(ghfe_st, strict=False)
                print(f"[✓] Loaded pre-trained ViT-GHFE knowledge graph weights from {ghfe_f.name}", flush=True)

            # Load MultiViewFusion weights if available
            fus_f = init_p / "multiview_fusion_student.pt"
            if not fus_f.exists():
                fus_f = init_p / "multiview_fusion_teacher.pt"
            if fus_f.exists():
                fus_st = torch.load(fus_f, map_location=device)
                model.student_fusion.load_state_dict(fus_st, strict=False)
                model.teacher_fusion.load_state_dict(fus_st, strict=False)
                print(f"[✓] Loaded pre-trained MultiViewFusion weights from {fus_f.name}", flush=True)

            # Ensure gate is fully active (1.0) for both student and teacher
            model.student_fusion.gate.data.fill_(1.0)
            model.teacher_fusion.gate.data.fill_(1.0)
            print("[✓] Multi-View Cross-Attention Gate actively set to 1.0", flush=True)

    # Build Pathology Token IDs for weighted clinical loss
    pathology_words = [
        'cardiomegaly', 'enlarged', 'opacity', 'opacities', 'atelectasis',
        'effusion', 'effusions', 'edema', 'consolidation', 'pneumonia',
        'infiltrate', 'infiltrates', 'fracture', 'fractures', 'scoliosis',
        'hernia', 'granuloma', 'granulomas', 'mass', 'masses', 'nodule',
        'nodules', 'scarring', 'thickening', 'prominence', 'collapse',
        'lesion', 'lesions', 'congestive', 'congestion', 'sternotomy'
    ]
    pathology_token_ids = set()
    for w in pathology_words:
        ids = processor.tokenizer.encode(w, add_special_tokens=False)
        pathology_token_ids.update(ids)
    print(f"[*] Clinical Pathology Penalty Active: {len(pathology_token_ids)} tokens weighted at {args.pathology_token_weight}x", flush=True)

    # Optimizers with differential learning rates
    vision_params = [p for p in model.student.vision_model.parameters() if p.requires_grad]
    custom_params = list(model.student_fusion.parameters())
    if model.student_ghfe is not None:
        custom_params += list(model.student_ghfe.parameters())
    text_params = list(model.student.text_decoder.parameters())

    optimizer_grouped_parameters = [
        {"params": vision_params, "lr": args.lr * 0.2},
        {"params": custom_params, "lr": args.lr},
        {"params": text_params, "lr": args.lr},
    ]

    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, weight_decay=1e-4)

    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    best_val_loss = float("inf")
    print(f"\n[*] Starting Multi-View Training: {args.epochs} epochs, {len(train_loader)} batches/epoch", flush=True)
    print("=" * 80, flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, 1):
            p_f_s = batch["pixel_values_frontal_student"].to(device)
            p_l_s = batch["pixel_values_lateral_student"].to(device)
            p_f_t = batch["pixel_values_frontal_teacher"].to(device)
            p_l_t = batch["pixel_values_lateral_teacher"].to(device)
            has_dual = batch["has_dual_view"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            loss, metrics = model(
                pixel_values_frontal_student=p_f_s,
                pixel_values_lateral_student=p_l_s,
                pixel_values_frontal_teacher=p_f_t,
                pixel_values_lateral_teacher=p_l_t,
                has_dual_view=has_dual,
                input_ids=input_ids,
                labels=labels,
                consistency_weight=args.consistency_weight,
                pathology_token_ids=pathology_token_ids,
                pathology_loss_weight=args.pathology_token_weight
            )

            loss = loss / args.grad_accum
            loss.backward()
            epoch_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                model.update_teacher()

            if step % 25 == 0 or step == len(train_loader):
                print(f"Epoch [{epoch}/{args.epochs}] Step [{step}/{len(train_loader)}] Loss: {metrics['total_loss']:.4f} (Sup: {metrics['student_loss']:.4f}, Cons: {metrics['consistency_loss']:.4f})", flush=True)

            if step % 10 == 0 and device.type == "mps":
                torch.mps.empty_cache()

        avg_train_loss = epoch_loss / len(train_loader)

        # Validation Loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                p_f_t = batch["pixel_values_frontal_teacher"].to(device)
                p_l_t = batch["pixel_values_lateral_teacher"].to(device)
                has_dual = batch["has_dual_view"].to(device)
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                teacher_out = model._forward_network(
                    network=model.teacher,
                    fusion_module=model.teacher_fusion,
                    ghfe_module=model.teacher_ghfe,
                    pixel_values_frontal=p_f_t,
                    pixel_values_lateral=p_l_t,
                    has_dual_view=has_dual,
                    input_ids=input_ids,
                    labels=labels,
                )
                if teacher_out.loss is not None:
                    val_loss += teacher_out.loss.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"\n---> Epoch {epoch} Complete | Train Loss: {avg_train_loss:.4f} | Teacher Val Loss: {avg_val_loss:.4f}", flush=True)

        # Save Best Checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(f"[★] New Best Teacher Val Loss: {best_val_loss:.4f}! Saving checkpoints...", flush=True)

            s_dir = out_dir / "best_student"
            t_dir = out_dir / "best_teacher"
            s_dir.mkdir(exist_ok=True, parents=True)
            t_dir.mkdir(exist_ok=True, parents=True)

            # Save student
            model.student.save_pretrained(s_dir)
            processor.save_pretrained(s_dir)
            torch.save(model.student_fusion.state_dict(), s_dir / "multiview_fusion_student.pt")
            if model.student_ghfe is not None:
                torch.save(model.student_ghfe.state_dict(), s_dir / "ghfe_student.pt")

            # Save teacher
            model.teacher.save_pretrained(t_dir)
            processor.save_pretrained(t_dir)
            torch.save(model.teacher_fusion.state_dict(), t_dir / "multiview_fusion_teacher.pt")
            if model.teacher_ghfe is not None:
                torch.save(model.teacher_ghfe.state_dict(), t_dir / "ghfe_teacher.pt")

            print(f"[✓] Best checkpoints successfully saved to {out_dir}", flush=True)

    print("\n" + "=" * 80)
    print(f"MULTI-VIEW TRAINING COMPLETE! Best Val Loss: {best_val_loss:.4f}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Train Multi-View BLIP-RAMT + GHFE on Dual-View IU X-Ray")
    parser.add_argument("--splits_dir", type=str, default="data/splits_multiview")
    parser.add_argument("--output_dir", type=str, default="checkpoints/blip_multiview_ramt")
    parser.add_argument("--base_model", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--init_checkpoint", type=str, default="checkpoints/blip_ghfe_ramt/best_student", help="Warm start from old GHFE model")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--ema_alpha", type=float, default=0.995)
    parser.add_argument("--consistency_weight", type=float, default=0.5)
    parser.add_argument("--unfreeze_vision_layers", type=int, default=3)
    parser.add_argument("--use_ghfe", action="store_true", default=True)
    parser.add_argument("--ghfe_hidden_dim", type=int, default=256)
    parser.add_argument("--ghfe_top_k", type=int, default=14)
    parser.add_argument("--weighted_sampling", action="store_true", default=True)
    parser.add_argument("--pathology_multiplier", type=float, default=4.5)
    parser.add_argument("--pathology_token_weight", type=float, default=6.0, help="Loss multiplier for clinical pathology tokens")
    args = parser.parse_args()

    train_multiview(args)


if __name__ == "__main__":
    main()
