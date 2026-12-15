#!/usr/bin/env python3
"""
Self-Critical Sequence Training (SCST) with Reinforcement Learning for Multi-View BLIP-RAMT + GHFE.
Directly optimizes BLEU-4 and ROUGE-L rewards via Policy Gradient (REINFORCE) with a greedy self-critical baseline.
Stabilized with a mixed Cross-Entropy objective and Mean-Teacher EMA updates.
"""

import os
import sys
import copy
import re
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from transformers import BlipProcessor, get_linear_schedule_with_warmup

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.multiview_blip_ramt import MultiViewBLIPMeanTeacher
from vlm_pipeline.cider_scorer import CiderDScorer


class MultiViewIUXRayDataset(Dataset):
    """Dataset loader for paired Frontal and Lateral Chest Radiographs."""
    def __init__(self, csv_path: str, prompt_prefix: str = "chest x-ray report:"):
        self.df = pd.read_csv(csv_path)
        self.prompt_prefix = prompt_prefix.strip()

    def get_sample_weights(self, pathology_multiplier: float = 3.0):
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
            img_f = Image.open(f_path).convert("RGB")
        except Exception:
            img_f = Image.new("RGB", (224, 224), color="black")

        # Load Lateral
        try:
            img_l = Image.open(l_path).convert("RGB") if has_dual else img_f
        except Exception:
            img_l = img_f

        report = str(row.get("target_report", "")).strip()
        full_text = f"{self.prompt_prefix} {report}"

        return img_f, img_l, has_dual, full_text, report


def collate_scst(batch, processor):
    imgs_f, imgs_l, has_duals, full_texts, raw_reports = zip(*batch)

    inputs_f = processor(images=list(imgs_f), return_tensors="pt")
    inputs_l = processor(images=list(imgs_l), return_tensors="pt")

    prompt = "chest x-ray report:"
    prompt_inputs = processor.tokenizer(
        [prompt] * len(batch),
        return_tensors="pt",
        padding=True
    )

    gt_inputs = processor.tokenizer(
        list(full_texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    labels = gt_inputs.input_ids.clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100

    return {
        "pixel_values_frontal": inputs_f.pixel_values,
        "pixel_values_lateral": inputs_l.pixel_values,
        "has_dual_view": torch.tensor(has_duals, dtype=torch.bool),
        "prompt_input_ids": prompt_inputs.input_ids,
        "prompt_attention_mask": prompt_inputs.attention_mask,
        "gt_input_ids": gt_inputs.input_ids,
        "gt_attention_mask": gt_inputs.attention_mask,
        "labels": labels,
        "ground_truth_reports": list(raw_reports),
    }


def compute_reward(
    hyp_str: str,
    ref_str: str,
    scorer,
    smoother,
    cider_scorer=None,
    w_cider=0.40,
    w_rl=0.30,
    w_b4=0.15,
    w_b1=0.15
) -> float:
    """
    Computes hybrid CIDEr-D + BLEU + ROUGE-L reward.
    CIDEr-D uses corpus-level TF-IDF to reward clinically distinctive disease keywords.
    ROUGE-L ensures syntactic integrity.
    BLEU-1 and BLEU-4 provide lexical and phrase precision.
    """
    hyp_clean = re.sub(r"^chest\s*x\s*[-–—]?\s*ray\s*report\s*:\s*", "", hyp_str, flags=re.IGNORECASE).strip()
    ref_clean = re.sub(r"^chest\s*x\s*[-–—]?\s*ray\s*report\s*:\s*", "", ref_str, flags=re.IGNORECASE).strip()

    hyp_tokens = hyp_clean.lower().split()
    ref_tokens = ref_clean.lower().split()

    if not hyp_tokens:
        return 0.0

    b1 = sentence_bleu([ref_tokens], hyp_tokens, weights=(1.0, 0, 0, 0), smoothing_function=smoother)
    b4 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)
    r_score = scorer.score(ref_clean.lower(), hyp_clean.lower())['rougeL'].fmeasure

    if cider_scorer is not None:
        c_score = cider_scorer.compute_score(hyp_clean, ref_clean)
        return float(w_cider * c_score + w_rl * r_score + w_b4 * b4 + w_b1 * b1)
    else:
        b2 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)
        return float(0.20 * b1 + 0.20 * b2 + 0.30 * b4 + 0.30 * r_score)


def train_scst(args):
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] SCST Training Device: {device}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = BlipProcessor.from_pretrained(args.base_model)
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smoother = SmoothingFunction().method1

    train_csv = Path(args.splits_dir) / "train.csv"
    val_csv = Path(args.splits_dir) / "val.csv"

    print(f"[*] Loading datasets from {args.splits_dir}...", flush=True)
    train_ds = MultiViewIUXRayDataset(str(train_csv))
    val_ds = MultiViewIUXRayDataset(str(val_csv))

    # Precompute CIDEr-D document frequencies
    cider_scorer = None
    if getattr(args, "use_cider", True):
        print(f"[*] Precomputing CIDEr-D corpus n-gram document frequencies ({len(train_ds)} reports)...", flush=True)
        cider_scorer = CiderDScorer(train_ds.df["target_report"].tolist())
        print(f"[✓] CIDEr-D Scorer initialized (Vocab: {len(cider_scorer.df[0])} unigrams, {len(cider_scorer.df[3])} 4-grams)", flush=True)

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
            collate_fn=lambda b: collate_scst(b, processor),
            num_workers=0
        )
        print(f"[*] Weighted Sampling Active (Multiplier: {args.pathology_multiplier}x)", flush=True)
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_scst(b, processor),
            num_workers=0
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_scst(b, processor),
        num_workers=0
    )

    # Initialize MultiViewBLIPMeanTeacher
    model = MultiViewBLIPMeanTeacher(
        model_name_or_path=args.base_model,
        ema_alpha=args.ema_alpha,
        unfreeze_vision_layers=args.unfreeze_vision_layers,
        use_ghfe=args.use_ghfe,
        ghfe_hidden_dim=args.ghfe_hidden_dim,
        ghfe_top_k=args.ghfe_top_k,
    ).to(device)

    # Warm-start weights
    if args.init_checkpoint:
        init_p = Path(args.init_checkpoint)
        if init_p.exists():
            print(f"[*] Warm-starting from: {init_p}", flush=True)
            if (init_p / "model.safetensors").exists():
                from safetensors.torch import load_file
                state_dict = load_file(init_p / "model.safetensors")
            elif (init_p / "pytorch_model.bin").exists():
                state_dict = torch.load(init_p / "pytorch_model.bin", map_location=device)
            else:
                state_dict = None

            if state_dict is not None:
                model.student.load_state_dict(state_dict, strict=False)
                model.teacher.load_state_dict(state_dict, strict=False)
                print("[✓] Loaded pre-trained BLIP backbone", flush=True)

            ghfe_f = init_p / "ghfe_teacher.pt" if (init_p / "ghfe_teacher.pt").exists() else init_p / "ghfe_student.pt"
            if ghfe_f.exists() and model.student_ghfe is not None:
                ghfe_st = torch.load(ghfe_f, map_location=device)
                model.student_ghfe.load_state_dict(ghfe_st, strict=False)
                model.teacher_ghfe.load_state_dict(ghfe_st, strict=False)
                print(f"[✓] Loaded ViT-GHFE from {ghfe_f.name}", flush=True)

            fus_f = init_p / "multiview_fusion_teacher.pt" if (init_p / "multiview_fusion_teacher.pt").exists() else init_p / "multiview_fusion_student.pt"
            if fus_f.exists():
                fus_st = torch.load(fus_f, map_location=device)
                model.student_fusion.load_state_dict(fus_st, strict=False)
                model.teacher_fusion.load_state_dict(fus_st, strict=False)
                print(f"[✓] Loaded MultiViewFusion from {fus_f.name}", flush=True)

            model.student_fusion.gate.data.fill_(1.0)
            model.teacher_fusion.gate.data.fill_(1.0)

    # Freeze earlier vision layers, train fusion, GHFE, and text decoder
    trainable_params = [p for p in model.student.parameters() if p.requires_grad]
    trainable_params += list(model.student_fusion.parameters())
    if model.student_ghfe is not None:
        trainable_params += list(model.student_ghfe.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

    print("\n" + "=" * 80)
    print("STARTING SELF-CRITICAL SEQUENCE TRAINING (SCST) WITH CIDER-D REWARD")
    print(f"RL Weight: {args.rl_weight} | CE Regularizer: {1.0 - args.rl_weight}")
    cider_info = f"{args.cider_weight}*CIDEr-D + 0.30*ROUGE-L + 0.15*BLEU-4 + 0.15*BLEU-1" if getattr(args, "use_cider", True) else "Composite (B1/B2/B4/RL)"
    print(f"Reward: {cider_info} | Epochs: {args.epochs} | LR: {args.lr}")
    print("=" * 80 + "\n", flush=True)

    best_val_reward = -1.0
    pad_token_id = processor.tokenizer.pad_token_id
    sep_token_id = processor.tokenizer.sep_token_id

    for epoch in range(1, args.epochs + 1):
        model.student.train()
        model.student_fusion.train()
        if model.student_ghfe is not None:
            model.student_ghfe.train()

        running_rl_loss = 0.0
        running_ce_loss = 0.0
        running_reward_greedy = 0.0
        running_reward_sample = 0.0
        running_advantage = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, 1):
            pf = batch["pixel_values_frontal"].to(device)
            pl = batch["pixel_values_lateral"].to(device)
            has_dual = batch["has_dual_view"].to(device)
            prompt_ids = batch["prompt_input_ids"].to(device)
            gt_ids = batch["gt_input_ids"].to(device)
            gt_mask = batch["gt_attention_mask"].to(device)
            labels = batch["labels"].to(device)
            gt_reports = batch["ground_truth_reports"]
            bs = pf.size(0)

            # 1. Forward Vision + MultiViewFusion + GHFE
            tokens_f = model.student.vision_model(pixel_values=pf)[0]
            tokens_l = model.student.vision_model(pixel_values=pl)[0]
            fused_tokens = model.student_fusion(tokens_f, tokens_l, has_dual)
            final_tokens = model.student_ghfe(fused_tokens) if model.student_ghfe is not None else fused_tokens
            encoder_attn_mask = torch.ones(final_tokens.size()[:-1], dtype=torch.long, device=device)

            # 2. Greedy Generation (Baseline)
            with torch.no_grad():
                greedy_ids = model.student.text_decoder.generate(
                    input_ids=prompt_ids,
                    encoder_hidden_states=final_tokens,
                    encoder_attention_mask=encoder_attn_mask,
                    do_sample=False,
                    num_beams=1,
                    max_length=args.max_length,
                    min_length=15,
                    eos_token_id=sep_token_id,
                    pad_token_id=pad_token_id
                )

            # 3. Multinomial Sampling Generation (Controlled temperature)
            with torch.no_grad():
                sample_ids = model.student.text_decoder.generate(
                    input_ids=prompt_ids,
                    encoder_hidden_states=final_tokens,
                    encoder_attention_mask=encoder_attn_mask,
                    do_sample=True,
                    top_k=50,
                    top_p=0.90,
                    temperature=0.7,
                    max_length=args.max_length,
                    min_length=15,
                    eos_token_id=sep_token_id,
                    pad_token_id=pad_token_id
                )

            # 4. Decode Texts & Compute Rewards
            greedy_texts = processor.tokenizer.batch_decode(greedy_ids, skip_special_tokens=True)
            sample_texts = processor.tokenizer.batch_decode(sample_ids, skip_special_tokens=True)

            r_greedy_list = []
            r_sample_list = []
            for b in range(bs):
                rg = compute_reward(greedy_texts[b], gt_reports[b], scorer, smoother, cider_scorer=cider_scorer, w_cider=args.cider_weight)
                rs = compute_reward(sample_texts[b], gt_reports[b], scorer, smoother, cider_scorer=cider_scorer, w_cider=args.cider_weight)
                r_greedy_list.append(rg)
                r_sample_list.append(rs)

            r_greedy = torch.tensor(r_greedy_list, dtype=torch.float, device=device)
            r_sample = torch.tensor(r_sample_list, dtype=torch.float, device=device)
            advantage = r_sample - r_greedy  # [B]

            # 5. Compute Log-Probabilities of Sampled Sequences
            sample_attn_mask = (sample_ids != pad_token_id).long()
            decoder_out = model.student.text_decoder(
                input_ids=sample_ids,
                attention_mask=sample_attn_mask,
                encoder_hidden_states=final_tokens,
                encoder_attention_mask=encoder_attn_mask,
                return_dict=True
            )
            logits = decoder_out.logits  # [B, SeqLen, Vocab]

            # Shift logits and tokens for autoregressive likelihood
            shift_logits = logits[:, :-1, :].contiguous()
            shift_tokens = sample_ids[:, 1:].contiguous()
            shift_mask = sample_attn_mask[:, 1:].contiguous()

            # Cross entropy per token (negative log prob)
            token_neg_log_probs = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_tokens.view(-1),
                reduction="none"
            ).view(bs, -1)

            # Length-normalized mean log prob per token (prevents gradient explosion)
            seq_lens = shift_mask.sum(dim=1).clamp(min=1.0)
            mean_log_probs = -(token_neg_log_probs * shift_mask).sum(dim=1) / seq_lens  # [B]

            # Clamped advantage for variance reduction
            adv_clamped = torch.clamp(advantage.detach(), -0.2, 0.2)

            # SCST Policy Gradient Loss: - advantage * mean(log P)
            scst_loss = -(adv_clamped * mean_log_probs).mean()

            # 6. Cross-Entropy Loss on Ground-Truth (Regularizer)
            ce_out = model.student.text_decoder(
                input_ids=gt_ids,
                attention_mask=gt_mask,
                encoder_hidden_states=final_tokens,
                encoder_attention_mask=encoder_attn_mask,
                labels=labels,
                return_dict=True
            )
            ce_loss = ce_out.loss

            # Total Hybrid Loss (CE anchored)
            total_loss = (args.rl_weight * scst_loss + (1.0 - args.rl_weight) * ce_loss) / args.grad_accum
            total_loss.backward()

            running_rl_loss += scst_loss.item()
            running_ce_loss += ce_loss.item()
            running_reward_greedy += r_greedy.mean().item()
            running_reward_sample += r_sample.mean().item()
            running_advantage += advantage.mean().item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                model.update_teacher()

            if step % 25 == 0 or step == len(train_loader):
                avg_rl = running_rl_loss / step
                avg_ce = running_ce_loss / step
                avg_rg = running_reward_greedy / step
                avg_rs = running_reward_sample / step
                avg_adv = running_advantage / step
                print(f"[Epoch {epoch:02d} | Step {step:03d}/{len(train_loader):03d}] "
                      f"RL Loss: {avg_rl:.4f} | CE Loss: {avg_ce:.4f} | "
                      f"R_greedy: {avg_rg:.4f} | R_sample: {avg_rs:.4f} | Adv: {avg_adv:+.4f}", flush=True)

        # Validation Step
        print(f"\n[*] Evaluating Validation Set (Epoch {epoch})...", flush=True)
        model.student.eval()
        model.student_fusion.eval()
        if model.student_ghfe is not None:
            model.student_ghfe.eval()

        val_rewards = []
        with torch.no_grad():
            for val_batch in val_loader:
                v_pf = val_batch["pixel_values_frontal"].to(device)
                v_pl = val_batch["pixel_values_lateral"].to(device)
                v_has_dual = val_batch["has_dual_view"].to(device)
                v_prompt = val_batch["prompt_input_ids"].to(device)
                v_gts = val_batch["ground_truth_reports"]

                # Use Teacher network for evaluation
                v_tf = model.teacher.vision_model(pixel_values=v_pf)[0]
                v_tl = model.teacher.vision_model(pixel_values=v_pl)[0]
                v_fused = model.teacher_fusion(v_tf, v_tl, v_has_dual)
                v_final = model.teacher_ghfe(v_fused) if model.teacher_ghfe is not None else v_fused
                v_mask = torch.ones(v_final.size()[:-1], dtype=torch.long, device=device)

                val_ids = model.teacher.text_decoder.generate(
                    input_ids=v_prompt,
                    encoder_hidden_states=v_final,
                    encoder_attention_mask=v_mask,
                    do_sample=False,
                    num_beams=3,
                    max_length=args.max_length,
                    min_length=15,
                    eos_token_id=sep_token_id,
                    pad_token_id=pad_token_id
                )
                val_texts = processor.tokenizer.batch_decode(val_ids, skip_special_tokens=True)
                for b_idx in range(len(v_gts)):
                    r_val = compute_reward(val_texts[b_idx], v_gts[b_idx], scorer, smoother, cider_scorer=cider_scorer, w_cider=args.cider_weight)
                    val_rewards.append(r_val)

        mean_val_reward = np.mean(val_rewards)
        print(f"[✓] Epoch {epoch:02d} Validation Reward (CIDEr-D + ROUGE-L + BLEU): {mean_val_reward:.4f}", flush=True)

        # Save Best Checkpoint
        if mean_val_reward > best_val_reward:
            best_val_reward = mean_val_reward
            t_dir = out_dir / "best_teacher"
            s_dir = out_dir / "best_student"
            t_dir.mkdir(parents=True, exist_ok=True)
            s_dir.mkdir(parents=True, exist_ok=True)

            model.teacher.save_pretrained(t_dir)
            processor.save_pretrained(t_dir)
            torch.save(model.teacher_fusion.state_dict(), t_dir / "multiview_fusion_teacher.pt")
            if model.teacher_ghfe is not None:
                torch.save(model.teacher_ghfe.state_dict(), t_dir / "ghfe_teacher.pt")

            model.student.save_pretrained(s_dir)
            processor.save_pretrained(s_dir)
            torch.save(model.student_fusion.state_dict(), s_dir / "multiview_fusion_student.pt")
            if model.student_ghfe is not None:
                torch.save(model.student_ghfe.state_dict(), s_dir / "ghfe_student.pt")

            print(f"[★] New Best SCST Checkpoint Saved to {t_dir} (Reward: {best_val_reward:.4f})\n", flush=True)

    print("\n" + "=" * 80)
    print(f"SCST REINFORCEMENT LEARNING COMPLETE! Best Validation Reward: {best_val_reward:.4f}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Self-Critical Sequence Training (SCST) on Multi-View BLIP-RAMT")
    parser.add_argument("--splits_dir", type=str, default="data/splits_multiview")
    parser.add_argument("--output_dir", type=str, default="checkpoints/blip_multiview_scst")
    parser.add_argument("--base_model", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--init_checkpoint", type=str, default="checkpoints/blip_multiview_pathology_focused/best_teacher")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--ema_alpha", type=float, default=0.995)
    parser.add_argument("--rl_weight", type=float, default=0.2, help="Weight for SCST Policy Gradient loss (vs 1-rl_weight for CE)")
    parser.add_argument("--max_length", type=int, default=80)
    parser.add_argument("--unfreeze_vision_layers", type=int, default=3, help="Number of top ViT layers to unfreeze")
    parser.add_argument("--use_ghfe", action="store_true", default=True, help="Enable ViT-GHFE Medical Knowledge Graph")
    parser.add_argument("--ghfe_hidden_dim", type=int, default=256, help="GHFE latent dimension")
    parser.add_argument("--ghfe_top_k", type=int, default=14, help="GHFE top-k graph neighbors")
    parser.add_argument("--weighted_sampling", action="store_true", default=True, help="Enable pathology-weighted sampling")
    parser.add_argument("--pathology_multiplier", type=float, default=3.0, help="Sampling multiplier for pathology cases")
    parser.add_argument("--use_cider", action="store_true", default=True, help="Enable CIDEr-D in SCST reward")
    parser.add_argument("--cider_weight", type=float, default=0.40, help="Weight of CIDEr-D in composite reward (default: 0.40)")
    args = parser.parse_args()

    train_scst(args)


if __name__ == "__main__":
    main()
