"""
Standalone Phase-2 Training Pipeline: Semi-Supervised CIDEr-D + Clinical Entity SCST
for Single-View Frontal BLIP-RAMT + ViT-GHFE Architecture.

Reference:
  - Zhang et al., IEEE TMM 2024: "Semi-Supervised Medical Report Generation via Graph-Guided Hybrid Feature Consistency"
  - Rennie et al., CVPR 2017: "Self-Critical Sequence Training for Image Captioning"

What this script does (separate from Phase-1 `vlm_pipeline/train_blip_ramt.py`):
  1. Loads the trained Phase-1 Teacher & Student checkpoints (`checkpoints/blip_ramt_kaggle_frontal_semisup/best_teacher`).
  2. Builds corpus-level TF-IDF document frequencies from labeled training reports for fast CIDEr-D reward computation.
  3. Optimizes the Student model via Self-Critical Sequence Training (REINFORCE with Greedy Baseline)
     using a composite reward:
       Reward = 0.55 * CIDEr-D + 0.25 * BLEU-4 + 0.20 * Negation-Aware 14-Disease Clinical F1 - 0.15 * RepetitionPenalty
  4. Anchors generation fluency with a 0.25 Teacher-Forced Cross-Entropy + Semi-Supervised Hybrid Feature Consistency loss
     and updates the Teacher via EMA (`alpha=0.999`).
  5. Saves the best Phase-2 model to a dedicated directory (`checkpoints/blip_frontal_scst_cider/best_teacher`).
"""

import os
import sys
import math
import time
import argparse
from pathlib import Path
from collections import Counter
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import BlipProcessor, get_linear_schedule_with_warmup
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from vlm_pipeline.blip_ramt import BLIPMeanTeacher
from vlm_pipeline.train_blip_ramt import (
    DualViewIUXRayDataset,
    collate_dual_views,
    evaluate_validation_nlg,
    build_pathology_token_set,
    compute_clinical_entity_f1,
    clean_generated_report,
)


class FastCiderD:
    """
    Fast corpus-level CIDEr-D scorer (Vedantam et al., CVPR 2015) with Gaussian length penalty.
    Precomputes n-gram (n=1..4) document frequencies across all reference training reports.
    """
    def __init__(self, references: list[str], n: int = 4, sigma: float = 6.0):
        self.n = n
        self.sigma = sigma
        self.doc_freq = [Counter() for _ in range(n)]
        self.num_docs = max(1, len(references))

        for ref in references:
            tokens = clean_generated_report(ref.lower()).split()
            for k in range(1, n + 1):
                ngrams = set(
                    tuple(tokens[i : i + k])
                    for i in range(max(0, len(tokens) - k + 1))
                )
                for ng in ngrams:
                    self.doc_freq[k - 1][ng] += 1

    def _tfidf_vec(self, tokens: list[str], k: int) -> tuple[dict, float]:
        counts = Counter(
            tuple(tokens[i : i + k])
            for i in range(max(0, len(tokens) - k + 1))
        )
        total = sum(counts.values())
        if total == 0:
            return {}, 0.0
        vec = {}
        norm_sq = 0.0
        for ng, cnt in counts.items():
            tf = cnt / total
            df = self.doc_freq[k - 1].get(ng, 0)
            idf = math.log(float(self.num_docs) / max(1.0, float(df)))
            val = tf * idf
            vec[ng] = val
            norm_sq += val * val
        return vec, math.sqrt(norm_sq)

    def score_single(self, pred: str, ref: str) -> float:
        pred_tokens = clean_generated_report(pred.lower()).split()
        ref_tokens = clean_generated_report(ref.lower()).split()
        if not pred_tokens or not ref_tokens:
            return 0.0

        len_diff = len(pred_tokens) - len(ref_tokens)
        length_penalty = math.exp(-(len_diff ** 2) / (2.0 * (self.sigma ** 2)))

        total_sim = 0.0
        for k in range(1, self.n + 1):
            v_p, norm_p = self._tfidf_vec(pred_tokens, k)
            v_r, norm_r = self._tfidf_vec(ref_tokens, k)
            if norm_p == 0.0 or norm_r == 0.0:
                continue
            dot = sum(val * v_r.get(ng, 0.0) for ng, val in v_p.items())
            cos = dot / (norm_p * norm_r + 1e-8)
            total_sim += cos * length_penalty

        return (10.0 * total_sim / self.n) / 4.0


def compute_composite_scst_reward(
    pred_text: str,
    ref_text: str,
    cider_scorer: FastCiderD,
    chencherry: SmoothingFunction,
) -> float:
    """
    Composite reward combining CIDEr-D, BLEU-4, 14-Disease Clinical Entity F1,
    and an explicit n-gram repetition penalty.
    """
    pred_clean = clean_generated_report(pred_text)
    ref_clean = clean_generated_report(ref_text)
    pred_tokens = pred_clean.lower().split()
    ref_tokens = ref_clean.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0

    cider_val = cider_scorer.score_single(pred_clean, ref_clean)
    b4_val = float(
        sentence_bleu(
            [ref_tokens],
            pred_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=chencherry.method1,
        )
    )
    clin_f1 = compute_clinical_entity_f1(pred_clean, ref_clean)

    if len(pred_tokens) >= 6:
        trigrams = [tuple(pred_tokens[i : i + 3]) for i in range(len(pred_tokens) - 2)]
        unique_ratio = len(set(trigrams)) / max(1, len(trigrams))
        rep_penalty = max(0.0, 1.0 - unique_ratio)
    else:
        rep_penalty = 0.5

    return 0.55 * cider_val + 0.25 * b4_val + 0.20 * clin_f1 - 0.15 * rep_penalty


def load_phase1_checkpoint(ramt_model: BLIPMeanTeacher, init_checkpoint: str, device: torch.device):
    """Loads Phase-1 Teacher and Student weights into BLIPMeanTeacher."""
    ckpt_path = Path(init_checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = BASE_DIR / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Phase-1 checkpoint not found at: {ckpt_path}")

    student_ckpt_path = ckpt_path.parent / "best_student"
    if not student_ckpt_path.exists():
        student_ckpt_path = ckpt_path

    print(f"[*] Loading Phase-1 Teacher from: {ckpt_path}", flush=True)
    print(f"[*] Loading Phase-1 Student from: {student_ckpt_path}", flush=True)

    for target_net, src_dir in [(ramt_model.teacher, ckpt_path), (ramt_model.student, student_ckpt_path)]:
        if (src_dir / "model.safetensors").exists():
            from safetensors.torch import load_file
            sd = load_file(src_dir / "model.safetensors")
            target_net.load_state_dict(sd, strict=False)
        elif (src_dir / "pytorch_model.bin").exists():
            sd = torch.load(src_dir / "pytorch_model.bin", map_location="cpu")
            target_net.load_state_dict(sd, strict=False)

    ghfe_teacher_pt = ckpt_path / "ghfe_teacher.pt"
    ghfe_student_pt = student_ckpt_path / "ghfe_student.pt"
    if ramt_model.teacher_ghfe is not None and ghfe_teacher_pt.exists():
        ramt_model.teacher_ghfe.load_state_dict(
            torch.load(ghfe_teacher_pt, map_location="cpu"), strict=False
        )
        print("    [+] Loaded Teacher ViT-GHFE weights.", flush=True)
    if ramt_model.student_ghfe is not None:
        if ghfe_student_pt.exists():
            ramt_model.student_ghfe.load_state_dict(
                torch.load(ghfe_student_pt, map_location="cpu"), strict=False
            )
            print("    [+] Loaded Student ViT-GHFE weights.", flush=True)
        elif ghfe_teacher_pt.exists():
            ramt_model.student_ghfe.load_state_dict(
                torch.load(ghfe_teacher_pt, map_location="cpu"), strict=False
            )

    for param in ramt_model.teacher.parameters():
        param.requires_grad = False
    if ramt_model.teacher_ghfe is not None:
        for param in ramt_model.teacher_ghfe.parameters():
            param.requires_grad = False

    ramt_model.to(device)


def save_phase2_checkpoint(ramt_model: BLIPMeanTeacher, processor: BlipProcessor, output_dir: str):
    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = BASE_DIR / out_path
    best_teacher_dir = out_path / "best_teacher"
    best_student_dir = out_path / "best_student"
    best_teacher_dir.mkdir(parents=True, exist_ok=True)
    best_student_dir.mkdir(parents=True, exist_ok=True)

    ramt_model.teacher.save_pretrained(str(best_teacher_dir))
    ramt_model.student.save_pretrained(str(best_student_dir))
    processor.save_pretrained(str(best_teacher_dir))
    processor.save_pretrained(str(best_student_dir))

    if ramt_model.teacher_ghfe is not None:
        torch.save(ramt_model.teacher_ghfe.state_dict(), best_teacher_dir / "ghfe_teacher.pt")
    if ramt_model.student_ghfe is not None:
        torch.save(ramt_model.student_ghfe.state_dict(), best_student_dir / "ghfe_student.pt")


def train_frontal_scst(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print("=====================================================================================", flush=True)
    print("[*] STANDALONE PHASE-2: FRONTAL SEMI-SUPERVISED CIDEr-D + CLINICAL ENTITY SCST", flush=True)
    print("=====================================================================================", flush=True)
    print(f"[*] Device: {device}", flush=True)

    if args.train_csv:
        train_csv = Path(args.train_csv)
        if not train_csv.is_absolute():
            train_csv = BASE_DIR / train_csv
    else:
        splits_root = Path(args.splits_dir)
        if not splits_root.is_absolute():
            splits_root = BASE_DIR / splits_root
        train_csv = splits_root / "train.csv"

    if args.val_csv:
        val_csv = Path(args.val_csv)
        if not val_csv.is_absolute():
            val_csv = BASE_DIR / val_csv
    else:
        splits_root = Path(args.splits_dir)
        if not splits_root.is_absolute():
            splits_root = BASE_DIR / splits_root
        val_csv = splits_root / "val.csv"

    # Support both --labeled_ratio and --unlabeled_fraction
    unlabeled_frac = args.unlabeled_fraction
    if args.labeled_ratio is not None:
        unlabeled_frac = max(0.0, min(1.0, 1.0 - args.labeled_ratio))

    processor = BlipProcessor.from_pretrained(args.base_model)
    pathology_token_ids = build_pathology_token_set(processor.tokenizer)
    pad_token_id = processor.tokenizer.pad_token_id or 0
    eos_token_id = processor.tokenizer.sep_token_id or 102

    print(f"[*] Loading Training Data: {train_csv} (Unlabeled Fraction: {unlabeled_frac:.0%})", flush=True)
    train_dataset = DualViewIUXRayDataset(
        str(train_csv),
        prompt_prefix=args.prompt_prefix,
        unlabeled_fraction=unlabeled_frac,
        is_train=True,
    )
    val_dataset = DualViewIUXRayDataset(
        str(val_csv),
        prompt_prefix=args.prompt_prefix,
        unlabeled_fraction=0.0,
        is_train=False,
    )

    sample_weights = train_dataset.get_sample_weights(
        pathology_multiplier=args.pathology_multiplier
    )
    train_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=0,
        collate_fn=lambda b: collate_dual_views(b, processor, pathology_token_ids, args.pathology_token_boost),
    )

    ramt_model = BLIPMeanTeacher(
        model_name_or_path=args.base_model,
        ema_alpha=args.ema_alpha,
        temperature=args.temperature,
        unfreeze_vision_layers=args.unfreeze_vision_layers,
        use_ghfe=args.use_ghfe,
        ghfe_hidden_dim=args.ghfe_hidden_dim,
        ghfe_top_k=args.ghfe_top_k,
        beta_feature=args.beta_feature,
        mlc_weight=args.mlc_weight,
    )
    load_phase1_checkpoint(ramt_model, args.init_checkpoint, device)

    # Build CIDEr-D Reference Scorer from labeled training reports
    labeled_refs = [
        str(train_dataset.df.iloc[i].get("target_report", ""))
        for i, m in enumerate(train_dataset.is_labeled)
        if m
    ]
    cider_scorer = FastCiderD(labeled_refs)
    chencherry = SmoothingFunction()
    print(f"[*] Initialized CIDEr-D TF-IDF Scorer over {len(labeled_refs)} labeled reference reports.", flush=True)

    # Evaluate initial Phase-1 Teacher before SCST updates
    init_nlg = evaluate_validation_nlg(
        ramt_model,
        val_dataset.df,
        processor,
        device,
        num_eval_samples=args.val_eval_samples,
    )
    best_composite = (
        0.55 * init_nlg["val_rouge_l"]
        + 0.30 * init_nlg["val_bleu_4"]
        + 0.15 * init_nlg["val_clinical_f1"]
    )
    print(
        f"[*] Phase-1 Starting Teacher Val Metrics -> "
        f"ROUGE-L: {init_nlg['val_rouge_l']*100:.2f}% | "
        f"BLEU-4: {init_nlg['val_bleu_4']*100:.2f}% | "
        f"Clinical-F1: {init_nlg['val_clinical_f1']*100:.2f}% | "
        f"Composite: {best_composite*100:.2f}%",
        flush=True,
    )

    # Save initial baseline into Phase-2 output dir so best_teacher is always populated
    save_phase2_checkpoint(ramt_model, processor, args.output_dir)

    step_log_file = BASE_DIR / "outputs" / "metrics" / "training" / "blip_frontal_scst_steps.csv"
    step_log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(step_log_file, "w", encoding="utf-8") as f:
        f.write("global_step,epoch,step,rl_loss,anchor_loss,total_loss,avg_reward,avg_advantage,lr\n")
    global_scst_step = 0

    scst_params = [
        p
        for p in list(ramt_model.student.parameters())
        + (list(ramt_model.student_ghfe.parameters()) if ramt_model.student_ghfe is not None else [])
        if p.requires_grad
    ]
    optimizer = torch.optim.AdamW(scst_params, lr=args.scst_lr, weight_decay=1e-4)
    steps_per_epoch = min(len(train_loader), args.max_train_batches)
    total_steps = max(1, (steps_per_epoch // args.grad_accum) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(5, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    prompt_ids_single = processor(text=args.prompt_prefix, return_tensors="pt").input_ids.to(device)
    dec_bos_id = ramt_model.student.config.text_config.bos_token_id or 30522
    prompt_ids_single[:, 0] = dec_bos_id
    if prompt_ids_single.size(1) > 2:
        prompt_ids_single = prompt_ids_single[:, :-1]
    prompt_len = prompt_ids_single.size(1)

    history = []

    for epoch in range(1, args.epochs + 1):
        ramt_model.student.train()
        if ramt_model.student_ghfe is not None:
            ramt_model.student_ghfe.train()
        optimizer.zero_grad()
        running_reward = 0.0
        running_adv = 0.0
        valid_steps = 0

        for step, batch in enumerate(train_loader, start=1):
            t_step_start = time.time()
            if step > args.max_train_batches:
                break

            pv_s = batch["pixel_values_student"].to(device)
            pv_t = batch["pixel_values_teacher"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            is_labeled = batch["is_labeled"].to(device)
            disease_labels = batch["disease_labels"].to(device)
            token_weights = batch["token_weights"].to(device)
            prompt_input_ids = batch["prompt_input_ids"].to(device)
            raw_reports = batch["raw_reports"]

            bsz = pv_s.size(0)
            prompt_ids = prompt_ids_single.expand(bsz, -1).contiguous()

            # 1. Extract visual embeddings (with gradients for Student, no_grad for Teacher)
            vision_outputs_s = ramt_model.student.vision_model(pixel_values=pv_s, return_dict=True)
            image_embeds_s = vision_outputs_s.last_hidden_state
            if ramt_model.student_ghfe is not None:
                image_embeds_s = ramt_model.student_ghfe(image_embeds_s)
            image_atts_s = torch.ones(image_embeds_s.size()[:-1], dtype=torch.long, device=device)

            with torch.no_grad():
                vision_outputs_t = ramt_model.teacher.vision_model(pixel_values=pv_t, return_dict=True)
                image_embeds_t = vision_outputs_t.last_hidden_state
                if ramt_model.teacher_ghfe is not None:
                    image_embeds_t = ramt_model.teacher_ghfe(image_embeds_t)
                image_atts_t = torch.ones(image_embeds_t.size()[:-1], dtype=torch.long, device=device)

                # Greedy baseline generation from Student
                ramt_model.student.eval()
                greedy_ids = ramt_model.student.text_decoder.generate(
                    input_ids=prompt_ids,
                    encoder_hidden_states=image_embeds_s.detach(),
                    encoder_attention_mask=image_atts_s,
                    max_length=args.gen_max_length,
                    min_length=12,
                    num_beams=1,
                    do_sample=False,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                )

                # Multinomial sampled generation for REINFORCE exploration
                sampled_ids = ramt_model.student.text_decoder.generate(
                    input_ids=prompt_ids,
                    encoder_hidden_states=image_embeds_s.detach(),
                    encoder_attention_mask=image_atts_s,
                    max_length=args.gen_max_length,
                    min_length=12,
                    do_sample=True,
                    top_k=30,
                    top_p=0.90,
                    temperature=0.85,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                )

                # For unlabeled samples, Teacher generates pseudo-reference target
                if (~is_labeled).any():
                    teacher_pseudo_ids = ramt_model.teacher.text_decoder.generate(
                        input_ids=prompt_ids,
                        encoder_hidden_states=image_embeds_t,
                        encoder_attention_mask=image_atts_t,
                        max_length=args.gen_max_length,
                        min_length=12,
                        num_beams=1,
                        do_sample=False,
                        repetition_penalty=1.2,
                        no_repeat_ngram_size=3,
                        eos_token_id=eos_token_id,
                        pad_token_id=pad_token_id,
                    )
                    teacher_pseudo_texts = processor.batch_decode(
                        teacher_pseudo_ids, skip_special_tokens=True
                    )
                else:
                    teacher_pseudo_texts = [""] * bsz

                ramt_model.student.train()

            greedy_texts = processor.batch_decode(greedy_ids, skip_special_tokens=True)
            sampled_texts = processor.batch_decode(sampled_ids, skip_special_tokens=True)

            # 2. Compute per-sample rewards & advantages
            advantages = []
            sample_weights_rl = []
            for i in range(bsz):
                if is_labeled[i]:
                    ref_t = raw_reports[i]
                    w_i = 1.0
                else:
                    ref_t = teacher_pseudo_texts[i]
                    w_i = args.pseudo_label_weight

                r_sample = compute_composite_scst_reward(
                    sampled_texts[i], ref_t, cider_scorer, chencherry
                )
                r_greedy = compute_composite_scst_reward(
                    greedy_texts[i], ref_t, cider_scorer, chencherry
                )
                advantages.append(r_sample - r_greedy)
                sample_weights_rl.append(w_i)
                running_reward += r_sample
                running_adv += (r_sample - r_greedy)
                valid_steps += 1

            adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)
            weight_tensor = torch.tensor(sample_weights_rl, dtype=torch.float32, device=device)

            # 3. Forward pass on sampled sequences to obtain token log-probabilities
            sampled_mask = (sampled_ids != pad_token_id).long()
            dec_out = ramt_model.student.text_decoder(
                input_ids=sampled_ids,
                attention_mask=sampled_mask,
                encoder_hidden_states=image_embeds_s,
                encoder_attention_mask=image_atts_s,
                return_dict=True,
            )
            logits = dec_out.logits[:, :-1, :]
            target_tokens = sampled_ids[:, 1:]
            log_probs = F.log_softmax(logits, dim=-1)
            selected_log_probs = log_probs.gather(2, target_tokens.unsqueeze(-1)).squeeze(-1)

            gen_mask = (target_tokens != pad_token_id).float()
            if prompt_len > 1:
                gen_mask[:, : prompt_len - 1] = 0.0

            seq_log_prob = (selected_log_probs * gen_mask).sum(dim=1) / gen_mask.sum(dim=1).clamp(min=1.0)
            rl_loss = -(weight_tensor * adv_tensor.detach() * seq_log_prob).mean()

            # 4. Anchor with 0.25 * Supervised CE + Semi-Supervised Hybrid Consistency Loss
            anchor_out = ramt_model.forward_train(
                pixel_values_student=pv_s,
                pixel_values_teacher=pv_t,
                input_ids=input_ids,
                labels=labels,
                is_labeled=is_labeled,
                consistency_weight=args.consistency_weight,
                pseudo_label_weight=args.pseudo_label_weight,
                beta_feature=args.beta_feature,
                disease_labels=disease_labels,
                token_weights=token_weights,
                prompt_input_ids=prompt_input_ids,
                enable_unlabeled_generation=False,
            )

            total_loss = (0.75 * rl_loss + 0.25 * anchor_out["loss"]) / args.grad_accum
            total_loss.backward()

            if step % args.grad_accum == 0 or step == steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(scst_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                ramt_model.update_teacher()

            t_step_elapsed = time.time() - t_step_start
            if step == 1 or step % 5 == 0 or step == steps_per_epoch:
                global_scst_step += 1
                avg_r = running_reward / max(1, valid_steps)
                avg_a = running_adv / max(1, valid_steps)
                lr_curr = scheduler.get_last_lr()[0]
                steps_remaining = steps_per_epoch - step
                eta_sec = int(steps_remaining * t_step_elapsed)
                eta_str = f"{eta_sec // 60}d {eta_sec % 60}s"
                with open(step_log_file, "a", encoding="utf-8") as f:
                    f.write(
                        f"{global_scst_step},{epoch},{step},"
                        f"{rl_loss.item():.4f},{anchor_out['loss'].item():.4f},"
                        f"{total_loss.item() * args.grad_accum:.4f},"
                        f"{avg_r:.4f},{avg_a:.4f},{lr_curr:.3e}\n"
                    )
                print(
                    f"  [SCST Epoch {epoch}/{args.epochs} | Step {step}/{steps_per_epoch}] "
                    f"RL Loss: {rl_loss.item():.4f} | Anchor: {anchor_out['loss'].item():.4f} | "
                    f"Reward: {avg_r:.4f} | [{t_step_elapsed:.1f}s/adım | Kalan: {eta_str}]",
                    flush=True,
                )

            if (step % 10 == 0 or step == 1) and torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # End of SCST Epoch Evaluation
        val_nlg = evaluate_validation_nlg(
            ramt_model,
            val_dataset.df,
            processor,
            device,
            num_eval_samples=args.val_eval_samples,
        )
        comp = (
            0.55 * val_nlg["val_rouge_l"]
            + 0.30 * val_nlg["val_bleu_4"]
            + 0.15 * val_nlg["val_clinical_f1"]
        )
        avg_epoch_reward = running_reward / max(1, valid_steps)
        print(
            f"---> [SCST Epoch {epoch} Summary] "
            f"Avg Reward: {avg_epoch_reward:.4f} | "
            f"Val ROUGE-L: {val_nlg['val_rouge_l']*100:.2f}% | "
            f"Val BLEU-4: {val_nlg['val_bleu_4']*100:.2f}% | "
            f"Val Clinical-F1: {val_nlg['val_clinical_f1']*100:.2f}% | "
            f"Composite: {comp*100:.2f}%",
            flush=True,
        )

        history.append(
            {
                "epoch": epoch,
                "avg_reward": round(avg_epoch_reward, 4),
                "val_rouge_l": round(val_nlg["val_rouge_l"] * 100, 2),
                "val_bleu_4": round(val_nlg["val_bleu_4"] * 100, 2),
                "val_clinical_f1": round(val_nlg["val_clinical_f1"] * 100, 2),
                "val_composite": round(comp * 100, 2),
            }
        )
        os.makedirs(BASE_DIR / "outputs" / "metrics" / "training", exist_ok=True)
        pd.DataFrame(history).to_csv(
            BASE_DIR / "outputs" / "metrics" / "training" / "blip_frontal_scst_history.csv",
            index=False,
        )

        if comp > best_composite:
            best_composite = comp
            print(
                f"     [★] New Best Phase-2 SCST Teacher! "
                f"(ROUGE-L: {val_nlg['val_rouge_l']*100:.2f}%, BLEU-4: {val_nlg['val_bleu_4']*100:.2f}%, "
                f"Clinical-F1: {val_nlg['val_clinical_f1']*100:.2f}%) -> Saving to {args.output_dir}",
                flush=True,
            )
            save_phase2_checkpoint(ramt_model, processor, args.output_dir)

    print("\n=====================================================================================", flush=True)
    print(f"[✓] PHASE-2 SCST COMPLETE! Best Composite Score: {best_composite*100:.2f}%", flush=True)
    print(f"[✓] Saved Phase-2 Teacher Checkpoint: {args.output_dir}/best_teacher", flush=True)
    print("=====================================================================================", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Standalone Phase-2 Semi-Supervised CIDEr-D + Clinical Entity SCST for Frontal BLIP-RAMT"
    )
    parser.add_argument("--base_model", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default=str(BASE_DIR / "checkpoints" / "blip_ramt_mimic_frontal_semisup" / "best_teacher"),
        help="Path to the trained Phase-1 Teacher checkpoint directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(BASE_DIR / "checkpoints" / "blip_ramt_mimic_frontal_scst"),
        help="Separate directory to save Phase-2 SCST checkpoints (does not overwrite Phase-1).",
    )
    parser.add_argument(
        "--splits_dir",
        type=str,
        default=str(BASE_DIR / "data" / "splits_mimic_frontal"),
        help="Splits directory containing train.csv, val.csv, test.csv",
    )
    parser.add_argument("--train_csv", type=str, default=None, help="Explicit path to train.csv")
    parser.add_argument("--val_csv", type=str, default=None, help="Explicit path to val.csv")
    parser.add_argument("--labeled_ratio", type=float, default=None, help="Ratio of labeled samples (e.g. 0.30 for 30%% labeled)")
    parser.add_argument("--prompt_prefix", type=str, default="chest x-ray report:")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--scst_lr", "--lr", dest="scst_lr", type=float, default=5e-6, help="Learning rate for SCST (supports both --scst_lr and --lr)")
    parser.add_argument("--ema_alpha", type=float, default=0.999)
    parser.add_argument("--consistency_weight", type=float, default=1.0)
    parser.add_argument("--beta_feature", type=float, default=0.2)
    parser.add_argument("--mlc_weight", type=float, default=0.35)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--unfreeze_vision_layers", type=int, default=4)
    parser.add_argument("--use_ghfe", action="store_true", default=True)
    parser.add_argument("--ghfe_hidden_dim", type=int, default=256)
    parser.add_argument("--ghfe_top_k", type=int, default=14)
    parser.add_argument("--unlabeled_fraction", type=float, default=0.70)
    parser.add_argument("--pseudo_label_weight", type=float, default=0.35)
    parser.add_argument("--pathology_multiplier", type=float, default=2.2)
    parser.add_argument("--pathology_token_boost", type=float, default=1.5)
    parser.add_argument(
        "--gen_max_length",
        type=int,
        default=78,
        help="Max tokens during SCST rollouts (78 covers >98%% of IU X-Ray reports while running 2x faster).",
    )
    parser.add_argument(
        "--max_train_batches",
        type=int,
        default=150,
        help="Max batches per SCST epoch so each RL epoch finishes in ~8-10 minutes.",
    )
    parser.add_argument("--val_eval_samples", type=int, default=40)

    args = parser.parse_args()
    train_frontal_scst(args)
