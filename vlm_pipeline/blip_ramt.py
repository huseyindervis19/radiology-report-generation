"""
BLIP-RAMT Hybrid Architecture (Memory-Optimized for Apple Silicon MPS):
Pretrained Multimodal Vision-Language Model wrapped in the Relation-Aware Mean-Teacher (RAMT) framework.
Implements the full RAMT (Zhang et al., IEEE TMM 2024) semi-supervised formulation:
  1. Progressive ViT Unfreezing for Radiological Feature Discrimination.
  2. Gated Heterogeneous Feature Embedding (ViT-GHFE) with Knowledge-Graph (GCN) & Supervised Semantic MLC branches.
  3. Intermediate Hybrid Feature Consistency Loss (L_I: Token MSE + Relational Gram Correlation across labeled & unlabeled).
  4. Report Token Distribution Consistency Loss (L_R: Temperature-Scaled Soft KL-Divergence on labeled & unlabeled).
  5. Gaussian Sigmoid Ramp-Up schedule lambda(t) = exp(-5 * (1 - t/T)^2) & Adaptive EMA Warmup.
"""

import copy
import math
from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BlipProcessor, BlipForConditionalGeneration

from vlm_pipeline.vit_ghfe import ViTGHFE


class EMATeacherUpdater:
    """Exponential Moving Average (EMA) Teacher weight updater: theta_t = alpha * theta_t + (1 - alpha) * theta_s."""
    def __init__(self, alpha: float = 0.995) -> None:
        self.alpha = float(alpha)

    @torch.no_grad()
    def step(self, student: nn.Module, teacher: nn.Module) -> None:
        for s_param, t_param in zip(student.parameters(), teacher.parameters()):
            if torch.is_floating_point(t_param):
                t_param.mul_(self.alpha).add_(s_param.detach(), alpha=1.0 - self.alpha)
            else:
                t_param.copy_(s_param.detach())
        for s_buf, t_buf in zip(student.buffers(), teacher.buffers()):
            t_buf.copy_(s_buf.detach())
        for param in teacher.parameters():
            param.requires_grad_(False)
        teacher.eval()


def gaussian_rampup(current: float, rampup_length: float) -> float:
    """RAMT Paper Eq. (10): Gaussian ramp-up weight exp(-5 * (1 - t/T)^2)."""
    if rampup_length <= 0:
        return 1.0
    phase = 1.0 - min(max(float(current), 0.0), float(rampup_length)) / float(rampup_length)
    return math.exp(-5.0 * phase * phase)


def compute_hybrid_feature_consistency(
    student_tokens: torch.Tensor,
    teacher_tokens: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    RAMT Intermediate Hybrid Feature Consistency (L_I):
    Combines normalized patch-token MSE with sample/patch relational Gram correlation consistency.
    Operates on both labeled and unlabeled samples in the batch.
    """
    teacher_tokens = teacher_tokens.detach()

    # 1. Layer-normalized token MSE
    s_norm = F.layer_norm(student_tokens, (student_tokens.size(-1),), eps=eps)
    t_norm = F.layer_norm(teacher_tokens, (teacher_tokens.size(-1),), eps=eps)
    loss_mse = F.mse_loss(s_norm, t_norm)

    # 2. Relational Cosine / Gram Correlation Consistency across spatial tokens & disease concepts
    s_unit = F.normalize(s_norm, p=2, dim=-1, eps=eps)
    t_unit = F.normalize(t_norm, p=2, dim=-1, eps=eps)
    s_pool = F.normalize(s_norm.mean(dim=1), p=2, dim=-1, eps=eps)  # [B, D]
    t_pool = F.normalize(t_norm.mean(dim=1), p=2, dim=-1, eps=eps)  # [B, D]
    batch_gram_s = torch.matmul(s_pool, s_pool.transpose(0, 1))     # [B, B]
    batch_gram_t = torch.matmul(t_pool, t_pool.transpose(0, 1))     # [B, B]
    loss_rel = F.mse_loss(batch_gram_s, batch_gram_t) + (1.0 - (s_unit * t_unit).sum(dim=-1).mean())

    return 0.5 * loss_mse + 0.5 * loss_rel


class BLIPMeanTeacher(nn.Module):
    def __init__(
        self,
        model_name_or_path: str = "Salesforce/blip-image-captioning-base",
        ema_alpha: float = 0.99,
        temperature: float = 2.0,
        report_cons_scale: float = 0.15,
        label_smoothing: float = 0.05,
        freeze_vision: bool = False,
        unfreeze_vision_layers: int = 4,
        use_ghfe: bool = False,
        ghfe_hidden_dim: int = 256,
        ghfe_top_k: int = 14,
        graph_mode: str = "hybrid",
        empirical_graph_path: Optional[str] = None,
        append_concept_tokens: bool = True,
        beta_feature: float = 0.2,
        mlc_weight: float = 0.3,
        mlc_pos_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.ema_alpha = ema_alpha
        self.temperature = temperature
        self.report_cons_scale = float(report_cons_scale)
        self.label_smoothing = float(label_smoothing)
        self.use_ghfe = use_ghfe
        self.beta_feature = beta_feature
        self.mlc_weight = mlc_weight
        self.ema_step_count = 0

        print(f"[*] Initializing Student BLIP from '{model_name_or_path}'...", flush=True)
        self.student = BlipForConditionalGeneration.from_pretrained(model_name_or_path)

        if freeze_vision:
            print("[*] Freezing all ViT vision backbone layers...", flush=True)
            self.student.vision_model.requires_grad_(False)
        elif unfreeze_vision_layers > 0:
            print(f"[*] Progressive ViT Tuning: Freezing early layers, unfreezing top {unfreeze_vision_layers} ViT layers + Post-LayerNorm for radiology...", flush=True)
            self.student.vision_model.requires_grad_(False)
            total_layers = len(self.student.vision_model.encoder.layers)
            for i in range(max(0, total_layers - unfreeze_vision_layers), total_layers):
                self.student.vision_model.encoder.layers[i].requires_grad_(True)
            self.student.vision_model.post_layernorm.requires_grad_(True)
        else:
            print("[*] Unfreezing entire ViT vision backbone...", flush=True)
            self.student.vision_model.requires_grad_(True)

        # Optional ViT-GHFE Module (Knowledge Graph + Supervised Semantic MLC Prior)
        if self.use_ghfe:
            print(
                f"[*] Attaching ViT-GHFE (graph_mode={graph_mode}, concept_tokens={append_concept_tokens}, hidden_dim={ghfe_hidden_dim})...",
                flush=True,
            )
            self.student_ghfe = ViTGHFE(
                visual_dim=self.student.config.vision_config.hidden_size,
                hidden_dim=ghfe_hidden_dim,
                top_k=ghfe_top_k,
                graph_mode=graph_mode,
                empirical_graph_path=empirical_graph_path,
                append_concept_tokens=append_concept_tokens,
            )
            ckpt_dir = Path(model_name_or_path)
            if ckpt_dir.exists() and ckpt_dir.is_dir():
                for cand in ["ghfe_teacher.pt", "ghfe_student.pt"]:
                    if (ckpt_dir / cand).exists():
                        print(f"[*] Warm-starting ViT-GHFE weights from '{ckpt_dir / cand}'...", flush=True)
                        self.student_ghfe.load_state_dict(torch.load(ckpt_dir / cand, map_location="cpu"), strict=False)
                        break

            self.teacher_ghfe = copy.deepcopy(self.student_ghfe)
            for param in self.teacher_ghfe.parameters():
                param.requires_grad_(False)
            self.teacher_ghfe.eval()
        else:
            self.student_ghfe = None
            self.teacher_ghfe = None

        print("[*] Cloning Student to create EMA Teacher BLIP...", flush=True)
        self.teacher = copy.deepcopy(self.student)
        for param in self.teacher.parameters():
            param.requires_grad_(False)
        self.teacher.eval()

        self.ema_updater = EMATeacherUpdater(alpha=ema_alpha)

        # Positive class weights for 14-node Multi-Label Classification
        if mlc_pos_weight is not None:
            pos_w = mlc_pos_weight.float().clone()
        else:
            pos_w = torch.tensor([1.0] + [3.5] * 13, dtype=torch.float32)
        self.register_buffer("mlc_pos_weight", pos_w)

    def update_teacher(self):
        """
        Updates Teacher weights using adaptive Mean-Teacher EMA warmup:
          alpha_t = min(ema_alpha, 1 - 1 / (step + 1))
        This ensures the Teacher rapidly sheds raw COCO initialization in Epoch 1
        and then stabilizes at ema_alpha (0.995) as training progresses.
        """
        self.ema_step_count += 1
        effective_alpha = min(self.ema_alpha, 1.0 - 1.0 / (self.ema_step_count + 1.0))
        updater = EMATeacherUpdater(alpha=effective_alpha)
        updater.step(self.student, self.teacher)
        if self.use_ghfe and self.student_ghfe is not None and self.teacher_ghfe is not None:
            updater.step(self.student_ghfe, self.teacher_ghfe)

    def _encode_visual(
        self,
        network: BlipForConditionalGeneration,
        ghfe_module: Optional[ViTGHFE],
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Extracts hybrid visual tokens and optional 14-class disease logits."""
        vision_out = network.vision_model(pixel_values=pixel_values)
        raw_tokens = vision_out[0]  # [B, 577, 768]
        if ghfe_module is not None:
            fused_tokens, disease_logits = ghfe_module(raw_tokens, return_logits=True)
            return fused_tokens, disease_logits
        return raw_tokens, None

    def _forward_network(
        self,
        network: BlipForConditionalGeneration,
        ghfe_module: Optional[ViTGHFE],
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ):
        """Forward pass through ViT, optional GHFE module, and Cross-Attention Text Decoder."""
        fused_tokens, disease_logits = self._encode_visual(network, ghfe_module, pixel_values)
        enc_attn_mask = torch.ones(fused_tokens.size()[:-1], dtype=torch.long, device=fused_tokens.device)
        if attention_mask is None:
            pad_id = network.config.text_config.pad_token_id if hasattr(network.config, "text_config") else 0
            attention_mask = (input_ids != pad_id).long()
        decoder_out = network.text_decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=fused_tokens,
            encoder_attention_mask=enc_attn_mask,
            labels=labels,
            return_dict=True
        )
        if return_features:
            return decoder_out, fused_tokens, disease_logits
        return decoder_out

    def _compute_weighted_sup_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        token_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes autoregressive Cross-Entropy loss with optional pathology token boosting.
        """
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        vocab_size = shift_logits.size(-1)

        per_token_loss = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
            label_smoothing=self.label_smoothing,
        ).view(shift_labels.shape)

        valid_mask = (shift_labels != -100).float()
        if token_weights is not None:
            shift_weights = token_weights[:, 1:].contiguous() * valid_mask
            return (per_token_loss * shift_weights).sum() / shift_weights.sum().clamp(min=1.0)
        return (per_token_loss * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

    def _compute_kl_consistency(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """RAMT Report Consistency (L_R): Shifted, temperature-scaled KL divergence over valid target tokens."""
        T = self.temperature
        shift_s = student_logits[:, :-1, :].contiguous()
        shift_t = teacher_logits[:, :-1, :].detach().contiguous()
        shift_labels = labels[:, 1:].contiguous()
        mask = (shift_labels != -100).unsqueeze(-1)
        student_log_probs = F.log_softmax(shift_s / T, dim=-1)
        teacher_probs = F.softmax(shift_t / T, dim=-1)
        kl = F.kl_div(student_log_probs, teacher_probs, reduction="none")
        masked_kl = (kl * mask).sum() / mask.sum().clamp(min=1)
        return masked_kl * (T * T) * self.report_cons_scale

    def forward_train(
        self,
        pixel_values_student: torch.Tensor,
        pixel_values_teacher: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        is_labeled: Optional[torch.Tensor] = None,
        consistency_weight: float = 1.0,
        pseudo_label_weight: float = 0.0,
        beta_feature: Optional[float] = None,
        disease_labels: Optional[torch.Tensor] = None,
        token_weights: Optional[torch.Tensor] = None,
        prompt_input_ids: Optional[torch.Tensor] = None,
        enable_unlabeled_generation: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Full RAMT Semi-Supervised Forward Pass:
          L_total = L_S + alpha_mlc * L_MLC + lambda(t) * (L_R + beta * L_I)
        """
        device = pixel_values_student.device
        beta = self.beta_feature if beta_feature is None else beta_feature
        pad_id = self.student.config.text_config.pad_token_id if hasattr(self.student.config, "text_config") else 0

        # Ensure input_ids[:, 0] is always bos_token_id (30522) so training & generation prefixes match 100%
        bos_id = self.student.config.text_config.bos_token_id
        input_ids = input_ids.clone()
        input_ids[:, 0] = bos_id

        # 1. Encode Visual + Hybrid GHFE Features for Student (and Teacher when consistency > 0)
        student_tokens, student_disease_logits = self._encode_visual(
            self.student, self.student_ghfe, pixel_values_student
        )
        need_teacher = consistency_weight > 0.0
        if need_teacher:
            with torch.no_grad():
                self.teacher.eval()
                if self.teacher_ghfe is not None:
                    self.teacher_ghfe.eval()
                teacher_tokens, teacher_disease_logits = self._encode_visual(
                    self.teacher, self.teacher_ghfe, pixel_values_teacher
                )
            feature_loss = compute_hybrid_feature_consistency(student_tokens, teacher_tokens)
        else:
            teacher_tokens, teacher_disease_logits = None, None
            feature_loss = torch.tensor(0.0, device=device)

        # 3. Auxiliary Multi-Label Classification Loss (L_MLC) for Semantic Prior Grounding
        mlc_loss = torch.tensor(0.0, device=device)
        if student_disease_logits is not None and self.mlc_weight > 0.0:
            if disease_labels is not None:
                lab_mask = is_labeled if is_labeled is not None else torch.ones(student_tokens.size(0), dtype=torch.bool, device=device)
                if lab_mask.any():
                    mlc_sup = F.binary_cross_entropy_with_logits(
                        student_disease_logits[lab_mask],
                        disease_labels[lab_mask].to(device),
                        pos_weight=self.mlc_pos_weight
                    )
                    mlc_loss = mlc_loss + mlc_sup
            if need_teacher and teacher_disease_logits is not None:
                s_prob = torch.sigmoid(student_disease_logits)
                t_prob = torch.sigmoid(teacher_disease_logits.detach())
                mlc_loss = mlc_loss + 0.5 * min(1.0, float(consistency_weight)) * F.mse_loss(s_prob, t_prob)

        # Mode A: Fully Labeled Batch
        if is_labeled is None or is_labeled.all():
            enc_attn_mask = torch.ones(student_tokens.size()[:-1], dtype=torch.long, device=device)
            dec_attn_mask = (input_ids != pad_id).long()
            student_outputs = self.student.text_decoder(
                input_ids=input_ids,
                attention_mask=dec_attn_mask,
                encoder_hidden_states=student_tokens,
                encoder_attention_mask=enc_attn_mask,
                labels=labels,
                return_dict=True
            )
            sup_loss = self._compute_weighted_sup_loss(student_outputs.logits, labels, token_weights)
            pseudo_loss = torch.tensor(0.0, device=device)

            if need_teacher:
                with torch.no_grad():
                    teacher_outputs = self.teacher.text_decoder(
                        input_ids=input_ids,
                        attention_mask=dec_attn_mask,
                        encoder_hidden_states=teacher_tokens,
                        encoder_attention_mask=enc_attn_mask,
                        labels=None,
                        return_dict=True
                    )
                report_cons_loss = self._compute_kl_consistency(
                    student_outputs.logits, teacher_outputs.logits, labels
                )
                consistency_loss = report_cons_loss + beta * feature_loss
            else:
                report_cons_loss = torch.tensor(0.0, device=device)
                consistency_loss = torch.tensor(0.0, device=device)

            total_loss = sup_loss + self.mlc_weight * mlc_loss + consistency_weight * consistency_loss

            return {
                "loss": total_loss,
                "sup_loss": sup_loss,
                "pseudo_loss": pseudo_loss,
                "consistency_loss": consistency_loss,
                "report_cons_loss": report_cons_loss,
                "feature_cons_loss": feature_loss,
                "mlc_loss": mlc_loss,
            }

        # Mode B: Semi-Supervised Batch (Mix of Labeled & Unlabeled Samples)
        labeled_mask = is_labeled
        unlabeled_mask = ~is_labeled

        sup_loss = torch.tensor(0.0, device=device)
        report_cons_labeled = torch.tensor(0.0, device=device)

        # B.1: Labeled Samples -> Supervised Report Loss (L_S) + Labeled Report Consistency (L_R)
        if labeled_mask.any():
            s_tok_lab = student_tokens[labeled_mask]
            t_tok_lab = teacher_tokens[labeled_mask]
            inp_lab = input_ids[labeled_mask]
            lbl_lab = labels[labeled_mask]
            tw_lab = token_weights[labeled_mask] if token_weights is not None else None
            enc_attn_lab = torch.ones(s_tok_lab.size()[:-1], dtype=torch.long, device=device)
            dec_attn_lab = (inp_lab != pad_id).long()

            labeled_student_out = self.student.text_decoder(
                input_ids=inp_lab,
                attention_mask=dec_attn_lab,
                encoder_hidden_states=s_tok_lab,
                encoder_attention_mask=enc_attn_lab,
                labels=lbl_lab,
                return_dict=True
            )
            sup_loss = self._compute_weighted_sup_loss(labeled_student_out.logits, lbl_lab, tw_lab)

            with torch.no_grad():
                labeled_teacher_out = self.teacher.text_decoder(
                    input_ids=inp_lab,
                    attention_mask=dec_attn_lab,
                    encoder_hidden_states=t_tok_lab,
                    encoder_attention_mask=enc_attn_lab,
                    labels=None,
                    return_dict=True
                )
            report_cons_labeled = self._compute_kl_consistency(
                labeled_student_out.logits, labeled_teacher_out.logits, lbl_lab
            )

        # B.2: Unlabeled Samples -> Soft KL Consistency (L_R) once Teacher is warmed up
        pseudo_loss = torch.tensor(0.0, device=device)
        report_cons_unlabeled = torch.tensor(0.0, device=device)

        if unlabeled_mask.any() and enable_unlabeled_generation and consistency_weight > 0.25:
            s_tok_unlab = student_tokens[unlabeled_mask]
            t_tok_unlab = teacher_tokens[unlabeled_mask]
            n_unlab = s_tok_unlab.size(0)
            enc_attn_unlab = torch.ones(s_tok_unlab.size()[:-1], dtype=torch.long, device=device)

            with torch.no_grad():
                if prompt_input_ids is not None:
                    gen_prompt = prompt_input_ids[:n_unlab].clone().to(device)
                    gen_prompt[:, 0] = bos_id
                    if gen_prompt.size(1) > 1 and (gen_prompt[:, -1] == self.teacher.config.text_config.sep_token_id).all():
                        gen_prompt = gen_prompt[:, :-1]
                else:
                    gen_prompt = torch.full((n_unlab, 1), bos_id, dtype=torch.long, device=device)

                pseudo_generated_ids = self.teacher.text_decoder.generate(
                    input_ids=gen_prompt,
                    encoder_hidden_states=t_tok_unlab,
                    encoder_attention_mask=enc_attn_unlab,
                    eos_token_id=self.teacher.config.text_config.sep_token_id,
                    pad_token_id=pad_id,
                    max_length=min(96, input_ids.shape[1]),
                    min_length=25,
                    num_beams=1,
                    do_sample=False,
                    repetition_penalty=1.12,
                    no_repeat_ngram_size=4,
                )
                prompt_len = gen_prompt.size(1)
                pseudo_labels = pseudo_generated_ids.clone()
                pseudo_labels[:, :prompt_len] = -100
                pseudo_labels[pseudo_labels == pad_id] = -100
                dec_attn_unlab = (pseudo_generated_ids != pad_id).long()
                sep_id = self.teacher.config.text_config.sep_token_id
                cleaned_seqs = [
                    tuple(t for t in seq[prompt_len:].tolist() if t not in (pad_id, sep_id))
                    for seq in pseudo_generated_ids
                ]
                mean_uniq = sum(len(set(seq)) for seq in cleaned_seqs) / max(1, n_unlab)
                distinct_reports = len(set(cleaned_seqs))
                min_distinct = 1 if n_unlab < 2 else max(2, int(math.ceil(0.40 * n_unlab)))

            if mean_uniq >= 8.0 and distinct_reports >= min_distinct and (pseudo_labels != -100).any():
                with torch.no_grad():
                    unlabeled_teacher_out = self.teacher.text_decoder(
                        input_ids=pseudo_generated_ids,
                        attention_mask=dec_attn_unlab,
                        encoder_hidden_states=t_tok_unlab,
                        encoder_attention_mask=enc_attn_unlab,
                        labels=None,
                        return_dict=True
                    )

                unlabeled_student_out = self.student.text_decoder(
                    input_ids=pseudo_generated_ids,
                    attention_mask=dec_attn_unlab,
                    encoder_hidden_states=s_tok_unlab,
                    encoder_attention_mask=enc_attn_unlab,
                    labels=pseudo_labels if pseudo_label_weight > 0.0 else None,
                    return_dict=True
                )
                if pseudo_label_weight > 0.0 and unlabeled_student_out.loss is not None:
                    pseudo_loss = unlabeled_student_out.loss
                report_cons_unlabeled = self._compute_kl_consistency(
                    unlabeled_student_out.logits, unlabeled_teacher_out.logits, pseudo_labels
                )

        report_cons_loss = report_cons_labeled + report_cons_unlabeled
        consistency_loss = report_cons_loss + beta * feature_loss
        total_loss = (
            sup_loss
            + self.mlc_weight * mlc_loss
            + consistency_weight * (consistency_loss + pseudo_label_weight * pseudo_loss)
        )

        return {
            "loss": total_loss,
            "sup_loss": sup_loss,
            "pseudo_loss": pseudo_loss,
            "consistency_loss": consistency_loss,
            "report_cons_loss": report_cons_loss,
            "feature_cons_loss": feature_loss,
            "mlc_loss": mlc_loss,
        }

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        use_teacher: bool = True,
        **kwargs
    ) -> torch.Tensor:
        """Generates token sequence using Teacher (default) or Student model with optional GHFE."""
        network = self.teacher if use_teacher else self.student
        ghfe_module = self.teacher_ghfe if use_teacher else self.student_ghfe

        if ghfe_module is not None:
            vision_out = network.vision_model(pixel_values=pixel_values)
            raw_tokens = vision_out[0]
            fused_tokens = ghfe_module(raw_tokens)
            image_attention_mask = torch.ones(fused_tokens.size()[:-1], dtype=torch.long, device=fused_tokens.device)

            batch_size = pixel_values.shape[0]
            input_ids = kwargs.pop("input_ids", None)
            attention_mask = kwargs.pop("attention_mask", None)

            if isinstance(input_ids, list):
                input_ids = torch.LongTensor(input_ids).to(pixel_values.device)
            elif input_ids is None:
                decoder_input_ids = getattr(network, "decoder_input_ids", network.config.text_config.bos_token_id)
                input_ids = (
                    torch.LongTensor([[decoder_input_ids, network.config.text_config.eos_token_id]])
                    .repeat(batch_size, 1)
                    .to(pixel_values.device)
                )
            else:
                input_ids = input_ids.clone().to(pixel_values.device)

            input_ids[:, 0] = network.config.text_config.bos_token_id
            attention_mask = attention_mask[:, :-1] if attention_mask is not None else None

            kwargs.setdefault("repetition_penalty", 1.15)
            kwargs.setdefault("min_length", 18)

            return network.text_decoder.generate(
                input_ids=input_ids[:, :-1],
                eos_token_id=network.config.text_config.sep_token_id,
                pad_token_id=network.config.text_config.pad_token_id,
                attention_mask=attention_mask,
                encoder_hidden_states=fused_tokens,
                encoder_attention_mask=image_attention_mask,
                **kwargs
            )
        else:
            return network.generate(pixel_values=pixel_values, **kwargs)
