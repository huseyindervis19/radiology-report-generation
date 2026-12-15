"""
Multi-View BLIP-RAMT Architecture (Frontal + Lateral Dual-View Chest X-Rays).
Wraps BLIP in a Mean-Teacher framework with:
  1. Dual-View Cross-Attention Visual Fusion (Frontal + Lateral).
  2. ViT-GHFE Medical Knowledge Graph & Semantic Disease Embedding.
  3. Exponential Moving Average (EMA) Teacher updates for stable representation learning.
  4. Clinical Augmentations and Weighted Sampling.
"""

import copy
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BlipProcessor, BlipForConditionalGeneration

from vlm_pipeline.blip_ramt import EMATeacherUpdater
from vlm_pipeline.vit_ghfe import ViTGHFE
from vlm_pipeline.multiview_fusion import MultiViewFusion


class MultiViewBLIPMeanTeacher(nn.Module):
    """
    Multi-View Hybrid BLIP-RAMT + GHFE Mean-Teacher Network.
    Processes both Frontal (PA/AP) and Lateral Chest X-Rays simultaneously.
    """
    def __init__(
        self,
        model_name_or_path: str = "Salesforce/blip-image-captioning-base",
        ema_alpha: float = 0.995,
        temperature: float = 2.0,
        freeze_vision: bool = False,
        unfreeze_vision_layers: int = 3,
        use_ghfe: bool = True,
        ghfe_hidden_dim: int = 256,
        ghfe_top_k: int = 14,
        fusion_dropout: float = 0.1,
    ):
        super().__init__()
        self.ema_alpha = ema_alpha
        self.temperature = temperature
        self.use_ghfe = use_ghfe

        print(f"[*] Initializing Multi-View Student BLIP from '{model_name_or_path}'...", flush=True)
        self.student = BlipForConditionalGeneration.from_pretrained(model_name_or_path)

        # ViT Layer Tuning
        if freeze_vision:
            print("[*] Freezing all ViT vision backbone layers...", flush=True)
            self.student.vision_model.requires_grad_(False)
        elif unfreeze_vision_layers > 0:
            print(f"[*] Progressive ViT Tuning: Freezing early layers, unfreezing top {unfreeze_vision_layers} ViT layers + Post-LayerNorm...", flush=True)
            self.student.vision_model.requires_grad_(False)
            total_layers = len(self.student.vision_model.encoder.layers)
            for i in range(total_layers - unfreeze_vision_layers, total_layers):
                self.student.vision_model.encoder.layers[i].requires_grad_(True)
            self.student.vision_model.post_layernorm.requires_grad_(True)
        else:
            print("[*] Unfreezing entire ViT vision backbone...", flush=True)
            self.student.vision_model.requires_grad_(True)

        hidden_size = self.student.config.vision_config.hidden_size

        # Multi-View Fusion Modules (Student & Teacher)
        print("[*] Attaching Multi-View Cross-Attention Fusion Module (Frontal + Lateral)...", flush=True)
        self.student_fusion = MultiViewFusion(dim=hidden_size, dropout=fusion_dropout)
        self.teacher_fusion = copy.deepcopy(self.student_fusion)
        for param in self.teacher_fusion.parameters():
            param.requires_grad_(False)
        self.teacher_fusion.eval()

        # ViT-GHFE Modules (Student & Teacher)
        if self.use_ghfe:
            print(f"[*] Attaching ViT-GHFE Module (14-Node Knowledge Graph & Continuous Semantic Prior)...", flush=True)
            self.student_ghfe = ViTGHFE(
                visual_dim=hidden_size,
                hidden_dim=ghfe_hidden_dim,
                top_k=ghfe_top_k
            )
            self.teacher_ghfe = copy.deepcopy(self.student_ghfe)
            for param in self.teacher_ghfe.parameters():
                param.requires_grad_(False)
            self.teacher_ghfe.eval()
        else:
            self.student_ghfe = None
            self.teacher_ghfe = None

        # EMA Teacher BLIP Backbone
        print("[*] Initializing EMA Teacher BLIP Backbone...", flush=True)
        self.teacher = copy.deepcopy(self.student)
        for param in self.teacher.parameters():
            param.requires_grad_(False)
        self.teacher.eval()

        self.ema_updater = EMATeacherUpdater(alpha=ema_alpha)

    def update_teacher(self):
        """Updates Teacher weights (BLIP backbone + Fusion + GHFE) using Exponential Moving Average."""
        self.ema_updater.step(self.student, self.teacher)
        self.ema_updater.step(self.student_fusion, self.teacher_fusion)
        if self.use_ghfe and self.student_ghfe is not None and self.teacher_ghfe is not None:
            self.ema_updater.step(self.student_ghfe, self.teacher_ghfe)

    def _forward_network(
        self,
        network: BlipForConditionalGeneration,
        fusion_module: MultiViewFusion,
        ghfe_module: Optional[ViTGHFE],
        pixel_values_frontal: torch.Tensor,
        pixel_values_lateral: torch.Tensor,
        has_dual_view: Optional[torch.Tensor],
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        """Forward pass through ViT (Frontal + Lateral), Multi-View Fusion, GHFE, and Text Decoder."""
        # 1. Encode Frontal
        out_f = network.vision_model(pixel_values=pixel_values_frontal)
        tokens_f = out_f[0]  # [B, 577, 768]

        # 2. Encode Lateral
        out_l = network.vision_model(pixel_values=pixel_values_lateral)
        tokens_l = out_l[0]  # [B, 577, 768]

        # 3. Multi-View Cross-Attention Fusion
        fused_tokens = fusion_module(
            tokens_frontal=tokens_f,
            tokens_lateral=tokens_l,
            has_dual_view=has_dual_view
        )

        # 4. ViT-GHFE Knowledge Graph & Semantic Embedding
        if ghfe_module is not None:
            final_tokens = ghfe_module(fused_tokens)
        else:
            final_tokens = fused_tokens

        # 5. Cross-Attention Text Decoder
        encoder_attn_mask = torch.ones(
            final_tokens.size()[:-1],
            dtype=torch.long,
            device=final_tokens.device
        )

        return network.text_decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=final_tokens,
            encoder_attention_mask=encoder_attn_mask,
            labels=labels,
            return_dict=True
        )

    def forward(
        self,
        pixel_values_frontal_student: torch.Tensor,
        pixel_values_lateral_student: torch.Tensor,
        pixel_values_frontal_teacher: torch.Tensor,
        pixel_values_lateral_teacher: torch.Tensor,
        has_dual_view: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        is_labeled: Optional[torch.Tensor] = None,
        consistency_weight: float = 0.5,
        pathology_token_ids: Optional[set] = None,
        pathology_loss_weight: float = 6.0,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Forward pass computing supervised loss + Mean-Teacher consistency regularization.
        Supports Pathology Token Weighting to heavily penalize missing diagnostic findings.
        """
        # Student forward pass
        student_outputs = self._forward_network(
            network=self.student,
            fusion_module=self.student_fusion,
            ghfe_module=self.student_ghfe,
            pixel_values_frontal=pixel_values_frontal_student,
            pixel_values_lateral=pixel_values_lateral_student,
            has_dual_view=has_dual_view,
            input_ids=input_ids,
            labels=labels,
        )

        if pathology_token_ids is not None:
            logits = student_outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            shift_weights = torch.ones_like(shift_labels, dtype=torch.float, device=shift_labels.device)
            for tid in pathology_token_ids:
                shift_weights[shift_labels == tid] = pathology_loss_weight

            loss_fct = nn.CrossEntropyLoss(reduction="none")
            token_losses = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            active_mask = (shift_labels.view(-1) != -100)
            valid_weights = shift_weights.view(-1)[active_mask]
            valid_losses = token_losses[active_mask]
            student_loss = (valid_losses * valid_weights).sum() / (valid_weights.sum() + 1e-8)
        else:
            student_loss = student_outputs.loss

        # Teacher forward pass (no gradients)
        with torch.no_grad():
            teacher_outputs = self._forward_network(
                network=self.teacher,
                fusion_module=self.teacher_fusion,
                ghfe_module=self.teacher_ghfe,
                pixel_values_frontal=pixel_values_frontal_teacher,
                pixel_values_lateral=pixel_values_lateral_teacher,
                has_dual_view=has_dual_view,
                input_ids=input_ids,
                labels=labels,
            )

        # Consistency loss between student and teacher token distributions
        s_logits = student_outputs.logits / self.temperature
        t_logits = teacher_outputs.logits / self.temperature

        active_mask = (labels != -100).unsqueeze(-1)
        s_log_probs = F.log_softmax(s_logits, dim=-1)
        t_probs = F.softmax(t_logits, dim=-1)

        kl_div = F.kl_div(s_log_probs, t_probs, reduction='none')
        masked_kl = (kl_div * active_mask).sum() / (active_mask.sum() + 1e-8)
        consistency_loss = masked_kl * (self.temperature ** 2)

        total_loss = student_loss + (consistency_weight * consistency_loss)

        metrics = {
            "total_loss": total_loss.item(),
            "student_loss": student_loss.item(),
            "consistency_loss": consistency_loss.item(),
            "teacher_loss": teacher_outputs.loss.item() if teacher_outputs.loss is not None else 0.0
        }
        return total_loss, metrics
