"""
Radiology Report Generation Model Architecture.
Wraps Vision-Language Pre-trained models (BLIP) with optional ViT-GHFE
and cleanly separates pure neural generation, non-destructive anatomical
post-processing, and classifier-driven template baseline modes.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from transformers import BlipForConditionalGeneration, BlipProcessor

from vlm_pipeline.vit_ghfe import DEFAULT_DISEASE_NODES, CLINICAL_NODE_PATTERNS

BASE_DIR = Path(__file__).resolve().parent.parent


def get_default_device() -> torch.device:
    """Returns optimal device: CUDA GPU, Apple Silicon MPS, or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_image_path(img_path: Union[str, Path], base_dir: Optional[Path] = None) -> Path:
    """
    Resolves relative paths or stale absolute paths from another workstation
    by checking relative to repo root and standard MIMIC/resized_images locations.
    """
    root = base_dir or BASE_DIR
    p = Path(str(img_path).replace("\\", "/"))
    if p.exists():
        return p
    cand_rel = root / p
    if cand_rel.exists():
        return cand_rel
    for folder in [
        root / "data" / "mimic" / "resized_images" / "256",
        root / "data" / "mimic" / "resized_images",
        root / "data" / "resized_images",
    ]:
        cand = folder / p.name
        if cand.exists():
            return cand
    return cand_rel


_NEUTRAL_FINDING_TEMPLATES = {
    "Support Devices": "support devices are present.",
    "Atelectasis": "atelectasis is noted.",
    "Lung Opacity": "pulmonary opacity is observed.",
    "Edema": "mild pulmonary edema is present.",
    "Consolidation": "focal consolidation is suspected.",
    "Pneumonia": "findings may represent pneumonia.",
    "Pneumothorax": "pneumothorax is suspected.",
    "Pleural Effusion": "pleural effusion is present.",
    "Pleural Other": "pleural thickening or scarring is noted.",
    "Cardiomegaly": "mild cardiomegaly is noted.",
    "Enlarged Cardiomediastinum": "cardiomediastinal widening is noted.",
    "Lung Lesion": "a pulmonary lesion or nodule is suspected.",
    "Fracture": "osseous abnormality or fracture is noted.",
}


def _sentence_category(sent: str) -> int:
    s = sent.lower()
    if any(k in s for k in ("view of the chest", "frontal", "ap ", "pa ", "radiograph of the chest")):
        return 0
    if any(k in s for k in ("tube", "catheter", "pacemaker", "sternotomy", "cabg", "wire", "clip", "device")):
        return 1
    if any(k in s for k in ("lung", "opacity", "opacit", "edema", "congestion", "consolidation", "pneumonia", "atelectas", "volume", "nodule", "lesion", "emphysema")):
        return 2
    if any(k in s for k in ("effusion", "pneumothorax", "costophrenic", "pleural")):
        return 3
    if any(k in s for k in ("heart", "cardio", "mediastin", "hilar", "aort")):
        return 4
    if any(k in s for k in ("fracture", "osseous", "scoliosis", "kyphosis", "degenerative")):
        return 5
    if any(k in s for k in ("no acute", "no evidence of acute", "impression", "unremarkable")):
        return 6
    return 4


def _normalize_single_view_text(text: str) -> str:
    s = re.sub(r"\s+", " ", text or "").strip()
    s = re.sub(
        r"\b(?:pa|ap|frontal|upright)\s+and\s+lateral\s+(?:views?|radiographs?)\s+of\s+the\s+chest(?:\s+(?:were\s+obtained|are\s+provided|provided))?\b",
        "frontal view of the chest",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\btwo\s+(?:ap\s+upright\s+|frontal\s+)?views\s+of\s+the\s+chest\b", "frontal view of the chest", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:pa|ap|frontal)\s+and\s+lateral\b", "frontal", s, flags=re.IGNORECASE)
    s = re.sub(
        r"(?:as\s+compared\s+to|in\s+comparison\s+with|compared\s+(?:to|with))\s+"
        r"(?:the\s+)?(?:prior|previous|earlier)?\s*(?:chest\s+)?(?:radiographs?|studies|study|exams?|films?|x-?rays?)"
        r"(?:\s+(?:from|obtained|dated|of)[^,.;]*)?(?:\s*,|\s+there\s+(?:is|are|has\s+been)|\s*;)?\s*",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\s+", " ", s).strip(" ,;")
    return s


def _mentions_disease_concept(text: str, disease_name: str) -> bool:
    """True if text mentions disease concepts either positively or negatively (avoiding contradictions)."""
    t = text.lower()
    for pat in CLINICAL_NODE_PATTERNS.get(disease_name, []):
        if re.search(pat, t):
            return True
    return False


def apply_anatomical_postproc(
    neural_text: str,
    disease_probs: Optional[list[float]] = None,
    high_conf_threshold: float = 0.72,
    no_finding_gate: float = 0.35,
) -> str:
    """
    Non-destructive anatomical post-processing on top of pure BLIP output:
      1. Strips single-view-inconsistent lateral/prior phrasing without touching findings.
      2. Deduplicates sentences and orders them into standard thoracic anatomical sequence.
      3. Only appends an omitted high-confidence semantic finding (never overwrites or fabricates side/lobe).
    """
    cleaned = _normalize_single_view_text(neural_text)
    raw_sents = [x.strip(" .") for x in re.split(r"[.]+", cleaned) if x.strip(" .")]

    seen = set()
    unique_sents = []
    for s in raw_sents:
        key = re.sub(r"\s+", " ", s.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            unique_sents.append(s)

    if disease_probs is not None and len(disease_probs) == len(DEFAULT_DISEASE_NODES):
        if disease_probs[0] < no_finding_gate:
            for idx, name in enumerate(DEFAULT_DISEASE_NODES[1:], start=1):
                if disease_probs[idx] >= high_conf_threshold and not _mentions_disease_concept(cleaned, name):
                    tmpl = _NEUTRAL_FINDING_TEMPLATES.get(name, "").rstrip(".")
                    if tmpl and tmpl.lower() not in seen:
                        unique_sents.append(tmpl)
                        seen.add(tmpl.lower())

    unique_sents.sort(key=_sentence_category)
    if not unique_sents:
        return cleaned
    return ". ".join(s.strip().rstrip(".") for s in unique_sents) + "."


def generate_template_report(
    disease_probs: list[float],
    thresholds: Optional[dict[str, float]] = None,
) -> str:
    """
    Pure classification-driven frontal-only template baseline (Advisor Item 7).
    Produces anatomically neutral sentences strictly from 14-class sigmoid probabilities.
    """
    thr_map = {
        "No Finding": 0.40,
        "Enlarged Cardiomediastinum": 0.50,
        "Cardiomegaly": 0.50,
        "Lung Opacity": 0.55,
        "Lung Lesion": 0.50,
        "Edema": 0.50,
        "Consolidation": 0.50,
        "Pneumonia": 0.50,
        "Atelectasis": 0.55,
        "Pneumothorax": 0.50,
        "Pleural Effusion": 0.55,
        "Pleural Other": 0.50,
        "Fracture": 0.50,
        "Support Devices": 0.55,
    }
    if thresholds:
        thr_map.update(thresholds)

    if disease_probs[0] >= thr_map["No Finding"]:
        return (
            "frontal view of the chest. the lungs are clear. "
            "there is no pleural effusion or pneumothorax. "
            "the cardiomediastinal silhouette and heart size are normal. "
            "no acute cardiopulmonary process."
        )

    ordered_nodes = [
        "Support Devices", "Atelectasis", "Lung Opacity", "Edema",
        "Consolidation", "Pneumonia", "Lung Lesion",
        "Pleural Effusion", "Pneumothorax", "Pleural Other",
        "Cardiomegaly", "Enlarged Cardiomediastinum", "Fracture",
    ]
    sents = ["frontal view of the chest."]
    any_pos = False
    for name in ordered_nodes:
        j = DEFAULT_DISEASE_NODES.index(name)
        if disease_probs[j] >= thr_map[name]:
            sents.append(_NEUTRAL_FINDING_TEMPLATES[name])
            any_pos = True

    if not any_pos:
        return (
            "frontal view of the chest. the lungs are clear. "
            "there is no pleural effusion or pneumothorax. "
            "the cardiomediastinal silhouette is normal. "
            "no acute cardiopulmonary process."
        )

    if disease_probs[DEFAULT_DISEASE_NODES.index("Pneumothorax")] < thr_map["Pneumothorax"]:
        sents.append("there is no pneumothorax.")
    if disease_probs[DEFAULT_DISEASE_NODES.index("Pleural Effusion")] < thr_map["Pleural Effusion"]:
        sents.append("there is no pleural effusion.")
    if disease_probs[DEFAULT_DISEASE_NODES.index("Cardiomegaly")] < thr_map["Cardiomegaly"]:
        sents.append("heart size is within normal limits.")
    return " ".join(sents)


class RadiologyReportGenerator(nn.Module):
    """
    Vision-Language model for generating clinical findings and impression
    from Chest Radiographs (X-Rays).
    """

    def __init__(
        self,
        model_name_or_path: str = "Salesforce/blip-image-captioning-base",
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.device = device or get_default_device()
        self.model_name_or_path = model_name_or_path

        print(f"[*] Loading model and processor from '{model_name_or_path}'...", flush=True)
        self.processor = BlipProcessor.from_pretrained(model_name_or_path)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name_or_path)

        # Auto-detect Multi-View Fusion weights if present
        self.multiview_fusion = None
        for cand in ["multiview_fusion_student.pt", "multiview_fusion_teacher.pt"]:
            p = Path(model_name_or_path) / cand
            if p.exists():
                print(f"[*] Attaching MultiViewFusion module from '{p.name}'...", flush=True)
                from vlm_pipeline.multiview_fusion import MultiViewFusion
                self.multiview_fusion = MultiViewFusion(dim=self.model.config.vision_config.hidden_size).to(self.device)
                self.multiview_fusion.load_state_dict(torch.load(p, map_location=self.device))
                if abs(self.multiview_fusion.gate.item()) < 0.05:
                    self.multiview_fusion.gate.data.fill_(1.0)
                self.multiview_fusion.eval()
                break

        # Auto-detect ViT-GHFE weights & config if present
        self.ghfe = None
        ckpt_dir = Path(model_name_or_path)
        for cand in ["ghfe_teacher.pt", "ghfe_student.pt"]:
            p = ckpt_dir / cand
            if p.exists():
                print(f"[*] Attaching ViT-GHFE module from '{p.name}'...", flush=True)
                from vlm_pipeline.vit_ghfe import ViTGHFE
                sd = torch.load(p, map_location="cpu")
                cfg_file = ckpt_dir / "ghfe_config.json"
                if cfg_file.exists():
                    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                    graph_mode = cfg.get("graph_mode", "hybrid")
                    append_ct = bool(cfg.get("append_concept_tokens", True))
                    hidden_dim = int(cfg.get("hidden_dim", 256))
                else:
                    graph_mode = "hybrid"
                    append_ct = "concept_to_visual.0.weight" in sd
                    hidden_dim = 256

                self.ghfe = ViTGHFE(
                    visual_dim=self.model.config.vision_config.hidden_size,
                    hidden_dim=hidden_dim,
                    graph_mode=graph_mode,
                    append_concept_tokens=append_ct,
                ).to(self.device)
                self.ghfe.load_state_dict(sd, strict=False)
                self.ghfe.eval()
                break

        self.to(self.device)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        """Forward pass for training and computing language modeling loss."""
        if self.ghfe is not None:
            vision_out = self.model.vision_model(pixel_values=pixel_values.to(self.device))
            fused_tokens = self.ghfe(vision_out[0])
            img_attn_mask = torch.ones(fused_tokens.size()[:-1], dtype=torch.long, device=self.device)
            return self.model.text_decoder(
                input_ids=input_ids.to(self.device) if input_ids is not None else None,
                attention_mask=attention_mask.to(self.device) if attention_mask is not None else None,
                encoder_hidden_states=fused_tokens,
                encoder_attention_mask=img_attn_mask,
                labels=labels.to(self.device) if labels is not None else None,
                return_dict=True,
            )
        return self.model(
            pixel_values=pixel_values.to(self.device),
            input_ids=input_ids.to(self.device) if input_ids is not None else None,
            attention_mask=attention_mask.to(self.device) if attention_mask is not None else None,
            labels=labels.to(self.device) if labels is not None else None,
            return_dict=True,
        )

    def _load_img(self, img_in: Union[Image.Image, torch.Tensor, str, Path]):
        if isinstance(img_in, (str, Path)):
            resolved = resolve_image_path(img_in)
            return Image.open(str(resolved)).convert("RGB")
        elif isinstance(img_in, Image.Image):
            return img_in.convert("RGB")
        return img_in

    @torch.no_grad()
    def predict_with_details(
        self,
        image: Union[Image.Image, torch.Tensor, str, Path],
        image_lateral: Optional[Union[Image.Image, torch.Tensor, str, Path]] = None,
        prompt: Optional[str] = "chest x-ray report:",
        max_length: int = 150,
        min_length: int = 28,
        num_beams: int = 4,
        repetition_penalty: float = 1.12,
        no_repeat_ngram_size: int = 4,
        length_penalty: float = 1.25,
        thresholds: Optional[dict[str, float]] = None,
        return_attention: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        """
        Runs a single forward visual+beam-search pass and returns:
          - raw_neural: unmodified BLIP neural text_decoder output
          - postproc: non-destructive anatomical/consistency post-processed output
          - template_only: pure 14-class classifier template baseline (when GHFE attached)
          - disease_probs: 14-dim sigmoid probabilities (list[float] or None)
        """
        self.eval()
        image = self._load_img(image)
        if image_lateral is not None:
            image_lateral = self._load_img(image_lateral)

        if isinstance(image, Image.Image):
            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            input_ids = inputs.get("input_ids")
            if input_ids is not None:
                input_ids = input_ids.to(self.device)
        else:
            pixel_values = image.to(self.device)
            input_ids = None

        pixel_values_lat = None
        if image_lateral is not None:
            if isinstance(image_lateral, Image.Image):
                pixel_values_lat = self.processor(images=image_lateral, return_tensors="pt")["pixel_values"].to(self.device)
            else:
                pixel_values_lat = image_lateral.to(self.device)

        gen_kwargs = {
            "max_length": max_length,
            "min_length": min_length,
            "num_beams": num_beams,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "length_penalty": length_penalty,
            "early_stopping": True,
            **kwargs,
        }

        disease_probs: Optional[list[float]] = None
        attention_map: Optional[np.ndarray] = None
        if self.multiview_fusion is not None or self.ghfe is not None:
            tokens_f = self.model.vision_model(pixel_values=pixel_values)[0]
            if self.multiview_fusion is not None:
                tokens_l = self.model.vision_model(pixel_values=pixel_values_lat)[0] if pixel_values_lat is not None else tokens_f
                current_tokens = self.multiview_fusion(tokens_f, tokens_l)
            else:
                current_tokens = tokens_f

            if self.ghfe is not None:
                if return_attention:
                    fused_tokens, disease_logits, spatial_attn = self.ghfe(
                        current_tokens, return_logits=True, return_attention=True
                    )
                    patch_attn = spatial_attn[0, 1:, :].detach().float().cpu().numpy()
                    grid_n = int(round(math.sqrt(patch_attn.shape[0])))
                    if grid_n * grid_n == patch_attn.shape[0] and grid_n > 0:
                        attention_map = patch_attn.reshape(grid_n, grid_n, -1)
                else:
                    fused_tokens, disease_logits = self.ghfe(current_tokens, return_logits=True)
                current_tokens = fused_tokens
                disease_probs = [float(x) for x in torch.sigmoid(disease_logits)[0].detach().cpu().tolist()]

            if input_ids is not None:
                decoder_input_ids = input_ids.clone()
                decoder_input_ids[:, 0] = self.model.config.text_config.bos_token_id
                decoder_input_ids = decoder_input_ids[:, :-1]
            else:
                bos_id = self.model.config.text_config.bos_token_id
                decoder_input_ids = torch.LongTensor([[bos_id]]).repeat(pixel_values.shape[0], 1).to(self.device)

            img_attn_mask = torch.ones(current_tokens.size()[:-1], dtype=torch.long, device=self.device)
            generated_ids = self.model.text_decoder.generate(
                input_ids=decoder_input_ids,
                encoder_hidden_states=current_tokens,
                encoder_attention_mask=img_attn_mask,
                eos_token_id=self.model.config.text_config.sep_token_id,
                pad_token_id=self.model.config.text_config.pad_token_id,
                **gen_kwargs,
            )
        else:
            generated_ids = self.model.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                **gen_kwargs,
            )

        decoded = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        raw_neural = re.sub(r"^chest\s*x\s*[-–—]?\s*ray\s*report\s*:\s*", "", decoded, flags=re.IGNORECASE).strip()
        postproc = apply_anatomical_postproc(raw_neural, disease_probs=disease_probs)
        template_only = generate_template_report(disease_probs, thresholds=thresholds) if disease_probs is not None else None

        res: dict[str, Any] = {
            "raw_neural": raw_neural,
            "postproc": postproc,
            "template_only": template_only,
            "disease_probs": disease_probs,
        }
        if return_attention:
            res["attention_map"] = attention_map
            res["image_pil"] = image if isinstance(image, Image.Image) else None
        return res

    @torch.no_grad()
    def generate_report(
        self,
        image: Union[Image.Image, torch.Tensor, str, Path],
        image_lateral: Optional[Union[Image.Image, torch.Tensor, str, Path]] = None,
        prompt: Optional[str] = "chest x-ray report:",
        max_length: int = 150,
        min_length: int = 28,
        num_beams: int = 4,
        repetition_penalty: float = 1.12,
        no_repeat_ngram_size: int = 4,
        length_penalty: float = 1.25,
        generation_mode: str = "neural",
        thresholds: Optional[dict[str, float]] = None,
        **kwargs,
    ) -> str:
        """
        Generates a free-text radiology report.
        generation_mode: 'neural' (default, pure decoder), 'neural_postproc', or 'template_only'.
        """
        out = self.predict_with_details(
            image=image,
            image_lateral=image_lateral,
            prompt=prompt,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            thresholds=thresholds,
            **kwargs,
        )
        if generation_mode == "neural_postproc":
            return out["postproc"]
        if generation_mode == "template_only" and out["template_only"] is not None:
            return out["template_only"]
        return out["raw_neural"]

    def save_pretrained(self, save_directory: str):
        """Saves model, processor, and modular fusion/GHFE weights to directory."""
        os.makedirs(save_directory, exist_ok=True)
        self.model.save_pretrained(save_directory)
        self.processor.save_pretrained(save_directory)
        if self.multiview_fusion is not None:
            torch.save(self.multiview_fusion.state_dict(), Path(save_directory) / "multiview_fusion_student.pt")
        if self.ghfe is not None:
            torch.save(self.ghfe.state_dict(), Path(save_directory) / "ghfe_student.pt")
        print(f"[✓] Model checkpoint saved to '{save_directory}'")

    @classmethod
    def from_pretrained(cls, checkpoint_dir: str, device: Optional[torch.device] = None):
        """Loads a fine-tuned model checkpoint."""
        return cls(model_name_or_path=checkpoint_dir, device=device)
