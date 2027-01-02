"""
ViT-GHFE: Gated Heterogeneous Feature Embedding for Vision Transformers.
Adapts RAMT's Graph and Semantic feature fusion branches to Vision Transformer patch sequences:
  - Branch 1 (Visual): ViT-Base/16 patch tokens (B, 577, 768).
  - Branch 2 (Graph): 14-Node Clinical Knowledge Graph (GCN) cross-attended with ViT tokens.
  - Branch 3 (Semantic): 14-Disease Multi-Label Classification prior cross-attended with ViT tokens.
  - Gated Fusion (GHFE): Sigmoid gating mechanism fusing visual, graph, and semantic features.
"""

from __future__ import annotations
import os
import re
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_DISEASE_NODES = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
    "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices"
]

CLINICAL_NODE_PATTERNS = {
    "Enlarged Cardiomediastinum": [
        r"\benlarged cardiomediastin", r"\bwidened mediastin", r"\bmediastinal widening\b",
        r"\btortuous aorta\b", r"\batherosclerotic\b", r"\baortic calcific", r"\bunfolded aorta\b"
    ],
    "Cardiomegaly": [
        r"\bcardiomegaly\b", r"\bcardiac enlargement\b", r"\benlarged heart\b",
        r"\bheart size is enlarged\b", r"\bcardiac silhouette is (?:mildly |moderately |markedly )?enlarged\b",
        r"\bcardiomediastinal silhouette is enlarged\b", r"\benlarged cardiomediastinal\b",
        r"\bupper limits of normal\b"
    ],
    "Lung Opacity": [
        r"\bopacity\b", r"\bopacities\b", r"\bairspace disease\b", r"\binfiltrat",
        r"\binterstitial markings\b", r"\bhyperinflat", r"\bhyperexpand", r"\bemphysema",
        r"\bbronchovascular\b", r"\bperibronchial\b"
    ],
    "Lung Lesion": [
        r"\bnodule\b", r"\bnodular\b", r"\bnodules\b", r"\bmass\b", r"\blesion\b",
        r"\bgranuloma", r"\bcalcified\b", r"\bcalcification\b", r"\bcystic\b"
    ],
    "Edema": [
        r"\bedema\b", r"\bpulmonary vascular congestion\b", r"\bvascular congestion\b",
        r"\bcephalization\b", r"\binterstitial prominence\b", r"\bprominent interstitium\b",
        r"\bvascularity is (?:persistently )?enlarged\b"
    ],
    "Consolidation": [
        r"\bconsolidation\b", r"\bconsolidative\b", r"\bbibasilar airspace\b", r"\bfocal airspace\b"
    ],
    "Pneumonia": [
        r"\bpneumonia\b", r"\bpneumonic\b", r"\binfectious\b", r"\binfection\b"
    ],
    "Atelectasis": [
        r"\batelectasis\b", r"\batelectatic\b", r"\bvolume loss\b", r"\bsubsegmental\b",
        r"\blow lung volumes\b", r"\bhypoinflat", r"\belevation of (?:the )?(?:right |left )?hemidiaphragm\b"
    ],
    "Pneumothorax": [
        r"\bpneumothorax\b", r"\bpneumothoraces\b"
    ],
    "Pleural Effusion": [
        r"\bpleural effusion\b", r"\beffusion\b", r"\beffusions\b",
        r"\bblunting of (?:the )?(?:right |left |bilateral )?costophrenic\b",
        r"\bcostophrenic angle is blunted\b"
    ],
    "Pleural Other": [
        r"\bpleural thickening\b", r"\bpleural scarring\b", r"\bpleural plaque\b",
        r"\bscarring\b", r"\bfibrosis\b", r"\bbiapical\b"
    ],
    "Fracture": [
        r"\bfracture\b", r"\bfractures\b", r"\bscoliosis\b", r"\bdextroscoliosis\b",
        r"\blevoscoliosis\b", r"\bkyphosis\b", r"\bspondylosis\b", r"\bosteophyte",
        r"\bdegenerative\b", r"\bdeformity\b", r"\bdextrocurvature\b"
    ],
    "Support Devices": [
        r"\btube\b", r"\bcatheter\b", r"\bpacemaker\b", r"\bsternotomy\b", r"\bcabg\b",
        r"\bsurgical clips\b", r"\bclips\b", r"\bwire\b", r"\bwires\b", r"\btracheostomy\b",
        r"\bleads\b"
    ],
}

NEGATION_PREFIX_REGEX = re.compile(
    r"\b(?:no|not|without|negative\s+for|free\s+of|absence\s+of|absent|ruled\s+out|clear\s+of|resolved)\b"
)


def extract_clinical_disease_names(report_text: str) -> set[str]:
    """
    Clause-level negation-aware clinical observation extractor over the 14 disease nodes.
    Prevents 'no pneumothorax or pleural effusion' from being misclassified as positive pathology.
    """
    if not report_text or not str(report_text).strip():
        return {"No Finding"}

    text = str(report_text).lower()
    clauses = re.split(r"[.;!?]+|\bbut\b|\bhowever\b", text)
    found: set[str] = set()

    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        for node_name, patterns in CLINICAL_NODE_PATTERNS.items():
            if node_name in found:
                continue
            for pat in patterns:
                for match in re.finditer(pat, clause):
                    start_pos = match.start()
                    prefix = clause[max(0, start_pos - 65):start_pos]
                    if not NEGATION_PREFIX_REGEX.search(prefix):
                        found.add(node_name)
                        break

    if not found:
        return {"No Finding"}
    return found


def extract_clinical_disease_vector(report_text: str) -> list[float]:
    """Returns a 14-dim binary float vector matching DEFAULT_DISEASE_NODES."""
    names = extract_clinical_disease_names(report_text)
    return [1.0 if node in names else 0.0 for node in DEFAULT_DISEASE_NODES]


def build_clinical_prior_adjacency(num_nodes: int = 14) -> torch.Tensor:
    """
    Constructs a medically grounded 14x14 relational knowledge graph adjacency matrix
    combining ontological thoracic radiology co-occurrence priors (as in RAMT, Zhang et al. 2024).
    """
    adj = torch.eye(num_nodes, dtype=torch.float32)
    if num_nodes != 14:
        return adj

    idx = {name: i for i, name in enumerate(DEFAULT_DISEASE_NODES)}
    # Strong clinical co-occurrence edges in chest radiography
    clinical_edges = [
        ("Cardiomegaly", "Enlarged Cardiomediastinum", 0.65),
        ("Cardiomegaly", "Edema", 0.70),
        ("Cardiomegaly", "Pleural Effusion", 0.55),
        ("Cardiomegaly", "Support Devices", 0.45),
        ("Edema", "Pleural Effusion", 0.65),
        ("Edema", "Lung Opacity", 0.60),
        ("Lung Opacity", "Consolidation", 0.75),
        ("Lung Opacity", "Pneumonia", 0.70),
        ("Lung Opacity", "Atelectasis", 0.65),
        ("Lung Opacity", "Pleural Effusion", 0.55),
        ("Lung Opacity", "Lung Lesion", 0.40),
        ("Consolidation", "Pneumonia", 0.80),
        ("Consolidation", "Pleural Effusion", 0.55),
        ("Consolidation", "Atelectasis", 0.50),
        ("Atelectasis", "Pleural Effusion", 0.70),
        ("Atelectasis", "Pleural Other", 0.45),
        ("Pneumothorax", "Pleural Effusion", 0.35),
        ("Pneumothorax", "Support Devices", 0.50),
        ("Lung Lesion", "Pleural Other", 0.40),
        ("Enlarged Cardiomediastinum", "Support Devices", 0.40),
        ("Enlarged Cardiomediastinum", "Fracture", 0.30),
    ]
    for u, v, w in clinical_edges:
        i, j = idx[u], idx[v]
        adj[i, j] = w
        adj[j, i] = w
    return adj


def build_empirical_cooccurrence_adjacency(reports: list[str], num_nodes: int = 14) -> torch.Tensor:
    """
    Constructs a clean negation-aware 14x14 empirical co-occurrence adjacency matrix
    from training-split radiology reports using Ochiai / cosine co-occurrence in [0, 1].
    Diagonal entries are fixed to 1.0.
    """
    import math
    counts = torch.zeros(num_nodes, dtype=torch.float32)
    coocc = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for rep in reports:
        vec = extract_clinical_disease_vector(str(rep))
        pos_idx = [i for i, v in enumerate(vec) if v > 0.5]
        for i in pos_idx:
            counts[i] += 1.0
            for j in pos_idx:
                coocc[i, j] += 1.0

    adj = torch.eye(num_nodes, dtype=torch.float32)
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if counts[i] > 0 and counts[j] > 0 and coocc[i, j] > 0:
                w = float(coocc[i, j] / math.sqrt(float(counts[i] * counts[j])))
                w = min(max(w, 0.0), 1.0)
                adj[i, j] = w
                adj[j, i] = w
    return adj


class ViTGraphConvolution(nn.Module):
    """Dense Adjacency GCN Layer for relational message passing between disease nodes."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, node_features: torch.Tensor, normalized_adjacency: torch.Tensor) -> torch.Tensor:
        # node_features: [B, N_nodes, in_features]
        # normalized_adjacency: [B, N_nodes, N_nodes] or [1, N_nodes, N_nodes]
        propagated = torch.matmul(normalized_adjacency, node_features)
        return self.linear(propagated)


class ViTGHFE(nn.Module):
    """
    ViT-GHFE: Gated Heterogeneous Feature Embedding adapted for Vision Transformers.
    Fuses patch tokens [B, N, D] with:
      - 14-Node Medical Knowledge Graph (GCN relational message passing + spatial cross-attention)
      - All 14-Disease Continuous Semantic Prior (supervised by auxiliary Multi-Label Classification)
      - Active Residual Gating (allows immediate gradient flow to GCN & Semantic branches at step 1)
    """
    def __init__(
        self,
        visual_dim: int = 768,
        hidden_dim: int = 256,
        node_dim: int = 128,
        num_nodes: int = 14,
        top_k: int = 14,
        adjacency: Optional[torch.Tensor] = None,
        graph_mode: str = "hybrid",
        empirical_graph_path: Optional[str] = None,
        append_concept_tokens: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        if graph_mode not in {"none", "prior", "empirical", "hybrid"}:
            raise ValueError(f"Unsupported graph_mode '{graph_mode}'. Expected one of none/prior/empirical/hybrid.")
        self.visual_dim = visual_dim
        self.hidden_dim = hidden_dim
        self.num_nodes = num_nodes
        self.graph_mode = graph_mode
        self.append_concept_tokens = append_concept_tokens

        # 1. Build Adjacency Matrix according to graph_mode ('none', 'prior', 'empirical', 'hybrid')
        prior_adj = build_clinical_prior_adjacency(num_nodes)
        if adjacency is None:
            if graph_mode == "none":
                adjacency = torch.eye(num_nodes, dtype=torch.float32)
            elif graph_mode == "prior":
                adjacency = prior_adj
            else:
                emp_candidates = []
                if empirical_graph_path:
                    emp_candidates.append(Path(empirical_graph_path))
                emp_candidates.extend([
                    BASE_DIR / "data" / "splits_mimic_sci" / "empirical_disease_graph.pt",
                    BASE_DIR / "data" / "processed" / "disease_graph.pt",
                ])
                loaded_adj = None
                for cand_p in emp_candidates:
                    if cand_p.exists():
                        try:
                            graph_dict = torch.load(cand_p, map_location="cpu")
                            cand_adj = graph_dict.get("adjacency") if isinstance(graph_dict, dict) else graph_dict
                            if isinstance(cand_adj, torch.Tensor) and cand_adj.shape == (num_nodes, num_nodes):
                                loaded_adj = cand_adj.float()
                                break
                        except Exception:
                            pass
                if loaded_adj is None:
                    loaded_adj = prior_adj
                if graph_mode == "empirical":
                    adjacency = loaded_adj
                else:  # hybrid
                    adjacency = 0.6 * prior_adj + 0.4 * loaded_adj

        if adjacency.shape[0] != num_nodes or adjacency.shape[1] != num_nodes:
            adjacency = prior_adj

        # Save raw adjacency for visualization cards reflecting active graph_mode
        self.register_buffer("raw_adjacency", adjacency.float().clone())

        # Symmetric degree normalization: D^-1/2 A D^-1/2
        deg = adjacency.sum(dim=-1).clamp(min=1e-5)
        deg_inv_sqrt = torch.pow(deg, -0.5)
        normalized_adj = deg_inv_sqrt.unsqueeze(-1) * adjacency.float() * deg_inv_sqrt.unsqueeze(-2)
        self.register_buffer("normalized_adjacency", normalized_adj)

        # 2. Branch: Graph Embedding (GCN + Spatial Cross-Attention over 14 Disease Nodes)
        self.visual_to_node = nn.Linear(visual_dim, num_nodes * node_dim)
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, node_dim) * 0.02)
        self.gcn1 = ViTGraphConvolution(node_dim, hidden_dim)
        self.gcn2 = ViTGraphConvolution(hidden_dim, hidden_dim)

        self.graph_q = nn.Linear(visual_dim, hidden_dim)
        self.graph_k = nn.Linear(hidden_dim, hidden_dim)
        self.graph_v = nn.Linear(hidden_dim, hidden_dim)
        self.graph_proj_out = nn.Linear(hidden_dim, visual_dim)

        # 3. Branch: Continuous Semantic Disease Prior (All 14 Diseases, Multi-Label Supervised)
        self.classifier = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_nodes)
        )
        self.graph_node_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.graph_cls_scale = nn.Parameter(torch.tensor(0.35))
        self.disease_embeddings = nn.Parameter(torch.randn(num_nodes, hidden_dim) * 0.02)
        self.sem_q = nn.Linear(visual_dim, hidden_dim)
        self.sem_k = nn.Linear(hidden_dim, hidden_dim)
        self.sem_v = nn.Linear(hidden_dim, hidden_dim)
        self.sem_proj_out = nn.Linear(hidden_dim, visual_dim)

        # 4. Branch: Residual Gated Heterogeneous Fusion with Non-Zero Gradient Flow
        self.fusion_projection = nn.Linear(visual_dim * 2, visual_dim)
        self.fusion_norm = nn.LayerNorm(visual_dim)
        self.gate_projection = nn.Sequential(
            nn.Linear(visual_dim * 2, visual_dim),
            nn.Sigmoid()
        )
        self.out_projection = nn.Linear(visual_dim, visual_dim)
        self.dropout = nn.Dropout(dropout)
        if self.append_concept_tokens:
            self.concept_to_visual = nn.Sequential(
                nn.Linear(hidden_dim, visual_dim),
                nn.LayerNorm(visual_dim),
            )
            self.concept_scale = nn.Parameter(torch.tensor(0.15))
        else:
            self.concept_to_visual = None
            self.concept_scale = None

        # Small non-zero weight initialization (std=0.01) so gradients flow immediately
        # into GCN and Semantic branches at step 1 without shocking pre-trained ViT tokens.
        nn.init.normal_(self.out_projection.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out_projection.bias)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        return_logits: bool = False,
        return_attention: bool = False,
    ):
        """
        Args:
            visual_tokens: [B, N_patches, visual_dim] (e.g. [B, 577, 768])
            return_logits: whether to also return 14-class disease logits [B, 14]
            return_attention: whether to also return spatial cross-attention [B, N_patches, 14]
        Returns:
            fused_tokens (and optionally disease_logits and/or spatial_attention)
        """
        B, N, D = visual_tokens.shape
        # Combine global CLS token and mean-pooled spatial patch tokens to capture focal lesions
        if N > 1:
            pooled_visual = 0.5 * visual_tokens[:, 0, :] + 0.5 * visual_tokens[:, 1:, :].mean(dim=1)
        else:
            pooled_visual = visual_tokens[:, 0, :]

        # ---------------------------------------------
        # Branch 1: Graph Embedding via GCN (All 14 Nodes)
        # ---------------------------------------------
        if self.graph_mode == "none":
            h2 = None
            attn_g = None
            vg = torch.zeros_like(visual_tokens)
        else:
            node_init = self.visual_to_node(pooled_visual).view(B, self.num_nodes, -1) + self.node_embeddings.unsqueeze(0)
            adj = self.normalized_adjacency.unsqueeze(0).expand(B, -1, -1)  # [B, 14, 14]

            h1 = F.gelu(self.gcn1(node_init, adj))
            h2 = self.gcn2(h1, adj) + h1  # Residual GCN connection [B, 14, hidden_dim]

            # Spatial Cross-Attention: Visual Tokens query the 14 Graph Nodes
            q_g = self.graph_q(visual_tokens)             # [B, N, hidden_dim]
            k_g = self.graph_k(h2)                        # [B, 14, hidden_dim]
            v_g = self.graph_v(h2)                        # [B, 14, hidden_dim]
            scores_g = torch.matmul(q_g, k_g.transpose(1, 2)) / (self.hidden_dim ** 0.5)
            attn_g = F.softmax(scores_g, dim=-1)
            vg = self.graph_proj_out(torch.matmul(attn_g, v_g))  # [B, N, D]

        # ---------------------------------------------
        # Branch 2: Continuous Semantic Prior (All 14 Diseases)
        # ---------------------------------------------
        visual_logits = self.classifier(pooled_visual)    # [B, 14]
        if h2 is not None:
            graph_logits = self.graph_node_head(h2).squeeze(-1)  # [B, 14]
            disease_logits = visual_logits + self.graph_cls_scale * graph_logits
        else:
            disease_logits = visual_logits
        disease_probs = torch.sigmoid(disease_logits).unsqueeze(-1)  # [B, 14, 1]

        # Continuous soft scaling weighted by predicted disease probabilities
        sem_nodes = self.disease_embeddings.unsqueeze(0).expand(B, -1, -1) * (0.5 + 1.5 * disease_probs)  # [B, 14, hidden_dim]

        # Spatial Cross-Attention: Visual Tokens query all 14 Semantic Disease Features
        q_s = self.sem_q(visual_tokens)               # [B, N, hidden_dim]
        k_s = self.sem_k(sem_nodes)                   # [B, 14, hidden_dim]
        v_s = self.sem_v(sem_nodes)                   # [B, 14, hidden_dim]
        scores_s = torch.matmul(q_s, k_s.transpose(1, 2)) / (self.hidden_dim ** 0.5)
        attn_s = F.softmax(scores_s, dim=-1)
        vs = self.sem_proj_out(torch.matmul(attn_s, v_s))  # [B, N, D]

        # ---------------------------------------------
        # Branch 3: Residual Gated Heterogeneous Fusion + Concept Token Injection
        # ---------------------------------------------
        candidate = self.fusion_norm(self.fusion_projection(torch.cat([vg, vs], dim=-1)))  # [B, N, D]
        gate = self.gate_projection(torch.cat([visual_tokens, candidate], dim=-1))         # [B, N, D]
        delta = self.out_projection(self.dropout(gate * candidate))                        # [B, N, D]

        fused = visual_tokens + delta
        if self.append_concept_tokens and self.concept_to_visual is not None:
            concept_hidden = (h2 + sem_nodes) if h2 is not None else sem_nodes
            concept_tokens = self.concept_scale * self.concept_to_visual(concept_hidden)  # [B, 14, D]
            fused = torch.cat([fused, concept_tokens], dim=1)        # [B, N + 14, D]

        spatial_attn = attn_g if attn_g is not None else attn_s
        if return_logits and return_attention:
            return fused, disease_logits, spatial_attn
        if return_logits:
            return fused, disease_logits
        if return_attention:
            return fused, spatial_attn
        return fused
