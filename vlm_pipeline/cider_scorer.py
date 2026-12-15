"""
CIDEr-D (Consensus-based Image Description Evaluation) Scorer for Medical Radiology Reports.
Implements TF-IDF weighted n-gram matching with Gaussian length penalty as defined in Vedantam et al. (CVPR 2015).
Precomputes corpus-level document frequencies (DF) from training reference reports to heavily reward
clinically informative, low-frequency medical terms (e.g. cardiomegaly, effusion, pneumothorax)
while down-weighting repetitive generic template tokens.
"""

import re
import math
from collections import Counter
from typing import List, Union, Dict, Tuple


class CiderDScorer:
    """
    Computes CIDEr-D similarity score between hypothesis and reference reports
    using precomputed corpus-level Inverse Document Frequencies (IDF).
    """
    def __init__(self, ref_reports: List[str], n: int = 4, sigma: float = 6.0):
        self.n = n
        self.sigma = sigma
        self.ref_len = len(ref_reports)
        self.df = [Counter() for _ in range(n)]

        # Precompute document frequencies across corpus
        for rep in ref_reports:
            tokens = self.tokenize(rep)
            for k in range(1, n + 1):
                ngrams = set(tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1))
                for ng in ngrams:
                    self.df[k - 1][ng] += 1

    @staticmethod
    def tokenize(text: Union[str, List[str]]) -> List[str]:
        """Cleans and tokenizes report text."""
        if isinstance(text, list):
            text = " ".join(text)
        text = str(text)
        text = re.sub(r"^chest\s*x\s*[-–—]?\s*ray\s*report\s*:\s*", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
        return text.split()

    def compute_score(self, hyp: str, ref: str) -> float:
        """
        Computes CIDEr-D score for a single (hypothesis, reference) pair.
        Returns a float score in [0.0, 1.0].
        """
        h_tokens = self.tokenize(hyp)
        r_tokens = self.tokenize(ref)
        if not h_tokens or not r_tokens:
            return 0.0

        scores = []
        for k in range(1, self.n + 1):
            h_ng = Counter(tuple(h_tokens[i:i + k]) for i in range(len(h_tokens) - k + 1))
            r_ng = Counter(tuple(r_tokens[i:i + k]) for i in range(len(r_tokens) - k + 1))

            if not h_ng or not r_ng:
                scores.append(0.0)
                continue

            # Compute TF-IDF vectors
            vec_h: Dict[Tuple, float] = {}
            vec_r: Dict[Tuple, float] = {}
            all_ng = set(h_ng.keys()) | set(r_ng.keys())

            for ng in all_ng:
                df_val = self.df[k - 1].get(ng, 1)
                idf = math.log(max(1.0, float(self.ref_len) / df_val))
                if ng in h_ng:
                    vec_h[ng] = h_ng[ng] * idf
                if ng in r_ng:
                    vec_r[ng] = r_ng[ng] * idf

            dot = sum(vec_h.get(ng, 0.0) * vec_r.get(ng, 0.0) for ng in all_ng)
            norm_h = math.sqrt(sum(v * v for v in vec_h.values()))
            norm_r = math.sqrt(sum(v * v for v in vec_r.values()))

            if norm_h > 0 and norm_r > 0:
                sim = dot / (norm_h * norm_r)
            else:
                sim = 0.0
            scores.append(sim)

        avg_sim = sum(scores) / float(self.n)

        # Gaussian length penalty (penalizes deviations from reference length)
        len_diff = abs(len(h_tokens) - len(r_tokens))
        penalty = math.exp(-(len_diff ** 2) / (2.0 * (self.sigma ** 2)))

        return float(avg_sim * penalty)
