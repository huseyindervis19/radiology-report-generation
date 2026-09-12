from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from src.preprocessing.tokenizer import tokenize_words


@dataclass(frozen=True)
class ReportPair:
    generated: str
    reference: str


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1))


def sentence_bleu(generated: str, reference: str, max_order: int = 4) -> dict[str, float]:
    generated_tokens = tokenize_words(generated.lower())
    reference_tokens = tokenize_words(reference.lower())
    if not generated_tokens or not reference_tokens:
        return {f"bleu_{order}": 0.0 for order in range(1, max_order + 1)}

    precisions: list[float] = []
    for order in range(1, max_order + 1):
        generated_counts = _ngrams(generated_tokens, order)
        reference_counts = _ngrams(reference_tokens, order)
        possible = sum(generated_counts.values())
        if possible == 0:
            precisions.append(0.0)
            continue
        clipped = sum(min(count, reference_counts[ngram]) for ngram, count in generated_counts.items())
        # Add-one smoothing keeps short untrained generations numerically stable.
        precisions.append((clipped + 1.0) / (possible + 1.0))

    brevity_penalty = 1.0
    if len(generated_tokens) < len(reference_tokens):
        brevity_penalty = math.exp(1.0 - (len(reference_tokens) / max(len(generated_tokens), 1)))

    scores = {}
    for order in range(1, max_order + 1):
        log_precision = sum(math.log(max(precision, 1e-12)) for precision in precisions[:order]) / order
        scores[f"bleu_{order}"] = brevity_penalty * math.exp(log_precision)
    return scores


def meteor_score(generated: str, reference: str) -> float:
    generated_tokens = tokenize_words(generated.lower())
    reference_tokens = tokenize_words(reference.lower())
    if not generated_tokens or not reference_tokens:
        return 0.0

    generated_counts = Counter(generated_tokens)
    reference_counts = Counter(reference_tokens)
    matches = sum(min(count, reference_counts[token]) for token, count in generated_counts.items())
    if matches == 0:
        return 0.0

    precision = matches / len(generated_tokens)
    recall = matches / len(reference_tokens)
    f_mean = (10.0 * precision * recall) / (recall + 9.0 * precision)
    matched_reference_positions = []
    used_positions: set[int] = set()
    for token in generated_tokens:
        for position, reference_token in enumerate(reference_tokens):
            if position not in used_positions and token == reference_token:
                matched_reference_positions.append(position)
                used_positions.add(position)
                break
    chunks = 1
    for left, right in zip(matched_reference_positions, matched_reference_positions[1:]):
        if right != left + 1:
            chunks += 1
    penalty = 0.5 * ((chunks / matches) ** 3)
    return max(0.0, (1.0 - penalty) * f_mean)


def rouge_l_score(generated: str, reference: str) -> float:
    generated_tokens = tokenize_words(generated.lower())
    reference_tokens = tokenize_words(reference.lower())
    if not generated_tokens or not reference_tokens:
        return 0.0
    lcs = _lcs_length(generated_tokens, reference_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(generated_tokens)
    recall = lcs / len(reference_tokens)
    beta = precision / (recall + 1e-12)
    return ((1 + beta**2) * precision * recall) / (recall + beta**2 * precision + 1e-12)


def _lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def evaluate_pair(generated: str, reference: str) -> dict[str, float]:
    scores = sentence_bleu(generated, reference)
    scores["meteor"] = meteor_score(generated, reference)
    scores["rouge_l"] = rouge_l_score(generated, reference)
    return scores


def aggregate_scores(rows: list[dict[str, float]]) -> dict[str, float]:
    metric_names = ["bleu_1", "bleu_2", "bleu_3", "bleu_4", "meteor", "rouge_l"]
    if not rows:
        return {metric: 0.0 for metric in metric_names}
    return {metric: sum(row[metric] for row in rows) / len(rows) for metric in metric_names}
