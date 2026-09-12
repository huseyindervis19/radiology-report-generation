from src.metrics.nlg import aggregate_scores, evaluate_pair, meteor_score, rouge_l_score, sentence_bleu


def test_sentence_bleu_perfect_match_scores_highest():
    scores = sentence_bleu("no pneumothorax . normal heart .", "no pneumothorax . normal heart .")

    assert scores["bleu_1"] == 1.0
    assert scores["bleu_2"] == 1.0
    assert scores["bleu_3"] == 1.0
    assert scores["bleu_4"] == 1.0


def test_nlg_metrics_handle_empty_generation():
    scores = evaluate_pair("", "no pneumothorax")

    assert scores == {
        "bleu_1": 0.0,
        "bleu_2": 0.0,
        "bleu_3": 0.0,
        "bleu_4": 0.0,
        "meteor": 0.0,
        "rouge_l": 0.0,
    }


def test_meteor_and_rouge_l_are_bounded():
    generated = "no pleural effusion"
    reference = "there is no pleural effusion"

    assert 0.0 <= meteor_score(generated, reference) <= 1.0
    assert 0.0 <= rouge_l_score(generated, reference) <= 1.0


def test_aggregate_scores_averages_rows():
    rows = [
        {"bleu_1": 1.0, "bleu_2": 0.5, "bleu_3": 0.25, "bleu_4": 0.125, "meteor": 0.4, "rouge_l": 0.6},
        {"bleu_1": 0.0, "bleu_2": 0.0, "bleu_3": 0.0, "bleu_4": 0.0, "meteor": 0.2, "rouge_l": 0.2},
    ]

    scores = aggregate_scores(rows)

    assert scores["bleu_1"] == 0.5
    assert scores["bleu_2"] == 0.25
    assert scores["meteor"] == 0.30000000000000004
