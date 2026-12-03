"""Evaluation metrics for ARTS (Section 4.3):

Sequential Recommendation (All-Ranking Protocol):
  - HR@K (Hit Ratio at K = 5, 10, 20)
  - NDCG@K (Normalized Discounted Cumulative Gain at K = 5, 10, 20)

Explanation Generation - Text Quality (0-100 scale, matching Table 3 & Table 6):
  - BLEU-1 (B-1), BLEU-4 (B-4)
  - ROUGE-1 (R1-P, R1-R, R1-F), ROUGE-2 (R2-P, R2-R, R2-F)

Explanation Generation - Explainability (Eq. 24-26):
  - FMR (Feature Matching Ratio)
  - FCR (Feature Coverage Ratio)
  - DIV (Feature Diversity, lower is better)
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Dict, Iterable, List, Sequence, Set, Tuple, Union


def _tokenize_words(text: str) -> List[str]:
    """Lowercase word tokenization preserving alphanumeric tokens."""
    return re.findall(r"[a-z0-9']+", text.lower())


def compute_rec_metrics(
    ranked_item_lists: Sequence[Sequence[int]],
    ground_truth_items: Sequence[int],
    ks: Tuple[int, ...] = (5, 10, 20),
) -> Dict[str, float]:
    """Compute HR@K and NDCG@K given top-K ranked item IDs and target item IDs."""
    n = len(ground_truth_items)
    if n == 0:
        return {f"{m}@{k}": 0.0 for k in ks for m in ("HR", "NDCG")}

    hr_sums = {k: 0.0 for k in ks}
    ndcg_sums = {k: 0.0 for k in ks}

    for ranked, target in zip(ranked_item_lists, ground_truth_items):
        for k in ks:
            top_k = ranked[:k]
            if target in top_k:
                rank_idx = top_k.index(target)
                hr_sums[k] += 1.0
                ndcg_sums[k] += 1.0 / math.log2(rank_idx + 2.0)

    metrics: Dict[str, float] = {}
    for k in ks:
        metrics[f"HR@{k}"] = hr_sums[k] / n
        metrics[f"NDCG@{k}"] = ndcg_sums[k] / n
    return metrics


def _get_ngrams(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_bleu(
    references: Sequence[str],
    hypotheses: Sequence[str],
    max_order: int = 4,
    smooth: bool = True,
) -> Dict[str, float]:
    """Compute corpus-level BLEU-1 and BLEU-4 (scaled to 0-100 as in Table 3)."""
    matches_by_order = [0] * max_order
    possible_by_order = [0] * max_order
    ref_length = 0
    hyp_length = 0

    for ref_text, hyp_text in zip(references, hypotheses):
        ref_tokens = _tokenize_words(ref_text)
        hyp_tokens = _tokenize_words(hyp_text)
        ref_length += len(ref_tokens)
        hyp_length += len(hyp_tokens)

        for order in range(1, max_order + 1):
            ref_ngrams = _get_ngrams(ref_tokens, order)
            hyp_ngrams = _get_ngrams(hyp_tokens, order)
            overlap = hyp_ngrams & ref_ngrams
            matches_by_order[order - 1] += sum(overlap.values())
            possible_by_order[order - 1] += max(len(hyp_tokens) - order + 1, 0)

    if hyp_length == 0:
        return {"B-1": 0.0, "B-4": 0.0}

    precisions: List[float] = []
    for i in range(max_order):
        if smooth:
            precisions.append((matches_by_order[i] + 1.0) / (possible_by_order[i] + 1.0))
        else:
            if possible_by_order[i] > 0 and matches_by_order[i] > 0:
                precisions.append(matches_by_order[i] / possible_by_order[i])
            else:
                precisions.append(0.0)

    ratio = hyp_length / max(ref_length, 1)
    bp = 1.0 if ratio > 1.0 else math.exp(1.0 - 1.0 / max(ratio, 1e-12))

    def _bleu_n(n_order: int) -> float:
        if any(p <= 0.0 for p in precisions[:n_order]):
            return 0.0
        geo_mean = math.exp(sum(math.log(p) for p in precisions[:n_order]) / n_order)
        return bp * geo_mean * 100.0

    return {
        "B-1": _bleu_n(1),
        "B-4": _bleu_n(min(4, max_order)),
    }


def _rouge_n_single(ref_tokens: Sequence[str], hyp_tokens: Sequence[str], n: int) -> Tuple[float, float, float]:
    ref_ngrams = _get_ngrams(ref_tokens, n)
    hyp_ngrams = _get_ngrams(hyp_tokens, n)
    ref_total = sum(ref_ngrams.values())
    hyp_total = sum(hyp_ngrams.values())
    if ref_total == 0 or hyp_total == 0:
        return 0.0, 0.0, 0.0

    overlap = sum((ref_ngrams & hyp_ngrams).values())
    precision = overlap / hyp_total
    recall = overlap / ref_total
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def compute_rouge(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> Dict[str, float]:
    """Compute macro-averaged ROUGE-1 and ROUGE-2 P/R/F (scaled to 0-100 as in Table 3)."""
    n_samples = len(references)
    if n_samples == 0:
        return {
            "R1-P": 0.0, "R1-R": 0.0, "R1-F": 0.0,
            "R2-P": 0.0, "R2-R": 0.0, "R2-F": 0.0,
        }

    sums = {"R1-P": 0.0, "R1-R": 0.0, "R1-F": 0.0, "R2-P": 0.0, "R2-R": 0.0, "R2-F": 0.0}
    for ref_text, hyp_text in zip(references, hypotheses):
        ref_tokens = _tokenize_words(ref_text)
        hyp_tokens = _tokenize_words(hyp_text)
        p1, r1, f1 = _rouge_n_single(ref_tokens, hyp_tokens, 1)
        p2, r2, f2 = _rouge_n_single(ref_tokens, hyp_tokens, 2)
        sums["R1-P"] += p1
        sums["R1-R"] += r1
        sums["R1-F"] += f1
        sums["R2-P"] += p2
        sums["R2-R"] += r2
        sums["R2-F"] += f2

    return {k: (v / n_samples) * 100.0 for k, v in sums.items()}


def compute_explainability_metrics(
    generated_texts: Sequence[str],
    gt_features: Sequence[Union[str, Sequence[str]]],
    feature_vocab: Iterable[str],
) -> Dict[str, float]:
    """Compute FMR (Eq. 24), FCR (Eq. 25), and DIV (Eq. 26).

    Note on DIV:
      Eq. (26) defines DIV = (2 / (N * (N - 1))) * sum_{a < b} |F_a intersect F_b|.
      This is algebraically identical to (1 / (N * (N - 1))) * sum_{f} c_f * (c_f - 1),
      where c_f is the number of generated explanations containing keyword feature f.
      This computes the exact value in O(N * avg_len) time instead of O(N^2).
    """
    n = len(generated_texts)
    if n == 0:
        return {"FMR": 0.0, "FCR": 0.0, "DIV": 0.0}

    vocab_set: Set[str] = {f.lower() for f in feature_vocab if f}
    if not vocab_set:
        for feat in gt_features:
            if isinstance(feat, str) and feat:
                vocab_set.add(feat.lower())
            elif isinstance(feat, (list, tuple, set)):
                vocab_set.update(f.lower() for f in feat if f)

    fmr_hits = 0.0
    covered_features: Set[str] = set()
    feature_doc_freq: Counter = Counter()

    for gen_text, gt_feat in zip(generated_texts, gt_features):
        gen_tokens = set(_tokenize_words(gen_text))
        gen_lower = gen_text.lower()

        # FMR: check whether ground-truth keyword feature(s) appear in generated explanation
        if isinstance(gt_feat, str):
            gt_list = [gt_feat.lower()] if gt_feat else []
        else:
            gt_list = [f.lower() for f in gt_feat if f]

        if gt_list:
            matched = any((f in gen_tokens) or (" " in f and f in gen_lower) for f in gt_list)
            fmr_hits += 1.0 if matched else 0.0

        # Extract all vocabulary keyword features mentioned in this generated explanation
        matched_in_vocab: Set[str] = set()
        for f in vocab_set:
            if (f in gen_tokens) or (" " in f and f in gen_lower):
                matched_in_vocab.add(f)

        covered_features.update(matched_in_vocab)
        for f in matched_in_vocab:
            feature_doc_freq[f] += 1

    fmr = fmr_hits / n
    fcr = len(covered_features) / max(len(vocab_set), 1)

    if n <= 1:
        div = 0.0
    else:
        pair_overlaps = sum(c * (c - 1) for c in feature_doc_freq.values())
        div = pair_overlaps / (n * (n - 1))

    return {"FMR": fmr, "FCR": fcr, "DIV": div}


def evaluate_explanations(
    references: Sequence[str],
    hypotheses: Sequence[str],
    gt_features: Sequence[Union[str, Sequence[str]]],
    feature_vocab: Iterable[str],
) -> Dict[str, float]:
    """Compute all explanation generation metrics (FMR, FCR, DIV, ROUGE-1/2, BLEU-1/4)."""
    results: Dict[str, float] = {}
    results.update(compute_explainability_metrics(hypotheses, gt_features, feature_vocab))
    results.update(compute_rouge(references, hypotheses))
    results.update(compute_bleu(references, hypotheses))
    return results
