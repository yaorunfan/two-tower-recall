import math

import pytest

from recsys.metrics import (
    evaluate_all,
    hit_rate_at_k,
    ndcg_at_k,
    recall_at_k,
)


def test_top1_hit_gives_full_score():
    assert recall_at_k([5], {5}, k=1) == 1.0
    assert hit_rate_at_k([5], {5}, k=1) == 1.0
    assert ndcg_at_k([5], {5}, k=1) == 1.0


def test_hit_position_matters_for_ndcg():
    recs = [1, 2, 3]
    gt = {3}

    assert recall_at_k(recs, gt, k=3) == 1.0
    assert hit_rate_at_k(recs, gt, k=3) == 1.0
    assert ndcg_at_k(recs, gt, k=3) == pytest.approx(0.5)


def test_hit_beyond_k_is_miss():
    recs = list(range(1, 12))
    gt = {11}

    assert recall_at_k(recs, gt, k=10) == 0.0
    assert hit_rate_at_k(recs, gt, k=10) == 0.0
    assert ndcg_at_k(recs, gt, k=10) == 0.0


def test_multi_positive_recall_and_ndcg():
    recs = [1, 2, 3, 4, 5]
    gt = {5, 9}

    assert recall_at_k(recs, gt, k=5) == 0.5
    assert hit_rate_at_k(recs, gt, k=5) == 1.0

    expected_ndcg = (
        (1 / math.log2(6))
        / (1 + 1 / math.log2(3))
    )

    assert ndcg_at_k(recs, gt, k=5) == pytest.approx(expected_ndcg)


def test_evaluate_all_averages_users():
    recs_by_user = {
        1: [7, 8],
        2: [7, 8],
    }

    gt_by_user = {
        1: {7},
        2: {9},
    }

    result = evaluate_all(recs_by_user, gt_by_user, k=2)

    assert result["recall@2"] == pytest.approx(0.5)
    assert result["hr@2"] == pytest.approx(0.5)
    assert result["ndcg@2"] == pytest.approx(0.5)