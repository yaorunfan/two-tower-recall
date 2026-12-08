"""Top-K 召回评估指标：Recall@K / HR@K / NDCG@K。

统一约定：
- recs：某个用户的推荐列表，已按分数从高到低排好序，元素是 item_id；
- gt：该用户的标准答案（ground truth）集合，可能 1 个或多个；
- k：只看列表前 k 个。
"""

import math


def recall_at_k(recs: list[int], gt: set[int], k: int) -> float:
    """前 k 个推荐里命中的答案数 ÷ 答案总数。"""
    if not gt:
        return 0.0
    hits = len(set(recs[:k]) & gt)
    return hits / len(gt)


def hit_rate_at_k(recs: list[int], gt: set[int], k: int) -> float:
    """前 k 个推荐里只要命中至少一个答案就是 1，否则 0。"""
    if not gt:
        return 0.0
    return 1.0 if set(recs[:k]) & gt else 0.0


def ndcg_at_k(recs: list[int], gt: set[int], k: int) -> float:
    """命中位置越靠前得分越高：命中的第 r 位贡献 1/log2(r+1)，再除以理想排序的满分。"""
    dcg = 0.0
    for rank, item in enumerate(recs[:k], start=1):
        if item in gt:
            dcg += 1.0 / math.log2(rank + 1)

    ideal = 0.0
    for rank in range(1, min(len(gt), k) + 1):
        ideal += 1.0 / math.log2(rank + 1)
    if ideal == 0.0:
        return 0.0
    return dcg / ideal


def evaluate_all(recs_by_user: dict[int, list[int]], gt_by_user: dict[int, set[int]],
                 k: int) -> dict[str, float]:
    """对每个用户算三个指标，再对所有用户取平均，返回一个字典。"""
    n = len(gt_by_user)
    if n == 0:
        return {f"recall@{k}": 0.0, f"hr@{k}": 0.0, f"ndcg@{k}": 0.0}

    total_recall, total_hr, total_ndcg = 0.0, 0.0, 0.0
    for user, gt in gt_by_user.items():
        recs = recs_by_user.get(user, [])
        total_recall += recall_at_k(recs, gt, k)
        total_hr += hit_rate_at_k(recs, gt, k)
        total_ndcg += ndcg_at_k(recs, gt, k)

    return {
        f"recall@{k}": total_recall / n,
        f"hr@{k}": total_hr / n,
        f"ndcg@{k}": total_ndcg / n,
    }