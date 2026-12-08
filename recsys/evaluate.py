"""读取数据、训练基线、生成推荐、计算指标并保存结果。"""

import argparse
import time
from pathlib import Path

import pandas as pd

from recsys.baselines import (
    ItemCFRecommender,
    PopularRecommender,
    RandomRecommender,
)
from recsys.metrics import evaluate_all

def load_splits(data_dir: str = "data/processed"):
    data_path = Path(data_dir)

    train = pd.read_parquet(data_path / "train.parquet")
    valid = pd.read_parquet(data_path / "valid.parquet")
    test = pd.read_parquet(data_path / "test.parquet")

    return train, valid, test


def build_ground_truth(df: pd.DataFrame) -> dict[int, set[int]]:
    return (
        df.groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )


def coverage(
    recs_by_user: dict[int, list[int]],
    n_items: int,
) -> float:
    unique_items = {
        item
        for recs in recs_by_user.values()
        for item in recs
    }

    return len(unique_items) / n_items

def to_markdown(table: pd.DataFrame) -> str:
    headers = list(table.columns)

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]

    for _, row in table.iterrows():
        cells = []

        for col in headers:
            value = row[col]

            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))

        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)

def evaluate_model(
    model,
    eval_df: pd.DataFrame,
    k_list: list[int],
) -> dict[str, float]:
    gt_by_user = build_ground_truth(eval_df)
    user_ids = list(gt_by_user)

    start = time.perf_counter()

    recs_by_user = model.recommend(
        user_ids,
        k=max(k_list),
    )

    recommend_seconds = time.perf_counter() - start

    row = {}

    for k in k_list:
        row.update(
            evaluate_all(
                recs_by_user,
                gt_by_user,
                k,
            )
        )

    row["coverage"] = coverage(
        recs_by_user,
        len(model.items_),
    )

    row["seconds"] = recommend_seconds

    return row

def main() -> None:
    parser = argparse.ArgumentParser(
        description="运行三个基线模型并输出评估结果"
    )

    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[10, 20],
        help="要评估的K值",
    )

    parser.add_argument(
        "--data-dir",
        default="data/processed",
    )

    parser.add_argument(
        "--out",
        default="results/baseline_metrics.md",
    )

    args = parser.parse_args()

    if any(k <= 0 for k in args.k):
        parser.error("--k 必须是正整数")

    train, valid, test = load_splits(args.data_dir)

    train_valid = pd.concat(
        [train, valid],
        ignore_index=True,
    )

    models = {
        "random": lambda: RandomRecommender(seed=42),
        "popular": lambda: PopularRecommender(),
        "itemcf": lambda: ItemCFRecommender(),
    }

    rounds = [
        ("valid", train, valid),
        ("test", train_valid, test),
    ]

    rows = []

    for split_name, fit_df, eval_df in rounds:
        for model_name, build in models.items():
            start = time.perf_counter()

            model = build().fit(fit_df)

            fit_seconds = time.perf_counter() - start

            metrics = evaluate_model(
                model,
                eval_df,
                args.k,
            )

            metrics.update({
                "split": split_name,
                "model": model_name,
                "n_items": len(model.items_),
                "fit_seconds": fit_seconds,
            })

            rows.append(metrics)

            largest_k = max(args.k)
            hit_rate = metrics[f"hr@{largest_k}"]

            print(
                f"[{split_name}] {model_name:<8} "
                f"HR@{largest_k}={hit_rate:.4f} "
                f"fit={fit_seconds:.2f}s "
                f"recommend={metrics['seconds']:.2f}s",
                flush=True,
            )

    table = pd.DataFrame(rows)

    metric_columns = [
        f"{metric}@{k}"
        for k in args.k
        for metric in ("recall", "hr", "ndcg")
    ]

    table = table[[
        "split",
        "model",
        *metric_columns,
        "coverage",
        "n_items",
        "fit_seconds",
        "seconds",
    ]]

    output_path = Path(args.out)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Baseline 指标表\n\n")

        f.write(
            f"记录数：train={len(train)} / "
            f"valid={len(valid)} / "
            f"test={len(test)}。\n\n"
        )

        f.write(
            "valid：使用 train 训练；"
            "test：使用 train+valid 训练。\n\n"
        )

        f.write(
            "模型电影库为本轮训练数据中出现的电影；"
            "推荐时排除该用户的可见历史。\n\n"
        )

        f.write(
            f"coverage 使用 Top-{max(args.k)} 推荐列表计算；"
            "n_items 为本轮模型电影库大小。\n\n"
        )

        f.write(
            "fit_seconds 为模型拟合耗时；"
            "seconds 为全部评估用户的批量推荐耗时。\n\n"
        )

        f.write(to_markdown(table))
        f.write("\n")

    print()
    print(
        table.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(f"\n结果已保存到：{output_path}")

if __name__ == "__main__":
    main()