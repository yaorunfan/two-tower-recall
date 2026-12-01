import pandas as pd
from pathlib import Path


def split_by_user_time(df: pd.DataFrame, test_size: int = 1,
                       valid_size: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按每个用户的时间顺序切分：最后 test_size 条测试、倒数 valid_size 条验证、其余训练。"""
    # 1) 先排好序：组内顺序 = 时间顺序，这是整个函数正确性的地基
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    # 2) 三个"零件筐"：每个用户切出的三小段先分别攒着
    test_parts, valid_parts, train_parts = [], [], []

    # 3) 按用户分组，逐组切
    for _, g in df.groupby("user_id"):
        n = len(g)
        test_parts.append(g.iloc[n - test_size:])
        valid_parts.append(g.iloc[n - test_size - valid_size: n - test_size])
        train_parts.append(g.iloc[: n - test_size - valid_size])

    # 4) 把 6040 个小段各自拼成三张完整表
    train = pd.concat(train_parts).reset_index(drop=True)
    valid = pd.concat(valid_parts).reset_index(drop=True)
    test = pd.concat(test_parts).reset_index(drop=True)
    return train, valid, test


def save_splits(train, valid, test, out_dir: str = "data/processed") -> None:
    """把三份数据存成 parquet 文件。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out / "train.parquet")
    valid.to_parquet(out / "valid.parquet")
    test.to_parquet(out / "test.parquet")