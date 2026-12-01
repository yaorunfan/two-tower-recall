import pandas as pd

from recsys.split import split_by_user_time


def make_fake_data() -> pd.DataFrame:
    # 3 个用户、每人 3 条、组内时间乱序——小到人脑能算出标准答案
    return pd.DataFrame({
        "user_id":  [1, 2, 1, 2, 1, 2, 3, 3, 3],
        "item_id":  [11, 21, 12, 22, 13, 23, 31, 32, 33],
        "rating":   [5, 4, 4, 3, 5, 4, 5, 4, 3],
        "timestamp": [200, 400, 100, 105, 300, 300, 600, 650, 500],
    })


def test_no_time_leakage():
    df = make_fake_data()
    train, valid, test = split_by_user_time(df)
    for u in df["user_id"].unique():
        t_end = train[train["user_id"] == u]["timestamp"].max()
        v_end = valid[valid["user_id"] == u]["timestamp"].min()
        s_end = test[test["user_id"] == u]["timestamp"].min()
        assert t_end <= v_end <= s_end


def test_no_overlap():
    df = make_fake_data()
    train, valid, test = split_by_user_time(df)
    merged = pd.concat([train, valid, test])
    assert len(merged) == len(merged.drop_duplicates())


def test_full_user_coverage():
    df = make_fake_data()
    _, valid, test = split_by_user_time(df)
    sizes = test.groupby("user_id").size()
    assert (sizes == 1).all()
    assert set(sizes.index) == set(df["user_id"].unique())

    # valid 也必须是每人恰好 1 条：数量 + 名单齐全两行合起来才严密
    v_sizes = valid.groupby("user_id").size()
    assert (v_sizes == 1).all()
    assert set(v_sizes.index) == set(df["user_id"].unique())