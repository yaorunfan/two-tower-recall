import pandas as pd

from recsys.baselines import (
    ItemCFRecommender,
    PopularRecommender,
    RandomRecommender,
)


def make_fake_train() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 3],
        "item_id": [10, 11, 10, 12, 11, 13],
        "rating": [5, 4, 3, 5, 4, 4],
        "timestamp": [1, 2, 3, 4, 5, 6],
    })


def test_recommend_never_returns_seen_items():
    train = make_fake_train()

    for model in (
        RandomRecommender(seed=1),
        PopularRecommender(),
        ItemCFRecommender(),
    ):
        model.fit(train)
        recs = model.recommend([1, 2, 3], k=2)

        for user, items in recs.items():
            seen = set(
                train[train["user_id"] == user]["item_id"]
            )

            assert len(items) == 2
            assert len(set(items)) == 2
            assert not set(items) & seen


def test_popular_puts_hot_items_first():
    model = PopularRecommender().fit(make_fake_train())
    recs = model.recommend([1], k=2)

    assert set(recs[1]) == {12, 13}


def test_itemcf_prefers_items_with_shared_users():
    model = ItemCFRecommender().fit(make_fake_train())
    recs = model.recommend([1], k=2)

    assert set(recs[1]) == {12, 13}


def test_random_is_reproducible_with_same_seed():
    train = make_fake_train()

    a = (
        RandomRecommender(seed=7)
        .fit(train)
        .recommend([1], k=1)
    )

    b = (
        RandomRecommender(seed=7)
        .fit(train)
        .recommend([1], k=1)
    )

    assert a == b