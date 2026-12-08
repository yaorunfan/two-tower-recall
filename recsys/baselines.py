import numpy as np
import pandas as pd


class BaseRecommender:
    name = "base"

    def fit(self, train: pd.DataFrame) -> "BaseRecommender":
        self.items_ = np.sort(train["item_id"].unique())

        self.history_ = (
            train.groupby("user_id")["item_id"]
            .apply(set)
            .to_dict()
        )

        return self

    def recommend(
        self,
        user_ids: list[int],
        k: int = 10,
    ) -> dict[int, list[int]]:
        raise NotImplementedError

class RandomRecommender(BaseRecommender):
    name = "random"

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def recommend(
        self,
        user_ids: list[int],
        k: int = 10,
    ) -> dict[int, list[int]]:
        out = {}

        for user in user_ids:
            seen = self.history_.get(user, set())
            candidates = np.setdiff1d(self.items_, list(seen))

            picked = self.rng.choice(
                candidates,
                size=min(k, len(candidates)),
                replace=False,
            )

            out[user] = picked.tolist()

        return out

class PopularRecommender(BaseRecommender):
    name = "popular"

    def fit(self, train: pd.DataFrame) -> "PopularRecommender":
        super().fit(train)

        counts = train["item_id"].value_counts()
        self.ranked_items_ = counts.index.to_numpy()

        return self

    def recommend(
        self,
        user_ids: list[int],
        k: int = 10,
    ) -> dict[int, list[int]]:
        out = {}

        for user in user_ids:
            seen = self.history_.get(user, set())

            picks = [
                item
                for item in self.ranked_items_
                if item not in seen
            ][:k]

            out[user] = picks

        return out

class ItemCFRecommender(BaseRecommender):
    name = "itemcf"

    def fit(self, train: pd.DataFrame) -> "ItemCFRecommender":
        super().fit(train)

        self.user_index_ = {
            u: i for i, u in enumerate(self.history_)
        }

        self.item_index_ = {
            item: j for j, item in enumerate(self.items_)
        }

        n_users = len(self.user_index_)
        n_items = len(self.items_)

        X = np.zeros(
            (n_users, n_items),
            dtype=np.float32,
        )

        for user, items in self.history_.items():
            cols = [
                self.item_index_[item]
                for item in items
            ]

            X[self.user_index_[user], cols] = 1.0

        co = X.T @ X
        counts = np.diag(co).copy()
        denom = np.sqrt(np.outer(counts, counts))

        sim = co / np.where(
            denom == 0.0,
            1.0,
            denom,
        )

        np.fill_diagonal(sim, 0.0)

        self.similarity_ = sim
        self.scores_ = X @ sim

        return self

    def recommend(
        self,
        user_ids: list[int],
        k: int = 10,
    ) -> dict[int, list[int]]:
        out = {}

        for user in user_ids:
            scores = self.scores_[
                self.user_index_[user]
            ].copy()

            seen_cols = [
                self.item_index_[item]
                for item in self.history_.get(user, set())
            ]

            scores[seen_cols] = -np.inf

            top = np.argpartition(-scores, k)[:k]
            top = top[np.argsort(-scores[top])]

            out[user] = self.items_[top].tolist()

        return out