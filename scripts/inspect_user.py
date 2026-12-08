import pandas as pd

from recsys.baselines import ItemCFRecommender
from recsys.metrics import evaluate_all


# 1. 读取三份数据
train = pd.read_parquet("data/processed/train.parquet")
valid = pd.read_parquet("data/processed/valid.parquet")
test = pd.read_parquet("data/processed/test.parquet")


# 2. 评估 test，因此用 train + valid 建立模型
train_valid = pd.concat(
    [train, valid],
    ignore_index=True,
)

model = ItemCFRecommender().fit(train_valid)


# 3. 为用户1生成20部推荐
user = 1

recs_by_user = model.recommend([user], k=20)
recs = recs_by_user[user]


# 4. 取出用户1的可见历史、候选池和test答案
history = model.history_[user]
candidates = set(model.items_) - history

gt = set(
    test.loc[test["user_id"] == user, "item_id"]
)


# 5. 打印基本信息
print("用户编号：", user)
print("可见历史数量：", len(history))
print("模型电影库大小：", len(model.items_))
print("候选池大小：", len(candidates))
print("推荐数量：", len(recs))
print("test答案：", gt)
print("答案是否在候选池中：", gt.issubset(candidates))
print("命中的电影：", set(recs) & gt)


# 6. 检查推荐列表的基本规则
assert len(recs) == 20
assert len(set(recs)) == 20
assert not set(recs) & history

print("检查通过：推荐20部、不重复、不包含可见历史。")


# 7. 读取电影名称
movies = pd.read_csv(
    "data/raw/ml-1m/movies.dat",
    sep="::",
    engine="python",
    header=None,
    names=["item_id", "title", "genres"],
    encoding="latin-1",
)

titles = movies.set_index("item_id")["title"]


# 8. 打印每部推荐电影和推荐分数
user_row = model.user_index_[user]

print("\n用户1的Top-20推荐：")

for rank, item in enumerate(recs, start=1):
    item_col = model.item_index_[item]
    score = model.scores_[user_row, item_col]

    print(
        f"{rank:2d}. "
        f"电影编号={item} "
        f"推荐分数={score:.4f} "
        f"{titles[item]}"
    )


# 9. 计算用户1的三个指标
metrics = evaluate_all(
    {user: recs},
    {user: gt},
    k=20,
)

print("\n用户1的评估指标：")
print(metrics)