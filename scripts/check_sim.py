import numpy as np
import pandas as pd

from recsys.baselines import ItemCFRecommender


# 1. 读取训练数据，建立 ItemCF 模型
train = pd.read_parquet("data/processed/train.parquet")
model = ItemCFRecommender().fit(train)


# 2. 读取电影编号与电影名称的对应关系
movies = pd.read_csv(
    "data/raw/ml-1m/movies.dat",
    sep="::",
    engine="python",
    header=None,
    names=["item_id", "title", "genres"],
    encoding="latin-1",
)

titles = movies.set_index("item_id")["title"]


# 3. 分别检查这两部电影
for movie_id in [260, 2858]:
    # 把电影编号转换成矩阵中的位置
    col = model.item_index_[movie_id]

    # 取出这部电影与所有电影的相似度
    similarities = model.similarity_[col]

    # 找出相似度最高的5个位置
    top_cols = np.argsort(-similarities)[:5]

    print(f"\n与《{titles[movie_id]}》最相似的5部电影：")

    # 把矩阵位置换回电影编号，并打印名称和相似度
    for rank, other_col in enumerate(top_cols, start=1):
        other_id = model.items_[other_col]
        similarity = similarities[other_col]

        print(
            f"{rank}. "
            f"电影编号={other_id} "
            f"相似度={similarity:.3f} "
            f"{titles[other_id]}"
        )