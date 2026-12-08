# two-tower-recall

用双塔模型把用户和电影分别编码成向量，再用近似最近邻索引从全量库中毫秒级召回 Top-K，并用离线指标证明它优于基线。

## 任务定义

**输入**：一个用户的历史观影序列（用户 ID、电影 ID、评分、时间戳）。

**输出**：从全量 3,706 部电影中召回该用户最可能喜欢的 Top-K 部（默认 K=20），不包含他历史上已经看过的电影。

**Ground truth**：取每个用户时间上**最后一条**交互作为测试答案（leave-one-out），其余历史作为输入；验证集同理取倒数第二条。这样构造的目的是模拟线上场景——用过去预测未来。

**数据划分按时间进行，不随机打散**。随机切分会把未来的交互混进训练集，造成数据泄漏，离线指标虚高，线上效果崩掉。

**对应工业环节**：召回。推荐系统通常分「召回 → 排序」两级，召回负责从百万级（本项目 3,706 部）候选池中快速粗筛出几百个，排序再对这几百个精确打分。召回追求「快且不漏」，排序追求「准」。

## 数据

[MovieLens-1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip)（GroupLens 公开数据集）：

| 指标 | 数值 |
|---|---|
| 评分数 | 1,000,209 |
| 用户数 | 6,040 |
| 电影数 | 3,706 |
| 时间跨度 | 2000-04-25 ~ 2003-02-28 |
| 用户-物品矩阵稀疏度 | 95.53% |

稀疏度的含义：6,040 × 3,706 ≈ 2,240 万个格子里只有 100 万个有评分，95% 以上是空的。这决定了不能依赖稠密的协同过滤矩阵，而要用向量化的方式建模。

**长尾分布**：评分最热的 100 部电影（占电影总数 2.7%）吃掉 18.31% 的评分，
而单部最热电影仅占 0.34%。少数热门占据多数交互、海量冷门几乎无人覆盖，
这一分布决定了后续负采样策略与冷门商品的学习难度。

## 评估指标

- **Recall@K**：前 K 个结果里命中的 ground truth 数量 ÷ 该用户 ground truth 的总数。衡量「该召回的有没有捞回来」，是召回环节最核心的指标。
- **HR@K**（Hit Rate）：前 K 个里**至少命中一个**就算 1，否则为 0，再对所有用户取平均。比 Recall 更宽松，适合每用户只有一个正确答案的 leave-one-out 设置。
- **NDCG@K**：不仅看有没有命中，还看命中的**位置**——排第 1 位比排第 20 位得分高（按 log 位置折损，再除以理想排序的得分做归一化）。用来衡量「排序质量」。

三者一起看：Recall 看覆盖，HR 看命中率，NDCG 看顺序是否正确。

## 当前进度

- [x] 项目骨架、配置、日志（第 1 周）
- [x] 数据加载与基础统计（第 1 周）
- [x] 按时间切分 训练 / 验证 / 测试（第 2 周）
- [x] 基线：随机 / 热门 / ItemCF（第 3 周）
- [x] valid / test 统一评估与指标表（第 3 周）
- [x] 相似电影与单用户推荐检查脚本（第 3 周）
- [ ] 双塔模型 + 负采样训练（第 4 周）
- [ ] 消融实验（第 5 周）
- [ ] FAISS / Annoy 检索与延迟测试（第 6 周）
- [ ] 误差分析与结论（第 7 周）

## 如何复现

```bash
# 1. 建虚拟环境（需要 Python 3.14）
python3.14 -m venv .venv
source .venv/bin/activate

# 2. 装依赖
pip install -r requirements.txt

# 3. 下载数据（约 6 MB）
mkdir -p data/raw && cd data/raw
curl -O https://files.grouplens.org/datasets/movielens/ml-1m.zip
python3.14 -m zipfile -e ml-1m.zip .
cd ../..

# 4. 跑数据加载、统计与切分（生成 data/processed/ 三份 parquet）
python -m recsys.data

# 5. 运行全部测试：切分、指标、基线
python -m pytest -q

# 6. 运行三个基线的 valid / test 评估，保存结果表
python -m recsys.evaluate

# 7. 查看指定电影的相似电影
python -m scripts.check_sim

# 8. 查看用户1的推荐列表、推荐分数和命中情况
python -m scripts.inspect_user
```

预期输出：

```
评分数: 1000209
用户数: 6040
电影数: 3706
时间跨度: 2000-04-25 ... ~ 2003-02-28 ...
稀疏度: 95.53%
切分完成: train=988129 valid=6040 test=6040
```

```
12 passed
```


## 目录结构

```
two-tower-recall/
├── configs/
│   └── base.yaml             # 数据、日志、切分配置
├── data/
│   ├── raw/                  # 原始数据，不提交到仓库
│   └── processed/            # 切分产物，不提交到仓库
├── recsys/
│   ├── __init__.py
│   ├── data.py               # 数据加载与统计
│   ├── split.py              # 按用户时间切分
│   ├── metrics.py            # Recall / HR / NDCG
│   ├── baselines.py          # 随机、热门、ItemCF
│   └── evaluate.py           # 统一训练、推荐与评估
├── tests/
│   ├── test_split.py         # 3个切分测试
│   ├── test_metrics.py       # 5个指标测试
│   └── test_baselines.py     # 4个基线测试
├── scripts/
│   ├── check_sim.py          # 查看相似电影
│   └── inspect_user.py       # 检查用户1的推荐与答案
├── results/
│   └── baseline_metrics.md   # 实际运行的指标表
├── notebooks/
│   ├── eda.ipynb
│   └── data_report.md
├── conftest.py
├── README.md                 # 项目说明
├── NOTES.md                  # 学习笔记
└── requirements.txt
```
