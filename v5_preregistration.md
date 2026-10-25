# v5 预注册草案（冻结于 2026-10-23，未执行）

状态：**仅方案。本轮不训练、不新增对局、不评分旧 test 或 gold。** 正式 v5 训练与 gold 最终评分须另行授权。

## 1. 候选结构

- `FullGamePolicy(width=128, use_local_patterns=True, num_layers=4, num_heads=4)`
- 实测参数量 **669,058**（相对 v4-B 的 404,098，+65.6%）。运行命令：
  ```powershell
  python -c "import torch; from full_policy import FullGamePolicy; m=FullGamePolicy(width=128,use_local_patterns=True,num_layers=4,num_heads=4); print(sum(p.numel() for p in m.parameters()))"
  ```
- 其余与 v4-B 完全一致：85 维动作特征、损失、类别权重、AdamW(lr 3e-4, wd 0.01)、clip 1.0、batch ≤256、花色增强、32 轮 cosine（5% warmup）。这是对 v4-B 的**单变量**扩容对照。

## 2. 数据与选权（不变）

- 训练/验证沿用 `tenhou_data_v2` 的**原划分与原权重口径**：train 1,890 场 / 1,174,080 决策，validation 63 场 / 39,716 决策，`class_weights` 由同一训练集算出。
- **只按验证集加权 NLL 选权**（最低），早停耐心 4，best 轮冻结。
- 既有分类护栏（吃/碰精确率、立直召回 ≥94.0% 等）**不事后修改**。

## 3. 评分护栏（硬约束）

- 正式训练命令**不自动评分旧 test 或 gold**：`train_tenhou_imitation.py` 只有显式 `--evaluate-test` 才评 test，且该参数**不得**用于 v5 正式跑（防止再次消耗旧 test）。
- gold 目录与旧 test 均不在训练/验证加载路径上（数据管线只按 manifest 的 train/validation 取 shard，绝不主动载入 test 或 gold）。

## 4. gold 最终比较（一次性、冻结后执行）

- **冻结顺序**：v5 最终 checkpoint、基线 checkpoint（v3、v4-B）、评价指标与全部分析脚本先冻结并登记哈希；之后才做 gold 评分。
- **配对要求**：要报告"相对 B 的改善"，B 与最终候选必须在**同一 gold**上配对评分（`dump_predictions.py` + `compare_runs.py`，身份字段 `tenhou-predictions-v2`：样本身份、候选签名、来源哈希、类别权重哈希）。
- **不得查看任何中间候选的 gold 分数**；gold 只评最终候选与已冻结基线各一次。
- **区间口径**：主区间按整场牌谱聚类配对 bootstrap（`v4_statistics.compare` 的 `game_cluster`），并注明日期覆盖与"无玩家隔离"的局限；样本级 McNemar 仅为描述性。

## 5. 对局评估（1,024 场/臂）

- 暂定每臂 **1,024 场**，候选与 v4-B 使用**同一安排**。
- 预先固定：对手池与混合比例、规则（天凤预设）、**未用于调参的新牌山种子**、座位轮换（每簇 4 座位）。
- 定义：牌山簇 = 1 种子 × 4 座位；主指标 = 平均顺位；区间 = 按簇配对 bootstrap。
- **1,024 场不等于自动证明"更强"**，只给出给定效应下的可见区间；区间跨零就判"未证实"。

## 6. 随机性与泛化限制

- 同种子对比只控制随机性；**单训练种子不能证明跨训练种子稳定**。若要把提升当作稳定结论，需后续补 ≥2 个训练种子的复验（本轮不做）。
- 单日期验证、无玩家隔离的限制仍存在；gold 的日期隔离只排除与训练日期的重叠，不等于玩家级独立。

## 7. 本轮不做

- 不启动 v5 训练、不跑优化步骤、不写训练权重；
- 不新增对局、不评分 gold、不评分旧 test；
- 不调整已声明的分类护栏或阈值。
