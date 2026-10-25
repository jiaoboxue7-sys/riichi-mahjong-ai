# 冻结旧防守模型的匹配消融

本轮只执行消融、回归和原八种子的四风格完整对局，不做概率校准、强化学习或默认模型替换。详细方法依据 `EXPERIMENT_PLAN_REVIEW_v1.md`，以下为本轮实际预先设定的执行范围。

实际执行已完成：8组主体及B/R两个额外训练种子的配对复验，共12个训练版本；110项回归测试通过，1792份不同评估记录重放一致。结论与全部指标见 `ablation_results/消融实验报告.md`，文件完整性核验见 `ablation_results/integrity_report.json`。所有新组尚未证明稳定提高顺位，默认仍为旧防守模型。

## 分组

| 组别 | 历史编码 | 危险度监督/特征 | 条件基础支付监督/特征 | 顺位监督 | 顺位输入策略 |
| --- | --- | --- | --- | --- | --- |
| H0 | 固定零历史槽 | 否 | 否 | 否 | 否 |
| H | GRU | 否 | 否 | 否 | 否 |
| A | GRU | 是 | 否 | 否 | 否 |
| B | GRU | 是 | 是 | 否 | 否 |
| C | GRU | 是 | 是 | 是 | 是 |
| D | 每事件低秩投影后展平 | 是 | 是 | 是 | 是 |
| P | 掩码均值池化 | 是 | 是 | 是 | 是 |
| R | GRU | 是 | 是 | 是 | 否 |

Baseline 为 `defensive_results/best.pth`。C-old 为 `event_results/best.pth`，是历史参照，旧主干曾更新。所有新组冻结 Baseline 的完整 DefensivePolicy（包括其 Transformer、原 actor 和防守残差网络），只优化新增分支。

新组保留相同 201 维 actor 输入布局，关闭的预测特征固定为零、关闭的头不计算也不更新。共同参数显式从同一初始化复制。H0 仍接收相同公共上下文和当前牌面，只有历史向量固定为零。P 用相同事件嵌入，忽略事件先后；D 保留固定位置顺序，采用 32→2、展平 192→24，限制新增容量。P/GRU/D 的参数量不完全相等，配置中如实报告。

## 训练与主要比较

第一阶段为一个训练种子的匹配筛查：seed 20261023、12 轮、batch128、AdamW lr0.0005/weight_decay0.01，梯度裁剪1。各模型逐批接收完全相同的增强数据，冻结主干输出在当批共享，以减少重复计算。各新增分支参数独立，分别反向与更新。记录共同输入摘要和每轮步数以核验匹配。

全部组保留相同的行为克隆与防守/牌形排序损失；仅按组启用 risk BCE、0.5 payment Huber、0.25 rank CE。数据仍为128场训练、32场验证、32场测试，按原日期隔离。最后第12轮 `last.pth` 用于主要离线与对局比较，验证 BC NLL 最优权重仅另存，不参与对局选择。

H0−Baseline 包含新增4维公共上下文、状态/策略分支和额外训练的联合影响，不能仅归因为容量；H−H0 使用相同上下文，衡量新增历史表示。A−H、B−A、C−B 依次衡量模块联合增量。R−B 衡量顺位辅助监督，C−R 包含顺位预测输入及其 actor 梯度路径。它们不构成所有交互项的完整因果分解。

完整的 stop-gradient 四格实验留待必要时追加。八组主体筛查使用一个训练种子；针对顺位辅助监督，额外预先登记 seed20261024、20261025 的 B/R 配对复验，三个训练种子分别报告。登记时已观察到主体训练前3轮验证曲线，尚未读取本轮最终测试或新对局结果，因此该聚焦比较仍属于探索性分析。其他模块不能据此声称完成多训练种子验证。

## 对局与不确定性

固定原 seeds 71000–71007，四席轮换；speed、cautious、calling、frozen_neural 四池。每个版本128场完整半庄，新8组共1024场，加上重新核验的两个历史参照256场，共1280场。固定神经对手始终是旧防守模型，不随被测模型改变。初始状态相同，决策变化后的轨迹可以不同。

两个额外训练种子的 B/R 复验另有4个新版本、512场新对局，因此若全部复验完成，总计1536场新生成对局＋256场历史参照＝1792场不同的评估记录。历史参照被多个报告引用不重复计入这个总数。

Baseline/C-old 使用原牌谱缓存，核对引擎/规则/对手源代码与检查点哈希后，本轮重新精确重放。新组逐场运行和重放，保存动作、结果、审计牌谱以及文件哈希；隐藏日志仅供事后审计。

此外运行 `verify_reference_policies.py`：让当前两个参照策略及对应对手重新自主决策256场，要求每一步动作与终局结果都与原参照缓存一致。这样不只核对记录的合法性，也直接核验当前策略行为；原始参照文件保持不变。

主要比较为 frozen_neural 平均顺位；同时保留四池分项与汇总的和牌率、放铳率、终局点数、末位率、支付分布和立直后放铳比例。区间按8个对局种子聚类，保持同一 seed 的全部座位和风格共同重采样。这里是复用开发集，不是独立确认；多项比较不作稳定显著性声明。

## 命令

```powershell
# 初次运行：选择新目录，拒绝覆盖已有实验配置
python train_ablation.py --output ablation_results --epochs 12 --seed 20261023

# 全部权重完成后；独立场次可用4个进程并行生成，每进程PyTorch仍为2线程
python generate_ablation_games.py --directory ablation_results --workers 4
# 汇总并逐场精确重放；也支持不预生成、直接串行运行
python evaluate_ablation.py --directory ablation_results
python diagnose_ablation.py --directory ablation_results
python -m unittest discover -s tests -v
python summarize_ablation.py --directory ablation_results

# 使用某个消融组作完整半庄，不改变默认模型
python play_full_policy.py --checkpoint ablation_results/B/last.pth --seed 71000 --output ablation_results/example_B.json
```

复验种子完整复现（新实验目录；已存在配置时训练会拒绝覆盖）：

```powershell
foreach ($runSeed in 20261024,20261025) {
    $runDir = "ablation_rank_seed$runSeed"
    python train_ablation.py --output $runDir --seed $runSeed --variants B R
    python generate_ablation_games.py --directory $runDir --workers 2 --groups B R
    python evaluate_ablation.py --directory $runDir --groups baseline C-old B R
    python diagnose_ablation.py --directory $runDir
    python inspect_ablation_changes.py --directory $runDir
}
python inspect_ablation_changes.py --directory ablation_results
python summarize_ablation.py
python summarize_rank_replication.py
python verify_ablation_artifacts.py
```

评估支持 `--groups H0 H A B C D P R`，同一签名下可以重用已完成对局；签名不同则拒绝混用缓存。训练不覆盖旧实验，不提供未验证的中断恢复。

主要文件：`config.json` 固定方法与哈希；每组 `initial.pth`、`last.pth`、`best_validation_bc.pth`、`history.json`；`dependency_diagnostics.json` 固定旧模型输入遮蔽；`training_report.json` 离线指标和冻结核验；`match_report.json` 逐场和成对指标；`regression_outcomes.json` 复盘案例；`消融实验报告.md` 汇总实际结果。

停用任务指标为 null，不拿随机未训练头冒充离线指标。风险监督仍为可合法荣和，支付为不含未知加番的条件基础支付；没有改变其含义。
