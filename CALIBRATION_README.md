# 冻结 B 组危险度后校准

本轮只拟合独立的概率变换，不训练神经网络，不做强化学习。使用
`ablation_results/B/last.pth`，原 checkpoint 不覆盖，默认推理仍为未校准。
完整数值和实验结论见 `calibration_results/危险度后校准实验报告.md`。

## 数据边界

- 固定原有按完整对局日期隔离的 train / validation / test。
- 只从 32 场 validation 提取 496,029 个候选弃牌 × 对手标签，其中 4,934 个正例；两种校准器都只拟合这些样本。
- 两个校准器先落盘并计算 SHA256，然后才读取 32 场 test 分片进行评估。test 有 524,859 个标签、5,093 个正例。
- 无测试集拟合、无重采样、无测试集调参或选择 checkpoint；同时报告两种预先指定方法。
- 标签表示“该对手当前能否合法荣和此弃牌”，并非实际策略放铳概率。仿真放铳率另行统计。

## 方法与输入位置

Platt 使用 `sigmoid(a * raw_logit + b)`，无类别权重，以 validation 二元 NLL 拟合，约束 `a >= 1e-8`，保证单调递增。本次 `a=0.98978784695, b=-0.21416221455`。

Isotonic 对 validation 的原始 sigmoid 概率先合并同值输入，再运行加权 PAVA，最小化平方误差。每个唯一输入的权重就是该输入的样本数。块内保持常数，块间线性插值，超出验证集输入范围时取边界值。本次 67 个单调块、134 个保存节点。无需安装 sklearn。

两者都作用于整个概率范围，避免只替换 `p>0.1` 而在阈值处产生不连续或违反整体单调性。另对固定的 `raw p>0.1` 子集报告过估程度。

`danger_calibration.py` 在原 B 网络 actor 入口替换六列：

| actor 输入列（从 0 开始） | 内容 | 本轮处理 |
|---|---|---|
| 0–142 | 原动作特征 | 完全一致 |
| 143–190 | 共享状态编码 | 完全一致 |
| 191–194 | 顺位特征（B 组为零） | 完全一致 |
| 195–197 | 三名对手危险概率 × 弃牌标记 | 用校准概率替换 |
| 198–200 | 上述概率 × 原条件支付预测 | 随校准概率重算 |

原始危险 logits、条件打点头、Transformer、GRU、actor 参数均不变化。非弃牌动作的这六列仍为零。原 `AblationPolicy.predict()` 源码不修改；包装器临时拦截 actor 输入，调用结束后移除 hook。一个 agent 实例在每个 worker 中顺序使用，不用于多线程并发调用。

校准文件独立于权重：`calibration_results/platt.json` 和 `isotonic.json`。文件包含模型哈希、数据清单哈希、validation 对局 ID、分片哈希、方法和参数；加载时拒绝不匹配的模型或模式。

## 实际运行

```powershell
# 首次拟合并评估；已有结果时拒绝覆盖
python run_danger_calibration.py
python regress_danger_calibration.py
python audit_calibration.py
python -m unittest discover -s tests -v
python evaluate_calibration.py --workers 4
python evaluate_independent_calibration.py --workers 4
python diagnose_calibration_matches.py
python summarize_calibration.py
```

需要重新拟合时，使用新目录，例如 `python run_danger_calibration.py --directory calibration_repeat`；随后对局可使用 `python evaluate_calibration.py --directory calibration_repeat --workers 4`。回归审计和中文报告脚本默认读取本轮 `calibration_results`，复现到其它目录时需相应调整其 root，不能把两个实验输出混用。

三种推理模式可直接切换：

```powershell
python play_full_policy.py --checkpoint ablation_results/B/last.pth --calibration raw --output calibration_results/demo_raw.json
python play_full_policy.py --checkpoint ablation_results/B/last.pth --calibration platt --calibrator calibration_results/platt.json --output calibration_results/demo_platt.json
python play_full_policy.py --checkpoint ablation_results/B/last.pth --calibration isotonic --calibrator calibration_results/isotonic.json --output calibration_results/demo_isotonic.json
```

此示例入口沿用原先三个 speed 对手；四种风格的正式匹配比较请运行 `evaluate_calibration.py`，不要把示例局混进正式统计。

## 对局与统计

1. 旧种子 71000–71007：复用上一轮 B 组 raw 的 128 场，不重新自主决策运行 raw；只新增 Platt / Isotonic 各 128 场。此组作为开发种子的匹配诊断。
2. 相邻新种子 91020000–91020007：在读取 test 前登记，三模式各新增 128 场。检查实际牌局后发现当前环境的相邻 seed 会重用后续局起手牌，这一组降为 pilot，不再称独立确认。
3. 修正组：`120000000 + 104729*i, i=0..7`，三模式各新增 128 场。这些种子在运行本组之前单独登记，没有按收益选择；校准器和网络保持不变。全部起手牌与宝牌布局检查跨种子重复数为零。
4. 每组都是四个座位 × 四类对手 `speed / cautious / calling / frozen_neural`。frozen_neural 始终用 `defensive_results/best.pth`。
5. 每模式每批 128 场；三批共 1152 条比较记录，其中 1024 场新生成、128 场复用。所有记录都进行强制动作精确重放，核对日志与终局指纹。
6. 修正组按 8 个间隔种子块做 5,000 次配对 bootstrap；同一种子的所有座位及相关对手条件一起抽样。报告平均顺位、平均终局分、和牌率、放铳率、末位率的差值和 95% 区间。和牌、放铳率使用各模式自己的总局数作分母；双荣和放铳计一次局数，支付分布可有两笔。
7. 两批连续种子的 nominal 区间撤回，不解释成有效的独立聚类置信区间。完整历史输出保留，修订见 `seed_independence_correction.json` 和 `independent_preregistration.json`。前一轮消融的连续种子区间也受这一问题影响，仍需用间隔种子复核，不能沿用其独立性假设。
8. 旧种子、pilot 和修正组分别报告；修正组 frozen_neural 下的放铳率和平均顺位为重点，其它指标为探索性结果，无多重比较显著性承诺。没有重复起手牌能排除本轮观察到的重用问题，并非仅靠哈希证明 RNG 所有统计独立性质。

## 如何解释回归和结果

原四个案例只记录动作是否改变，不把“必须继续选择原动作”作为校准策略的通过条件。必须通过的是原始 logit 逐位相等、前 195 列 actor 输入相等、网络权重哈希相等、概率合法和动作合法。

全量 held-out 审计还对 20,399 个决策检查上述不变量。对局报告另查找真实轨迹第一次分歧，在完全相同的公开历史上重新推理并保存手牌、牌河、候选动作、原始 logits 和校准概率。

Isotonic 在拟合集上的 ECE 接近零是拟合性质，不代表泛化成功；以 test 指标和独立种子对局作证据。即使离线变好、对局没有收益，也不能仅凭这一次实验证明 actor 是唯一问题：影响可能很小、样本量不足、概率目标与策略放铳有差异，或概率与 actor 训练分布发生偏移。下一项可检验的是 stop-gradient 四格消融，区分输入特征与多任务梯度影响；本轮不执行它。

本环境仍是当前固定版本的研究对局后端；精确重放证明本次记录可重复，不等于全部规则已获天凤官方认证。
