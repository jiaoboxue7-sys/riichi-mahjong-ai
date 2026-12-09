# Riichi Mahjong AI

**基于 PyTorch 的立直麻将决策与强化学习研究项目**

本项目探索如何让模型从人类牌谱中学习决策，并通过强化学习和完整对局评估改进策略。项目不仅关注模型是否能预测牌谱中的选择，也关注这些决策能否转化为更好的实战顺位和得点。

> 项目结合监督学习、强化学习和完整对局评估，研究立直麻将中的策略决策。

## 项目内容

- **监督学习**：基于天凤牌谱训练模型，从合法候选行动中学习出牌等决策。
- **Transformer 策略网络**：使用 v6 模型处理麻将状态并对候选行动评分，探索公共信息的利用。
- **强化学习**：在预训练策略的基础上研究价值网络、最终排名奖励、局间奖励及混合奖励。
- **对局评估**：支持与规则对手、混合对手以及外部模型 Mortal 对局，统计顺位、得点、和牌与放铳等指标。
- **实验分析**：保留多随机种子、对照评估和训练过程记录，辅助比较不同策略和检查退步。

## 项目结构

| 文件 | 用途 |
| --- | --- |
| `v6_policy.py`、`v6_public_policy.py` | v6 策略模型与公共信息模型 |
| `train_v6.py`、`evaluate_v6.py` | 监督学习训练和评估 |
| `train_v6_external_timed.py` | 限时强化学习，支持不同优势估计方式和续训 |
| `v6_value_update.py`、`v6_round_reward_update.py` | 价值网络和局间奖励相关更新 |
| `evaluate_v6_general.py` | 模型对局与奖励方案对照评估 |
| `evaluate_external_mortal.py`、`mortal_bridge.py` | 与 Mortal 的对局评估及接口 |
| `run_reward_study.ps1` | 奖励方案实验的 PowerShell 入口 |
| `tests/` | 模型、训练和评估相关测试 |

## 环境准备

项目使用 Python 和 PyTorch。部分完整对局功能依赖 `riichienv`；外部对手评估还需要分别准备对应的第三方程序、模型及运行环境。

```powershell
# 在项目根目录执行
python -m pip install -r requirements-match.txt
```

上述依赖文件包含 `riichienv`，**不负责安装 PyTorch**。请根据自己的操作系统和硬件另行安装合适的 PyTorch 版本。部分外部对手还需要 Node.js 或其他依赖，具体取决于所运行的实验。

训练数据、模型权重、对局记录和第三方模型不包含在仓库中。运行具体实验前，请准备相应文件并检查脚本中的路径和默认配置。Mortal 是独立的第三方项目，本仓库只包含连接与评估代码。

## 常用入口

在项目根目录使用以下命令查看各脚本的参数：

```powershell
# 监督学习
python train_v6.py --help
python evaluate_v6.py --help

# 强化学习和对局评估
python train_v6_external_timed.py --help
python evaluate_v6_general.py --help
python evaluate_external_mortal.py --help
```

强化学习脚本提供 `terminal`、`mixed` 和 `adaptive` 三种优势估计选项；各选项的具体计算方式以代码和实验配置为准。续训时可使用 `--resume`，但必须指向包含对应训练状态的输出目录。

## 评估原则

对比模型时，应尽量固定对手、规则、初始权重和训练预算，并使用独立的评估随机种子。除平均顺位外，也应结合平均得点、各名次分布、和牌和放铳等指标，避免根据少量对局判断模型强弱。牌谱预测准确率与完整对局表现衡量的是不同能力，需要分别报告。

## 引用

如需引用本项目的研究快照，请使用 [v0.1.0 的 DOI](https://doi.org/10.5281/zenodo.24950260)。

## 实验数据

- [2026-12-06 实验结果与统计数据](research_data/2026-12-06/README.md)：初次评估、独立牌山重复实验、固定模型对照、回放消融和权重分布。
- [2026-12-09 实验结果与统计数据](research_data/2026-12-09/README.md)：P0 margin/南场诊断、E7 自适应融合强度配对评估、E7C vs E7B 共享牌山聚类汇总，以及同 checkpoint 离线/在线边际输入消融。

## 更多资料

- [v6 监督学习说明](v6_20261030/README.md) 和 [实现与验证记录](v6_20261030/IMPLEMENTATION_REPORT.md)
- [v6 Dropout 实验说明](v6_20261030/DROPOUT_README.md)
- [公共信息模型说明](v6_20261030/PUBLIC_CONTEXT_README.md)
- [训练数据扩展说明](TRAINING_EXPANSION_README.md)

