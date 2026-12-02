# riichi-mahjong-ai
Transformer-based Riichi Mahjong AI

## v6 行为克隆实现（2026-10-30）

新增独立的 `v6_policy.py`、`v6_losses.py`、`train_v6.py`、`evaluate_v6.py`、
`v6_common.py` 和 `verify_v6.py`。旧 85 维模型、旧训练器及本地对局默认模型保持原样。
v6 D 臂复用现有 Transformer，使用 256/8/8、86 维候选、合法动作可用性、立直辅助头和分支损失。

安装前提、实际验证过的命令、输入输出示例、四臂正式命令及限制见
[v6 使用说明](v6_20261030/README.md)；完整结果见
[v6 实施验证报告](v6_20261030/IMPLEMENTATION_REPORT.md)。
本轮仅完成实现、开发验证基线复核和 100 次 GPU 更新短测，未启动正式训练或四臂实验。

## v6 Dropout 独立试验（2026-10-31）

`train_v6.py --profile dropout010` 固定 D 臂256/8/8、主干及立直辅助头
Dropout=0.1、AdamW weight_decay=0.01，继续使用原 `tenhou_data_v2`。
新增最佳主指标和最低普通验证NLL的诊断权重，合格best门槛不变。
旧默认仍为Dropout=0，既有实验目录和权重不覆盖。

PowerShell命令、输出含义和验证记录见
[Dropout使用说明](v6_20261030/DROPOUT_README.md)。该试验已完成单元测试和20步GPU短测，
未由编程agent启动正式40轮训练。


## 强化学习与评估

项目包含 v6 策略、价值网络、局间奖励、混合对手训练，以及对 Mortal 的对局评估脚本。`train_v6_external_timed.py` 支持限时训练，`evaluate_external_mortal.py` 用于外部对手评估；运行参数请使用相应脚本的 `--help` 查看。

Mortal 为独立第三方项目，需要单独安装和配置；训练数据、模型权重及对局日志保存在本地，不包含在此仓库中。不同实验结果需要在相同对手、规则和评估条件下比较。
