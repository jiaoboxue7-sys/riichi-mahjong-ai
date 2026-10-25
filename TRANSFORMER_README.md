# Transformer 弃牌预测与 MLP 对照

## 文件

- `transformer.py`：牌种/张数 Embedding、手写多头自注意力、Transformer 层、34 类弃牌评分。
- `train_transformer.py`：从头训练原结构 MLP 与 Transformer，输出可复现对照。
- `test_transformer.py`：注意力前向/梯度数值校验、输入与非法动作校验、规则标签一致性检查。
- `transformer_results/`：固定数据集、各随机种子的最佳验证集模型和 `comparison.json`。
- `transformer_training.log`：本次训练日志。

## 运行

在本目录运行（需要已安装的 `torch` 和 `mahjong`）：

```powershell
python -m unittest test_transformer -v
python -u train_transformer.py
```

默认训练 1000 手、验证 200 手、测试 1000 手，训练 20 轮，随机种子为 42、43、44。
可通过 `--train-size`、`--val-size`、`--test-size`、`--epochs`、`--seeds`、`--output` 调整。
相同输出目录会复用对应固定数据集，并覆盖相同种子的本实验结果；原有两个 MLP 权重文件不受影响。

## 网络设计

输入是现有的 34 维牌数向量，每个位置为 0–4 张。34 种牌分别成为 token，
每个 token 为牌种 Embedding 加张数 Embedding，默认维度 32。
没有牌的种类同样保留，因为“缺少哪些牌”也是输入信息。
牌种 Embedding 已标识牌的身份，不再添加手牌排列位置。

自注意力显式实现 Q/K/V 投影、分头、`QK^T / sqrt(d_head)`、softmax、
与 V 相乘、拼接和输出投影，没有调用 `nn.MultiheadAttention` 或 `nn.Transformer`。
默认 4 个注意力头、1 层 Transformer、128 维前馈层、0 dropout。
每种牌的上下文向量经共享线性层输出一个弃牌分数。
网络输出原始 logits；训练及推理都使用 `mask_illegal_discards` 限制合法动作。

## 公平比较的约定

两种模型只获得同一个 34 维牌数输入；MLP 与现有网络结构及参数键完全一致。
本次重新训练 MLP，避免把不明训练历史的旧权重直接当作公平基线。

两种模型共享同一份固定、去重且互不重叠的训练/验证/测试划分。
标签沿用 `train_multi.py`：先最小化弃牌后向听数，再最大化有效牌数；
弃牌视为已知可见牌，所有并列最优动作均为正确标签。

两者共享多最优动作损失 `-log(sum(p[最优动作]))`、非法动作屏蔽、Adam、
学习率 0.001、batch size 64、20 轮及每个种子内的相同批次顺序。
按验证集损失选择 checkpoint，训练结束后才评估测试集。
这是一组相同训练预算的初步比较，未进行独立的超参数搜索，参数规模接近但并非精确相等。

记录规则最优准确率、最低向听数准确率、非法弃牌数、参数量、训练及验证耗时，
并报告每个种子的逐手配对表及 McNemar 精确双侧 p 值。
随机基准为测试手牌中均匀选择一种合法牌的期望准确率。
3 个种子共用同一测试集，因此不把 3000 次预测当作 3000 个独立手牌。
种子间标准差仅反映训练随机性，不能代替独立数据集上的泛化不确定性。

这里只比较随机合法手牌上的规则模仿能力，不代表真实对局胜率、牌谱表现或防守能力。

## 本次结果（2026-10-19）

固定数据种子 20261019，2200 手全部去重；CPU PyTorch 2.14.1，4 个线程。
按上述默认配置完成全部训练，并重新加载 6 份 checkpoint，复现全部测试指标。
5 项自动检查通过。

| 指标 | MLP | Transformer |
| --- | ---: | ---: |
| 参数量 | 14,946 | 14,049 |
| 种子 42：规则最优准确率 | 90.20% | 93.10% |
| 种子 43：规则最优准确率 | 89.70% | 92.90% |
| 种子 44：规则最优准确率 | 89.70% | 93.10% |
| 平均规则最优准确率 | 89.87% | 93.03% |
| 种子间样本标准差 | 0.29 个百分点 | 0.12 个百分点 |
| 平均最低向听数准确率 | 94.43% | 97.47% |
| 非法弃牌数（各次测试） | 0 | 0 |
| 平均训练及验证耗时 | 0.83 秒 | 4.67 秒 |

Transformer 的平均规则最优准确率高出 3.17 个百分点，随机合法牌种基准为 28.46%。
三个种子的 McNemar 双侧 p 值分别约为 1.08e-6、5.61e-6、3.10e-7，
均来自同一固定测试集上的逐手配对，不能视为三个独立测试集。
数据规则标注约耗时 52.8 秒，不计入网络训练时间。
完整逐轮损失、验证指标、最佳轮数及配对计数保存在 `transformer_results/comparison.json`。

## 加载与推理

以下示例使用训练种子 42 的 Transformer checkpoint；输入替换为自己的合法手牌。

```python
import torch
from transformer import MahjongTransformer, mask_illegal_discards

model = MahjongTransformer()
checkpoint = torch.load(
    "transformer_results/transformer_seed42.pth",
    map_location="cpu", weights_only=True,
)
model.load_state_dict(checkpoint["state_dict"])
model.eval()

# 示例：七种牌各两张，共 14 张；牌索引顺序与现有 MLP 相同。
hand = torch.tensor([2] * 7 + [0] * 27, dtype=torch.float32)
with torch.no_grad():
    logits = mask_illegal_discards(model(hand), hand)
    discard = logits.argmax().item()
print("弃牌索引（0–33）：", discard)
```
