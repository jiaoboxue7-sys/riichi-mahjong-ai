# 天凤凤凰卓牌谱模仿学习

## 本次数据与来源

原始牌谱直接来自[天凤官方牌谱索引](https://tenhou.net/sc/raw/)，未使用第三方镜像中的训练样本。选择 `scc` 凤凰卓（鳳凰卓）索引，再检查每场 XML 的 `GO` 与 `UN`：四人东南战、食断あり、赤宝牌あり，四个座位的记录段位均至少七段。

本次下载192场，分布在2026-01-01、02-26、04-24、06-19、08-15、10-10，每天32场；记录段位为七至十段，Rating范围2019.00–2302.21。按对局ID的哈希排序取样，没有根据赢家、和牌、役满或最终分数筛选。

完整的来源URL、原文件SHA-256、段位、Rating和索引文件记录在 `tenhou_data/manifest.json`。原文件约3MB，保存在 `tenhou_data/raw/`。`UN`中的昵称不会进入模型输入。

天凤官方对使用用途及自动下载有明确条件，公开可访问不等于开放数据许可。该流程串行下载、使用官方压缩索引并缓存，原始牌谱和衍生样本保留在本地，不提供镜像或再分发。对外服务或其他用途应先核对官方条件。自动下载约定见[官方原文](https://tenhou.net/sc/raw/)；下载端点与索引格式也参考了[houou-logs](https://github.com/Apricot-S/houou-logs)。

## 如何解析并生成样本

`tenhou_replay.py` 解析天凤XML中的初始手牌、摸牌、弃牌、副露位编码、立直、宝牌揭示、和牌、流局和最终点数。副露位编码参考并交叉核对了[TenhouDecoder实现](https://github.com/MahjongRepository/tenhou-python-bot/blob/master/project/tenhou/decoder.py)。

每局根据已知初始手牌、实际摸牌、岭上牌、宝牌和里宝牌约束建立一副136张物理牌的等价牌山；未在牌谱中记录的部分用剩余牌补齐。这不是恢复未知的原始牌山。该牌山仅供裁判环境回放，模型只接收 `player_view()` 输出的自家手牌与公开信息。

回放使用项目固定的 RiichiEnv 0.4.10 和天凤规则。每一个候选动作由环境独立生成；玩家的实际动作必须匹配合法动作，否则整场拒收。立直声明和立直弃牌分别作为两个决策处理。普通物理副本的等价动作沿用现有编码器合并，保留赤牌及摸切区别。

未记录的跳过动作仅在没有人吃碰杠或荣和打断响应窗口时生成。遇到副露或荣和，其他玩家的响应意图可能不明确，因此保守地丢弃这些跳过标签。本次排除了596个有歧义的响应。三家荣和中途流局只校验结果，不臆造三人的训练动作。

每局检查物理牌守恒、点数加供托守恒、摸牌序列、宝牌揭示顺序和结算点数；整场检查起始东一局25000点、跨局点数与供托连续性，以及最终 `owari`。本次192场、2036局全部通过。拒收记录保存在数据清单，不会留下部分对局作为训练样本。

## 数据划分与存储

| 集合 | 日期 | 场数 | 决策样本 |
| --- | --- | ---: | ---: |
| 训练 | 2026-01-01至06-19的四个取样日 | 128 | 79,703 |
| 验证 | 2026-08-15 | 32 | 19,324 |
| 测试 | 2026-10-10 | 32 | 20,399 |

整场和整日隔离，四个座位不跨集合。未按玩家身份隔离；同一位玩家可能在不同日期出现，但身份不是输入特征。

每场生成一个压缩 `.npz` 分片，包含 `tiles`、`global_state`、`actions`、`offsets`、`labels`、`kinds`，无对手暗牌、未来摸牌或里宝牌字段。特征存储为float16，送入模型时恢复为float32。`dataset_manifest.json`记录分片校验和、标签数量及逐局审计。

训练集的吃、碰、大明杠、暗杠、加杠分别为1108、1539、8、58、30个。大明杠样本很少，不能仅凭总样本量声称已学会所有副露。

## 训练方法

`train_tenhou_imitation.py` 训练现有完整动作Transformer。输入为可见牌桌与合法动作集合，目标为牌谱中实际选择的动作；不使用最低向听标签，也不使用和牌奖励。

损失为按动作类别加权的交叉熵。权重仅由训练集频数计算，为频数比的平方根并上限5，减轻弃牌与跳过占多数的问题。每个训练批次随机交换万、筒、索三种花色，牌桌特征和候选动作同步变换，字牌、自风与场风不变。此增强符合当前三种花色各一张赤五的对称规则。

本次从之前的局部结构初始化权重开始微调，因此包含旧权重的牌理基础；新增监督来自实际高手牌谱。最多16轮、AdamW学习率0.0003、权重衰减0.01，验证加权NLL连续4轮不改善则提前停止。`best.pth`仅按验证加权NLL选择，最终牌谱测试集与实战测试不参与选权重。

本阶段训练策略及共享Embedding/Attention/前馈层。价值头没有结果回归损失，不能将它称作已校准的和牌概率预测器。`best.pth`的元数据标记 `critic_trained=False`。牌谱动作准确率衡量模仿程度，不是规则最优率或和牌率。

## 运行方法

在 `C:\pytorch_majang` 中执行；当前使用已有CPU PyTorch、NumPy及项目内 `.test_deps` 的RiichiEnv。

```powershell
# 已下载文件和索引会被缓存复用；不要同时启动多个天凤下载会话。
python fetch_tenhou.py --games 192 --days 6

# 严格回放、按整场和日期划分、生成数据分片。
python build_tenhou_dataset.py

# 与本次一致：从现有完整策略初始化权重微调。
python train_tenhou_imitation.py --initialize-from full_policy_results/local_patterns/initialized.pth --epochs 16

# 另外从随机权重开始训练时，省略初始化参数，并使用新的输出目录。
python train_tenhou_imitation.py --output tenhou_imitation_results/from_scratch --epochs 16

# 实战比较并核验牌谱重放。
python evaluate_tenhou_imitation.py
python summarize_tenhou_results.py

# 四个座位都由新网络控制，完成半庄并核验重放。
python play_full_policy.py --checkpoint tenhou_imitation_results/best.pth --all-seats --seed 60100 --output tenhou_imitation_results/selfplay_example.json

# 解析、隔离、数据增强与已有环境/网络回归测试。
python -m unittest tests.test_tenhou_imitation tests.test_full_policy tests.test_full_game test_transformer -v
```

已有权重不会被覆盖。重跑训练时需更换 `--output`，对应实战评估通过 `--directory` 指定同一目录。

## 结果文件

- `tenhou_imitation_results/best.pth`：验证集选择的模仿学习权重。
- `initial.pth`、`last.pth`：训练前与最后一轮权重。
- `config.json`、`history.json`、`report.json`：配置、逐轮验证、独立牌谱测试及注意力参数变化。
- `match_report.json`、`match_traces/`：完整半庄对照和逐场牌谱。
- `tenhou_imitation_training.log`：实际训练输出。

完整实战采用60000–60007这8个新牌山种子，每个初始座位各一场。新模型、训练前同架构模型、原MLP、原Transformer、规则基线都对抗三个相同规则对手。对局路径会因动作不同而改变，比较区间按牌山种子分组计算。

本次数据规模是接通训练链路的起点，不代表足够训练成熟棋力。后续应依据独立牌谱和实战两种指标扩充数据、改进模型；不因牌谱准确率上升就推断和牌率必然提高。

## 本次实际结果

16轮训练后，独立牌谱测试的动作匹配率从39.17%升至65.15%。完整半庄对照各32场中，新模型和牌率22.62%、平均名次2.219；同条件规则基线为16.11%、2.500。相对规则基线的和牌率差为+6.51个百分点，按8个牌山种子组重采样的95%区间为[+3.81,+9.23]个百分点。

新模型实战实际执行40次吃、93次碰、11次暗杠、17次加杠。160场对照牌谱逐一重放一致，54项测试通过。结果只适用于本轮固定规则对手和小规模测试，不能作为天凤线上段位结论。

中文完整报告位于 `tenhou_imitation_results/训练结果.md`。后续防守与弃牌后牌形训练已将 `play_full_policy.py` 默认权重更新为 `defensive_results/best.pth`；复现本文模型时显式指定 `--checkpoint tenhou_imitation_results/best.pth`。新实验见 `DEFENSIVE_POLICY_README.md`。
