# v6 Dropout=0.1 与诊断权重保存

日期：2026-10-31。已实现、完成验证；未启动正式训练。

## 固定范围

- `profile=dropout010`，protocol=`v6-reg-dropout010-v1`，仅允许D臂256/8/8、new recipe。
- 主干已有24个Dropout模块（注意力、FFN和残差）均为0.1；立直辅助头GELU后单独Dropout=0.1。
- 输入特征、合法mask、86维schema、四项损失及±r/2合并规则不变，无标签平滑或额外辅助损失。
- 总参数/优化器参数均为4,728,066。新增Dropout不消耗初始化随机数，不改变已有权重键名；同seed初始化与原p=0模型逐参数一致。
- AdamW lr=3e-4、weight_decay=0.01；5% warmup+cosine；40轮，无早停；batch=256，micro=128，前反向OOM时可回退64。
- 只用原`tenhou_data_v2`：train 1,890场/1,174,080条，validation 63场/39,716条。
- 清单SHA256固定`7742b579c83b0599e108901189d8682e27900cfc065e317e01ae0fa33569b582`；没有读取5000场数据集或其验证分片，没有读取test/gold特征和标签。
- 模型与优化器FP32，保持既有损失FP64计算/求和规则。没有新增依赖。

## PowerShell命令

以下只给用户手动执行，编程agent没有启动正式训练。直接调用Python，避免本机.ps1执行策略问题。

```powershell
Set-Location -LiteralPath "C:\pytorch_majang"

# 仅预览，不创建模型、输出目录或训练任务。
python train_v6.py --arm D --seed 20261030 --recipe new --width 256 --layers 8 --heads 8 --profile dropout010 --data tenhou_data_v2 --device cuda --micro-size 128 --cache-mib 512 --plan-only

# 手动执行这一行后才启动正式40轮训练。
python -u train_v6.py --arm D --seed 20261030 --recipe new --width 256 --layers 8 --heads 8 --profile dropout010 --data tenhou_data_v2 --device cuda --micro-size 128 --cache-mib 512
```

新输出：`C:\pytorch_majang\v6_20261030\regularization_20261031\D_dropout010_20261030\`。
同一目录存在时拒绝覆盖，不支持隐式续训。其余种子可分别使用20261031、20261101；本轮只交付首个种子的启动命令。
原`D_20261030`训练结果、v5权重、5000场数据准备代码及所有数据均保持原样。

### CPU 内存不足时

`numpy ... Unable to allocate` 表示 CPU 内存分配失败；`--micro-size` 只控制 GPU 前反向微批。
数组管线遇到分片加载或批次组装的 `MemoryError` 时，会发出警告、清空并禁用分片缓存，
然后重试同一操作一次，不改变 batch=256、样本顺序、随机数消耗或花色增强。
若仍失败，则显式报错，需要释放系统内存或检查 Windows 页面文件容量。
禁用缓存后仍需保留当前八场分片和一个批次，不能保证在任何系统内存条件下运行。

检查点当前只保存模型与指标，没有 AdamW 状态，不能原样续训。
重新运行需指定 `--output` 为 `v6_20261030` 内尚不存在的目录，并可用 `--cache-mib 0`
禁用可选缓存；已有结果不会覆盖。`--plan-only` 支持预览自定义输出路径。

## 新产物的含义

| 文件 | 选择规则 |
|---|---|
| last.pth | 最后一轮 |
| best_diagnostic_primary.pth | 不筛护栏，主指标最高；并列按弃牌NLL更低；完全并列保留较早epoch |
| best_diagnostic_nll.pth | 不筛护栏，普通验证NLL最低；并列按主指标与弃牌NLL顺序；完全并列保留较早epoch |
| best.pth | 只有至少一个epoch通过全部原护栏才生成；护栏内主指标最高，保持原规则 |
| best_diagnostic.json | 保持原“最接近护栏”的指标诊断记录，不保证与两份独立诊断权重为同一epoch |
| report.json | 记录主选权、两份诊断权重各自路径/epoch/哈希/护栏状态 |
| history.json / config.json / predictions.npz | 每轮指标、完整配置与被主选规则选中的best或last逐条预测 |

诊断权重只代表某一诊断指标较好，不表示通过护栏或验收。元数据包含`selection`和`guardrails`。
完成训练时记录整个run是否结束、总更新数，以及所选epoch当时的`selected_updates`，不改变诊断权重的参数。
如果全程没有合格epoch，主报告仍对应last；用户可另行显式评估诊断权重。

新权重仍为full-policy-v2，额外记录严格子schema `v6-dropout-v1` 的两种Dropout概率。
旧v2缺少该字段时按历史p=0恢复；新profile缺少或配置矛盾时报错。旧85维/full-policy-v1 API未改变。
推理调用eval关闭Dropout，输出稳定。新旧正则化protocol不能混用做A相对正式验收。

每轮新增`evaluation.opportunity.auxiliary_bce`：只在机会窗口且人类选riichi/discard的样本上计算，记录分子/分母。
人类杠/和等窗口保持全动作监督，但不进入该BCE；空子集value=null。

## 已执行的验证

```powershell
python verify_v6.py tests --suite v6 --output v6_20261030/dropout_implementation_20261031/tests_final
python verify_v6.py smoke --profile dropout010 --updates 20 --output v6_20261030/dropout_implementation_20261031/gpu_short20
python evaluate_v6.py --checkpoint v6_20261030/D_20261030/last.pth --schema full-policy-v2 --data tenhou_data_v2 --output v6_20261030/dropout_implementation_20261031/legacy_v6_recheck --device cuda
```

上述验证输出目录已存在，重复运行需选择新输出名。

- 单元测试30项通过、0失败、0跳过；全部使用人工fixture，无对局引擎实例。覆盖p=0回归、p=0.1随机性/随机状态复现、eval确定性、初始化与参数量不变、保存加载、非法概率/损坏schema、profile隔离、BCE分母及诊断权重跨epoch保存。
- 真实原训练分片上20次GPU更新；有效batch=256、micro=128×2，梯度有限；保存加载输出完全一致。预热5次，测量15次，平均141.76ms/update；峰值allocated约712.35MiB、reserved784MiB。本次短测与此前100步测试时段和输入范围不同，不用它们直接推断固定性能差值。
- 旧v6第40轮checkpoint在原39,716条验证上的主要计数、普通NLL和weighted NLL与历史报告一致。这个回归不是新Dropout模型的准确率结果。
- 已验证--plan-only返回40轮、188,163次更新、原数据哈希、两处p=0.1、wd=0.01及独立输出路径；没有创建正式run目录。
- p=0保持整批/微批梯度数值一致测试；p=0.1按相同micro配置和随机状态验证重放、计数与一次step，不错误要求不同随机mask之间逐参数一致。

运行环境为既有torch 2.14.1+cu130、numpy 2.5.3、riichienv 0.4.10、RTX 4060 Laptop。
没有证据证明正则化后的准确率或牌力提升；需要用户之后正式训练并检查原护栏。
