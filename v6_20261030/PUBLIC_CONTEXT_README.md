# 公开输入补全：已实现，未启动正式训练

日期：2026-10-31。用户确认的数据范围：`tenhou_data_5000` 的 5,000 场训练集，以及与原来完全相同的 63 场开发验证集。旧数据、权重、默认网页模型和 GRU 均未修改。

## 已实现

- 输入由 34×20 牌面、32 维全局扩为 **34×21、46 维**；候选仍为原 85 维，进入 v6 时按原规则派生为 86 维。
- 新牌面通道：自己已知的物理牌 ID 并集计数，包括自己手牌、公开牌河、副露和宝牌指示牌。鸣走的同一张河牌只计一次。
- 新全局 14 维：局号 one-hot 4、剩余活牌山张数 1、自己门前标志 1、相对座位的各家开放副露数量 4、各家暗杠数量 4。
- Transformer **256/8/8**、FFN 512、主干及立直头 **Dropout=0.1**、AdamW **weight_decay=0.01**、lr=3e-4、有效 batch 256、5% warmup+cosine、四项损失、合法屏蔽和原行为门槛不变。
- 参数 **4,731,906**，增加 3,840。新增输入列初始为零，共同参数与同 seed 的原模型初始化一致；新增列可收到梯度。
- 独立 checkpoint 格式 `full-policy-v3-public-context`；旧 `full-policy-v1/v2` 仍按原规则加载。提供显式 `PublicContextAgent`，不改变 `local_game.py` 默认模型。
- 保留 `last.pth`、通过行为门槛才生成的 `best.pth`、`best_diagnostic_primary.pth`、`best_diagnostic_nll.pth`。诊断模型不会冒充合格 best。

## 来源核验

实际核验显示，当前玩家观察中的事件可能只是一个片段。不能用该片段中的摸牌次数计算剩余牌数，本次实现不依赖这种计数。

局号使用公开的 `Observation.kyoku_index + 1`，逐局与原 XML `INIT.seed[0] % 4 + 1` 对照；场风和庄家也一起核对。已验证当前单局 reset 在这些牌谱上正确保留该关系，无须修改旧回放器。

剩余活牌山使用公开牌移动守恒：

```text
已摸牌数 = 牌河总张数 + 四张杠的数量 - 开放副露数量 + 当前自己手牌的额外一张
剩余活牌山 = 70 - 已摸牌数
额外一张 = 当前自己手牌张数 - (13 - 3 × 自己副露数量)，取值必须为 0 或 1
```

开放副露从牌河取走一张，杠比普通三张面子多一张。公开 snapshot 足以计算所需量，计算函数只接受受限玩家视图，不接受环境、标签、未来事件或牌山。

在回放审核中，另用裁判的 `len(environment.wall)-14` 作独立断言；这个标量只用于检查，不进入特征。对方暗牌和真实牌山内容从未传入新编码器。

完整缓存：

```text
C:\pytorch_majang\v6_20261030\public_context_20261031\cache_5000_checked
```

覆盖 5,000 场训练 + 63 场验证，共 **3,129,138** 个保留决策、53,541 局；其中 95,604 个决策发生在杠后。每条决策的局号和剩余牌数均通过核验。原输入、候选顺序、标签、kind 与原 shard 按内容身份精确对齐；不同响应枚举顺序恢复至原数组行。

- 训练：3,089,422 个决策，其中 2,374,571 个弃牌标签。
- 验证：39,716 个决策，其中 30,446 个弃牌标签，与原 63 场完全一致。
- 数据清单 SHA256：`5f51388656d0a5b252e6dec323d7e3256996f07bdf39a536a9a1a44846d2a446`。
- 新特征清单 SHA256：`7252502758d228df260bcc64532ad22b058028038c3b81a589a36eea5ad760d5`。
- 没有打开 test/gold 的特征、原始牌谱或标签文件。原始数据目录保持只读，新增内容仅写入独立 sidecar。

训练入口要求完整验证记录、正确哈希及同版本特征代码，缺失、过期、错位或坏缓存都拒绝使用。旧实验入口仍锁定原 1,890 场数据，没有放宽其保护。

## 测试与验证

结果记录位于 `public_context_20261031/tests_final.json`、`checks/report.json` 和缓存内 `verification.json`。

- 新旧 v6 相关测试共 46 项通过，无跳过。包括正常、边界、异常输入；鸣牌去重/暗杠/门前、牌山耗尽、隐私隔离、花色置换、数据对齐、坏缓存拒绝、无训练预览、有效计数/梯度、新旧格式保存加载和诊断权重生命周期。
- 单元测试只有人工小样本的优化器更新，没有真实数据训练。已有牌谱进行了裁判回放，不生成自主对局。
- GPU 在 128 条真实验证样本上只做前向与重载检查：有限合法分数、非法候选屏蔽、eval 确定性、重载完全一致；真实数据优化器更新为零。
- 旧第 21 轮模型完整复评原 39,716 个验证决策，主指标计数与 NLL 完全复现；旧权重未改动。
- 新模型没有经过训练，因此没有报告新准确率或牌力结果。GPU 前向显存记录也不冒充正式训练显存。

复跑测试：

```powershell
Set-Location -LiteralPath 'C:\pytorch_majang'
python -m unittest tests.test_v6_public tests.test_v6_policy tests.test_v6_evaluation tests.test_v6_dropout -v
```

只重新核验已有缓存，不训练、不重建：

```powershell
python -u build_v6_public_context.py --data tenhou_data_5000 --output v6_20261030/public_context_20261031/cache_5000_checked --verify-only
```

缓存已构建，不必再次 build。首次并行尝试因 Windows 内存不足失败，已改为 2 个进程并限制 OpenMP 线程，完整构建和核验通过。保留的未完成 `cache_5000` 目录不参与训练；只使用上面的 `cache_5000_checked`。

## 用户手动启动的 PowerShell 命令

直接调用 Python，避免 `.ps1` 执行策略问题。下面先创建一个新的输出路径变量，预览不会创建训练目录或模型。

```powershell
Set-Location -LiteralPath 'C:\pytorch_majang'
$publicRunStamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$publicRunDir = Join-Path 'C:\pytorch_majang\v6_20261030\public_context_20261031' ('D_public_5000_20261030_' + $publicRunStamp)

# 只预览：5000 场训练、原 63 场验证、40 轮、495230 次计划更新。
python -u .\train_v6_public.py --data .\tenhou_data_5000 --features public --seed 20261030 --device cuda --micro-size 128 --cache-mib 128 --output $publicRunDir --plan-only
```

你手动执行下一条才会从头开始正式 40 轮训练：

```powershell
python -u .\train_v6_public.py --data .\tenhou_data_5000 --features public --seed 20261030 --device cuda --micro-size 128 --cache-mib 128 --output $publicRunDir
```

运行目录已存在时会明确拒绝覆盖；这里不是断点恢复入口。时间戳只是生成新的实验目录，不会恢复上次优化器状态。`--cache-mib 128` 控制 CPU 原数组缓存，不改变有效 batch、网络或优化器参数。

## 如何判断是否值得进入 GRU 第二步

本次同时把训练牌谱从 1,890 场增加到 5,000 场。若只比旧 75.0443% 峰值，不能区分数据扩容和输入补全的贡献。因此提供同数据、同训练方案的基线模式；它保持原 20/32 维输入、Dropout=0.1 和 256/8/8。

如要做配对对照，可在当前运行结束后手动运行：

```powershell
$baselineRunStamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$baselineRunDir = Join-Path 'C:\pytorch_majang\v6_20261030\public_context_20261031' ('D_baseline_5000_20261030_' + $baselineRunStamp)
python -u .\train_v6_public.py --data .\tenhou_data_5000 --features baseline --seed 20261030 --device cuda --micro-size 128 --cache-mib 128 --output $baselineRunDir
```

两种模式的计划更新均为 495,230；共同参数初始化、原数据 shuffle、花色增强、损失、学习率时间轴和选权规则相同。诊断 weighted NLL 固定使用原训练集定义的权重，避免更换数据规模后变换指标含义；新的训练损失本来不使用这些类别权重。

比较各自最佳诊断权重及行为门槛，不用一方峰值对另一方末轮。重点看最终动作弃牌一致率、手切一致率、纯弃牌、NLL 与立直/鸣牌指标。若补全输入在相同 5,000 场基线上稳定改善，且行为没有退化，再考虑有序历史 GRU；目前没有实现或自动启动 GRU。

评估训练结束后的某个公开输入权重：

```powershell
# $publicRunDir 沿用上面实际训练目录。若换终端，先设置为实际路径。
$publicEvalDir = $publicRunDir + '_eval_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
python -u .\evaluate_v6_public.py --checkpoint (Join-Path $publicRunDir 'best_diagnostic_primary.pth') --features public --data .\tenhou_data_5000 --output $publicEvalDir --device cuda
```

诊断权重未通过门槛时仍是诊断模型。原验证集是反复使用的开发集，不当成盲测或牌力证明；提高一致率也不等于提高胜率。

## 主要文件

- `v6_public_context.py`：纯公开输入编码、公开守恒公式及在线编码。
- `build_v6_public_context.py`：只回放/对齐/核验已有 train+validation，输出独立缓存。
- `v6_public_pipeline.py`：有界缓存、校验与批次拼接，保留原采样与标签。
- `v6_public_policy.py`：21/46 输入、新格式权重、显式 agent。
- `train_v6_public.py`：固定结构和优化参数的 public/baseline 入口。
- `evaluate_v6_public.py`、`verify_v6_public.py`：新协议评价与无训练验证。
- `tests/test_v6_public.py`：新增测试。

旧 `v6_policy.py` 只增加显式公开格式分派及可覆盖的输入维数；旧 `train_v6.py` 只增加可选批次提供器和新协议的报告说明。原 1,890 场入口、损失实现、原始编码、环境适配器、回放器和 Transformer 未改动。
