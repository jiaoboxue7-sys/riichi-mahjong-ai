# 训练牌谱扩容至 5,000 场

入口：`expand_tenhou_training.py`。目标是 **5,000 场 train**，另保留原验证 63 场和测试 47 场；最终新目录共 5,110 场。不启动训练、优化器或模型推理，不生成模拟对局。

新目录：`C:\pytorch_majang\tenhou_data_5000`。原始 `tenhou_data_v2` 和历史实验保持原样。新清单只在补齐目标后写入，完成后必须检查 `expansion_audit.json` 的 `completed` 和 `passed`。

## 选择与验证

- 保留原 1,890 场训练牌谱，以及原验证、测试的逐场记录和分片字节。
- 新增 3,110 场，固定分配至 60 个新日期，每日 51 或 52 场，日期早于原验证日期 20261001。
- 新日期与 `tenhou_data`、`tenhou_data_v2`、`tenhou_data_gold` 的所有既有日期隔离。按游戏 ID 和原始内容 SHA-256 去重。
- 官方缓存索引确定候选；日期均匀间隔选择、日期内按 ID 哈希排序。要求四人赤牌食断半庄、四名玩家均至少七段、有终局记录。仅接受严格完整回放通过的牌谱；不按胜负、顺位、模型表现筛选。失败原因逐项留档。
- 全局请求间隔至少 1 秒，最多 4 个在途请求；单次请求超时 30 秒、最多 3 次尝试。连续 5 个候选下载失败时明确停止，不降低条件。缓存原始文件可续用，已接受记录和分片必须重新通过哈希校验。
- 原 gold 仅读清单和官方日期索引缓存；不打开 gold 特征分片，不产生 gold 预测。
- 最终逐文件核验所有新目录 raw/shard 哈希、分片结构、有效标签和计数；同时复核旧清单及构建源文件未变化。

## 依赖与命令

使用项目已有 Python 3.12、NumPy、PyTorch 和 `.test_deps` 中的 riichienv==0.4.10。PyTorch 仅为既有编码导入依赖；没有实例化神经网络。没有新增第三方依赖。

以下命令在 `C:\pytorch_majang` 的 PowerShell 执行。

```powershell
python -m unittest tests.test_training_expansion

# 仅首次创建计划；本次执行中已创建，不要重复执行。
python .\expand_tenhou_training.py plan --directory C:\pytorch_majang\tenhou_data_5000

# 下载、完整回放、构建；中断后相同命令可续传。
python -u .\expand_tenhou_training.py build --directory C:\pytorch_majang\tenhou_data_5000
if ($LASTEXITCODE -ne 0) { throw "扩容未完成；保留原目录和报错，修复原因后续传。" }

# 构建完成后，分别记录新旧下载批次并做完整复核；不联网，不训练。
python .\finalize_tenhou_expansion.py --directory C:\pytorch_majang\tenhou_data_5000
if ($LASTEXITCODE -ne 0) { throw "扩容核验失败。" }

Get-Content .\tenhou_data_5000\expansion_audit.json -Encoding UTF8
```

`finalize_tenhou_expansion.py` 保留两次下载的不同索引快照和哈希，生成 `source_provenance.json`，让合并后的来源清单与实际索引文件一致。它不改任何牌谱、分片、标签或划分。已完成的数据需要再次核验时，可运行 `expand_tenhou_training.py verify`；该命令不会下载、重建或训练。

构建期间可另开终端查看进度：

```powershell
Get-Content .\tenhou_data_5000\progress.json -Encoding UTF8
```

输入清单、源码或已接受文件变化时会报错，不静默覆盖。另一个进程持有 `expansion.lock` 时禁止并发构建。已存在的计划不能重新生成；需要不同协议时另建输出目录。

## 与训练协议的关系

本操作只扩容数据。旧情境采样标签、索引计划、固定 A/B 预算和 v6 配置仍对应旧数据清单，不能直接冒充新数据协议。特别是 `v6_common.py` 固定了旧清单哈希及 1,890/63 场计数；使用新数据训练前应另外准备并验证新协议。

不要将新旧验证、测试或 gold 合入训练，不要改旧清单哈希以绕过检查。原始天凤牌谱及衍生数据仅供本地研究，受原始来源使用条件约束；不上传或再分发。
