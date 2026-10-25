# 跨日期采样修复与严格未来日期核查

日期：2026-10-23。结论：代码和回归测试已完成；严格未来归档仅有 4 个日期，距至少 5 个日期的要求缺 1 个。未补采牌谱、未重建 gold、未训练 v5、未评分 gold。

## 修改

- `fetch_tenhou_gold.py`：按已接收场数最少的日期优先取样；同日候选沿用 ID SHA-256 顺序，日期并列按日期排序。失败不计入该日期配额；日期耗尽后其他日期继续补足总场数。只有场数和日期数同时达标才结束。
- 在下载前同时检查候选场数、日期数。dry-run 和正式执行在覆盖不足时均以退出码 2 结束，不下载牌谱、不改 manifest，不切换隔离模式、不降低门槛。
- 续传先校验既有记录、raw 哈希、资格和模式，保留已接收记录。已有文件不覆盖、不删除；损坏的未接收候选明确拒绝，损坏的已接收记录使续传失败。已有 100 场、1 日时，在日期可满足的前提下允许追加到 104 场、5 日，保留原来的 100 场；100 是下限，不是上限。
- 候选 ID 去重，防止重复索引虚增可用场数；修复未显式传 `--existing` 时对 None 的遍历错误。
- `tests/test_gold_download.py`：补充多日期主循环、失败补位、稀疏日期、预检、原件保护、续传、隔离模式和默认 100 场/5 日期的测试。
- `RUNBOOK_v5_prep.md`：同步退出码、采样方法、数据保护和本次归档缺口。预注册阈值、训练代码及构建脚本未改。

仅使用 Python 标准库，无新增依赖。运行环境 Python 3.12.4；构建回归测试沿用项目已有依赖。

给定已排序的 N 个候选、D 个日期，平衡选择至多检查 T≤N 个候选：时间 O(N + T log(D+1))，空间 O(N + D)。上游候选排序最坏 O(N log N)，网络/磁盘读写耗时另计。门槛不足、候选不合格、日期耗尽、已有记录损坏或模式冲突均显式失败。

## 在线核查结果

真实刷新 `https://tenhou.net/sc/raw/list.cgi?old`，取得 287 个官方归档索引。在独立目录 `gold_sampling_repair/archive_check` 缓存索引，未触碰原数据目录。初次受限环境出现 DNS 失败；获准联网重试成功，日志为 `archive_check_live.log`。

旧库最大日期：**20261010**。保持 `future-only`、100 场、至少 5 个日期。

| 严格未来日期 | 索引候选数 |
| --- | ---: |
| 20261011 | 543 |
| 20261012 | 550 |
| 20261013 | 497 |
| 20261014 | 548 |
| 合计 | 2,138 |

这是索引筛选后的候选数量，未逐场下载和验证资格，不能当作已接收数量。候选场数不短缺，但日期仅 4 个，缺 1 个日期；即使全部合格也无法满足 5 日要求。命令按预期退出 **2**。未自动切换 `new-dates`，未下载任何新牌谱，需等待官方归档新增至少一个严格未来且具有合格牌谱的日期。

现有 gold 经只读校验仍为 100 场、1 个日期（20261011），距冻结要求缺 **4 个已接收日期**。上述归档缺 1 日与现有 gold 缺 4 日分别描述可用日期和已接收日期。已有 100 场和 shards 全部保留，未重新构建或冻结。

结构化结果：`strict_future_check.json`。

## 验证

```powershell
Set-Location C:\pytorch_majang
$env:TMP = Join-Path (Get-Location) '.test_tmp'
$env:TEMP = $env:TMP
New-Item -ItemType Directory -Path $env:TMP -Force | Out-Null
python -m unittest tests.test_gold_download tests.test_gold_build -v
python -m py_compile fetch_tenhou_gold.py tests/test_gold_download.py
```

结果：**31 项测试通过**，语法检查通过，见 `tests.log`。正常路径用 100 场/5 日验证每日期 20 场和确定性；边界覆盖 4 日、95 个候选、稀疏日期、日期资格筛选耗尽及 100 场/1 日续传；异常覆盖损坏 XML、哈希不符、模式冲突及重复索引。小规模原有单元测试只在临时目录使用合成数据，不改变真实要求。

另将两个关键测试运行在修复前脚本上：原脚本对可满足的 100 场/5 日期输入因全部取首日而退出 2；在仅 4 日时仍实际请求牌谱。修复后两个案例均通过。见 `regression_guard.log`；该日志中的旧实现失败为预期对照。

复查官方索引的命令：

```powershell
python fetch_tenhou_gold.py --directory gold_sampling_repair/archive_check --existing tenhou_data_v2 --existing tenhou_data --mode future-only --games 100 --min-dates 5 --refresh-index --dry-run --timeout 15 --retries 1
```

该命令只缓存/读取官方索引；不足时退出 2，满足时退出 0，退出 0 仅表示索引候选覆盖可满足，不保证逐场资格合格。本次缺口下没有执行正式下载或 gold 构建。

## 原件保护

修复前登记 **5,524 个已有数据/权重文件**（包括 219 个权重文件）的逐文件 SHA-256 与大小，修复后全部一致，无缺失。覆盖工作区全部 `tenhou_data*` 目录文件和扫描到的 `.pth/.pt/.ckpt/.safetensors` 权重；核查副本写入独立目录。

- 原始哈希：`protected_before.json`
- 核验结果：`protected_after_check.json`
- 修改前源码：`source_before_edit/`
- 源码差异：`source_changes.diff`

未运行训练入口、预测导出或 gold 模型评分。构建单元测试使用临时合成牌谱与替代回放函数，不读写真实 gold。
