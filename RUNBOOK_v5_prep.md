# v5 前置准备 · 操作手册（命令由你执行）

范围：数据管线增量（已有）+ gold 下载/构建工具（本轮新增）+ v5 预注册（已冻结）。
**本轮不训练、不评分 gold、不新增对局。** 真实下载由你手动执行。

所有命令在 `C:\pytorch_majang` 执行，`python` 为已核验解释器（Python 3.12.4 / PyTorch 2.14.1+cu130 / NumPy 2.5.3）。

每步失败必须停止后续步骤。用以下约定让非零退出码真正中断：

```powershell
$ErrorActionPreference = 'Stop'
function step { param($Name, $ScriptBlock); Write-Host "`n== $Name ==" -ForegroundColor Cyan; & $ScriptBlock; if ($LASTEXITCODE -ne 0) { throw "$Name failed with $LASTEXITCODE" } }
```

---

## 1. 环境与内存预检

```powershell
python record_v5_baseline.py
```

产出 `v5_prep/baseline.json`：解释器/依赖版本、可用物理内存、受保护文件 SHA-256。当前实测可用内存很低（记录时刻约 0.25–0.53 GiB），因此整库预载被预算检查拒绝——这是预期行为，不是故障；用有界缓存即可。

## 2. 离线测试与无更新基准

先跑全部单元测试（含本轮新增 gold 测试；均用工作区临时目录，不写权重）：

```powershell
python -m unittest tests.test_gold_download tests.test_gold_build tests.test_v4_repair tests.test_full_policy tests.test_tenhou_imitation tests.test_mahjong_experiment_statistics
python -m py_compile fetch_tenhou_gold.py build_gold_dataset.py tenhou_pipeline.py train_tenhou_imitation.py v4_statistics.py compare_runs.py dump_predictions.py record_v5_baseline.py
```

无更新工程基准（不保存/不训练候选权重，输出目录须为**新目录**，重复执行会被拒绝）——这些结果已记录在 `v4_repair/PIPELINE_REPORT.md`，此处为可复现命令：

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
python benchmark_tenhou_pipeline.py --stage equivalence --output-dir v5_prep_reproduction
python benchmark_tenhou_pipeline.py --stage traversal   --output-dir v5_prep_reproduction
python benchmark_tenhou_pipeline.py --stage steps       --output-dir v5_prep_reproduction
python benchmark_tenhou_confirm.py --output-dir v5_prep_reproduction
python verify_tenhou_updates.py --output-dir v5_prep_reproduction
```

> 注意：`steps` / `confirm` / `updates` 在临时副本上累计优化步骤（每管线/设备 72–135 步），**不保存模型**，属于已声明的短步基准，不是完整训练轮次。

## 3. 真实下载（你手动执行）

先做一次不落牌谱的计划（会读取/缓存官方索引，但**不下载对局**）：

```powershell
python fetch_tenhou_gold.py --directory tenhou_data_gold --existing tenhou_data_v2 --existing tenhou_data --mode future-only --games 100 --min-dates 5 --dry-run
```

计划通过后再正式下载（`--refresh-index` 强制刷新缓存索引；断点续传会自动复用已通过校验的 raw 文件）：

```powershell
python fetch_tenhou_gold.py --directory tenhou_data_gold --existing tenhou_data_v2 --existing tenhou_data --mode future-only --games 100 --min-dates 5 --delay 1.0 --retries 3
```

- **进度日志**：dry-run 会打印 `fetching official index ...`、`official index: N entries`、每个被扫描索引的 `scan k: <name> date=...`，最后打印 `plan: X candidate games across D dates`。若终端长时间无输出，说明它正在下载逐日索引（每个约 2 秒），不是卡死。
- **日期预过滤**：索引文件名自带日期，`future-only` 只下载晚于旧库最大日期的那些索引，不再扫描全部 287 个。
- `future-only` 要求新日期**严格晚于**旧库最大日期；候选总场数或日期数不足时，dry-run 和正式命令均以退出码 **2** 结束，正式命令会在下载牌谱和更新 manifest 前停止，**不会**自动退回到 `new-dates`。
- **实测日期覆盖（2026-10-23）**：官方索引覆盖 `20260101..20261014`，严格晚于旧库最大日期 `20261010` 的只有 **4 天**（10-11、10-12、10-13、10-14）。因此 `--min-dates 5` 在 `future-only` 下**当前无法满足**，命令会以非零退出码结束——这是预期行为，不是故障。可选：等归档滚动出 ≥5 个新日期；或显式改用 `--mode new-dates`（与旧库所有日期不重叠，但不要求更晚）。
- 当前要求固定为 `future-only`，至少 100 场、5 个日期。日期不足时报告缺口并等待归档更新，不自动切换模式或降低门槛。
- 数量不足（有效牌谱 <100 场或 <5 个新日期）返回非零退出码，不放宽隔离条件。
- **跨日期采样（2026-10-23 修正）**：优先从已接收场数最少且尚有候选的日期取下一场；同日期按 ID 的 SHA-256 顺序，日期并列按日期顺序。失败候选不消耗配额，某日候选耗尽时由其他日期补足总量。只有场数和日期数同时满足才停止。
- **已有数据保护**：续传先校验已有 manifest 中的模式、隔离条件、raw 哈希与资格，保留已有记录；已有损坏文件或模式不符时明确失败，不覆盖或删除 raw。若已有 100 场只覆盖 1 日，补齐其他日期时允许总数超过 100，因为 100 是下限。已构建的 shards 和审计文件不会被下载脚本重建；下载补齐后需另行构建、审计，不能沿用旧审计。
- **本次在线复核**：独立目录 `gold_sampling_repair/archive_check` 刷新官方索引后，严格未来日期仍为 `20261011..20261014`（4 天），共 2,138 个索引候选；资格尚未逐场验证。缺 **1 个可用未来日期**，因此未下载牌谱、未重建现有 gold。现有 gold 仍是 100 场、1 个日期，距冻结要求缺 4 个已接收日期。详见 `gold_sampling_repair/REPORT.md`。

## 4. gold 构建（严格回放 + 全 test-only）

```powershell
python build_gold_dataset.py --directory tenhou_data_gold --existing tenhou_data_v2 --existing tenhou_data --min-games 100 --min-dates 5
```

产出 `tenhou_data_gold/dataset_manifest.json` 与 `tenhou_data_gold/gold_audit.json`。构建前先做交集审计，任何日期/ID/raw 内容哈希与旧库重叠即中止（`shards/` 不会产生）。

## 5. 不重叠审计与冻结

构建脚本已把交集审计写入 `gold_audit.json`（`intersection_is_zero` 必须为 `true`）。再独立复核受保护文件与 gold 清单哈希：

```powershell
python record_v5_baseline.py
python -c "import json; a=json.load(open('tenhou_data_gold/gold_audit.json')); print('intersection_is_zero =', a['intersection_is_zero'], '| accepted_games =', a['accepted_games'], '| accepted_dates =', a['accepted_dates'])"
```

gold 的规模、日期配额与筛选规则在**任何模型看 gold 之前**就已固定（见 `v5_preregistration.md`），冻结后不再改动。

---

## 正式 v5 训练与 gold 评分

**不放进一键脚本。** 训练命令（128×4、沿用 `tenhou_data_v2` 原口径、只用验证集选权、不自动评 test）与 gold 一次性配对评分，将在你授权后按 `v5_preregistration.md` 单独给出，并登记冻结哈希。

## 回退

- gold 工具是新增文件，删除即可，不影响既有训练/评估。
- 数据管线改动：`tenhou_pipeline.py`（新增预载预算检查三个函数）、`train_tenhou_imitation.py`（新增 `--preload`）。原实现备份在 `v5_prep/backup/*.orig`，差异见 `v5_prep/source_changes.diff`。回退 = 用 `.orig` 覆盖对应文件。
