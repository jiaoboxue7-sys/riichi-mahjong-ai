# v4 修复复现说明

所有命令在 `C:\pytorch_majang` 执行。实际环境为 Python 3.12.4、PyTorch 2.14.1+cu130、NumPy 2.5.3，已有本地 RiichiEnv 0.4.10。无需安装或升级。`python` 指向 inventory.json 中的已验证解释器；此沙箱内 `py -3.12` 未发现 Python。

本页不包含启动 v5、完整训练、抓取数据或新对局的命令。已有原始数据和权重不可覆盖。重现会重新评分旧测试集，计入额外使用，不能据此调参。

## 结果阅读入口

- `../V4_RESULTS.md`：修订的结论、护栏与聚类统计。
- `PIPELINE_REPORT.md`：分段计时、三次吞吐、内存、等价性和失败记录。
- `*_identified.npz`：最终 v2 预测，含候选数和权重哈希。中间 `*_v2.npz` 是本次新生成的过渡产物，非最终比较入口。
- `*_cluster_verified.json`：正式牌谱聚类比较；`*_coverage_recheck.log` 记录额外完整 split 校验后同一统计的复算。
- `original_sources/`：修改前实现与报告；`source_changes.diff`、`source_manifest.json`：修改证据。
- `integrity_before.json`、`integrity_after.json`：原始权重、数据和历史结果完整性。

## 单元与语法检查（不训练）

```powershell
python -m unittest tests.test_v4_repair tests.test_full_policy tests.test_tenhou_imitation tests.test_mahjong_experiment_statistics
python -m py_compile train_tenhou_imitation.py tenhou_pipeline.py v4_statistics.py compare_runs.py dump_predictions.py benchmark_tenhou_pipeline.py benchmark_tenhou_confirm.py verify_tenhou_updates.py
```

单元测试使用工作区临时目录。包括小型临时模型更新验证，不写候选 checkpoint。

## 只读预测与聚类统计

先创建一个新输出目录；如已存在结果，使用另一个新目录名，程序会拒绝覆盖。

```powershell
New-Item -ItemType Directory -Path .\v4_repair_reproduction -ErrorAction Stop
python dump_predictions.py --checkpoint tenhou_imitation_v4_A/best.pth --split validation --output v4_repair_reproduction/A_validation.npz --device cuda --threads 10
python dump_predictions.py --checkpoint tenhou_imitation_v4_B/best.pth --split validation --output v4_repair_reproduction/B_validation.npz --device cuda --threads 10
python dump_predictions.py --checkpoint tenhou_imitation_v3/best.pth --split test --output v4_repair_reproduction/v3_test.npz --device cuda --threads 10
python dump_predictions.py --checkpoint tenhou_imitation_v4_B/best.pth --split test --output v4_repair_reproduction/B_test.npz --device cuda --threads 10
python compare_runs.py --a v4_repair_reproduction/A_validation.npz --b v4_repair_reproduction/B_validation.npz --split validation --output v4_repair_reproduction/validation_cluster.json
python compare_runs.py --a v4_repair_reproduction/v3_test.npz --b v4_repair_reproduction/B_test.npz --split test --output v4_repair_reproduction/test_cluster.json
```

没有 CUDA 时显式改成 `--device cpu`。预测评分本身不更新权重。`dump_predictions.py` 必须显式给 split；`--limit` 可用于只读冒烟，但正式 compare 要求完整 split，拒绝缺失牌谱/决策。

默认 compare 要求新的身份格式，并核对实际 manifest、完整 split、类别权重、候选顺序签名、标签和样本顺序。乱序直接报错，不自动重排。

旧四字段 dump 只能显式加 `--legacy-unverified`，输出是历史动作级区间且身份未充分验证，不能用作修订报告的主统计。

## 工程验证与基准

下列命令不进行完整训练。`equivalence` 和 `traversal` 只遍历/评分；`steps`、confirm、updates 在临时副本上累计每管线/设备 135 次优化步骤，不保存模型。请按顺序执行，不要并发跑计时。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
python benchmark_tenhou_pipeline.py --stage equivalence --output-dir v4_repair_reproduction
python benchmark_tenhou_pipeline.py --stage traversal --output-dir v4_repair_reproduction
python benchmark_tenhou_pipeline.py --stage steps --output-dir v4_repair_reproduction
python benchmark_tenhou_confirm.py --output-dir v4_repair_reproduction
python verify_tenhou_updates.py --output-dir v4_repair_reproduction
```

每个基准在开始前检查输出是否已存在，拒绝无意重复更新。原始基准入口固定为 `v4_repair/original_sources/train_tenhou_imitation.py`，请保留该备份。首次 64 场旧实现分段剖析和完整性基线由 `audit_v4_repair.py` 生成；不要再次执行该一次性脚本覆盖基线。

## 实现复杂度与兼容性

- 新组批按每批实际候选特征量线性 gather/pad；工作内存为最多八场原始数组、当前批 padded Tensor 加有界缓存，不建立全库 padded Tensor。
- 聚类统计先按牌谱聚合，单项约 `O(N + R*C)` 时间，`O(N + R + C)` 内存；N 为动作数、C 为簇数、R 为重采样次数；采样按小块进行。
- 数据管线可选 `--pipeline array --cache-mib 0`；`--pipeline legacy` 为默认回退。`--cache-mib 128` 是可选有界缓存，非整库预载；0 禁用，进程退出即释放，程序接口 `ShardCache.clear()` 可显式清空。
- 没有充分证据时不默认开启新管线：CPU 短步骤未见稳定收益。GPU 是否使用 array，按本次基准及今后真实负载判断。
- 旧 checkpoint 键名、模型结构、目标损失、候选动作顺序和增强语义保持。训练脚本现在只有显式 `--evaluate-test` 才在训练后评分测试集，未指定时报告对应字段为 null；`--dump-predictions` 默认仅导出验证集。此项为有意防止自动使用测试集的行为修正。
- 当前任务未运行修改后的完整训练入口。因此训练主流程的整轮性能未测；已完成真实批次、loss、梯度、更新以及完整只读评分验证，不能称为完整训练验收。

## 本次实际执行记录

1. 原始 inventory/哈希/源码备份和前 64 场分段剖析：`python audit_v4_repair.py`。
2. 现有 A/B 验证集、v3/B 测试集各只读导出一次，输出到 `*_v2.npz`；随后 `python finalize_v4_predictions.py` 只重新核验身份并补充候选数/权重哈希，输出 `*_identified.npz`，不额外评分。
3. 两组 compare 各进行初始聚类统计、最终格式统计与完整覆盖校验复算；这些步骤仅使用已有预测，不运行模型。
4. `python repair_v4_report.py` 修订报告及历史文档勘误，复算原 256 场记录，不新增对局。
5. 三个 benchmark stage、预热复核、真实三步更新检查均已实际执行，原始日志同名保留。
6. 最终 39 项测试通过；最初临时目录权限和测试输入失败保留日志并已修复。语法检查通过。
7. `python finalize_v4_repair.py` 核验保护文件并生成工程报告和源码清单。

未启动 v5 训练。
