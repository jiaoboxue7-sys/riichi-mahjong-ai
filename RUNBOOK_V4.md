# v4 运行手册（命令由你执行）

> 历史运行手册。当前任务仅修复统计和剖析数据管线，不执行本页的安装、训练或新对局命令。安全复现入口见 [v4_repair/REPRODUCE.md](v4_repair/REPRODUCE.md)。

对应方案：[TRAINING_PLAN_v4.md](TRAINING_PLAN_v4.md)。本页只讲"怎么跑"，判据与理由见方案文档。
所有命令都在工作目录 `C:\pytorch_majang` 下执行。

---

## 0. 我改了什么、验证到什么程度

| 文件 | 改动 |
|---|---|
| `full_policy.py` | `FullGamePolicy(width, use_local_patterns, num_layers=1, num_heads=4)`；单层时 `block` 仍是裸模块，**v1–v3 的 checkpoint 键名不变**；`save_policy` 记录 `num_layers/num_heads` 并把权重存成 CPU 张量 |
| `train_tenhou_imitation.py` | 新增 `--width --layers --heads --device --schedule --warmup-frac --patience --dump-predictions`；默认值等于 v3 的行为（32/1/4、constant、cpu） |
| `dump_predictions.py` | 新：对任意 checkpoint 导出逐样本预测（供配对检验） |
| `compare_runs.py` | 新：配对 bootstrap + 精确 McNemar + 按类别分解 |
| `screen_match.py` | 新：256 场/臂配对筛查，哈希种子 + 布局指纹查重 |
| `preflight_v4.py` | 新：设备/确定性/步时自检 |
| `run_v4.ps1` | 新：把下面每一步包成 `-Stage`，带日志与防覆盖检查 |

已验证（在本机、用你的环境实测）：

- v3 checkpoint 载入 + 存回往返正常，参数量 21,826；B 臂 128×2 为 **404,098**；
- 4 场迷你数据集上完整跑通 1 轮训练（**只是脚本冒烟，不是 v4 训练**），产出 `report.json` 与三个预测 dump；
- `compare_runs.py` 自比对（同一份 dump）：差值恒 0、McNemar n=0；
- `screen_match.py` 4 场冒烟：种子/布局指纹、按座位汇总、按簇自助法都正常；
- 既有单测 16 项通过（`tests.test_full_policy`、`tests.test_tenhou_imitation`）。

---

## 1. 装 CUDA 版 torch

当前 `2.14.1+cpu`，驱动 592.82 / CUDA 13.1，所以装同版本的 cu130 轮子：

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.1+cu130"
```

校验：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

期望输出 `2.14.1+cu130`、`True`、`NVIDIA GeForce RTX 4060 Laptop GPU`。

装完先跑单测，确认没有回归：

```powershell
python -m unittest tests.test_full_policy tests.test_tenhou_imitation
```

**回滚**（若 CUDA 版不可用）：

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1+cpu"
```

装不上或不想装也没关系：下面每条命令把 `--device cuda` 换成 `--device cpu` 即可，A 臂约 0.7 小时、B 臂约 4.5 小时。

---

## 2. 跑之前先自检（30 秒）

```powershell
python preflight_v4.py --device cuda --width 128 --layers 2 --heads 4
```

它做四件事：打印 torch/驱动/显存；建 404k 参数模型跑 3 步；**从同一随机种子重跑一遍并逐参数比对**（`deterministic_replay` 必须是 `yes`）；打印 step 时间与 32 轮估算。

若输出 `determinism check failed`，先别开跑，把结果发我——那意味着 CUDA 路径上要改协议（`--deterministic 0`），属于方案变更。

---

## 3. 基线：v3 在测试集上的逐样本预测

```powershell
python dump_predictions.py --checkpoint tenhou_imitation_v3/best.pth --data tenhou_data_v2 --split test --output v4_baseline/predictions_test.npz --device cuda --threads 10
```

约 1–2 分钟。产出 `v4_baseline/predictions_test.npz` 与同名 `.json`（含样本数 29140、精确匹配 0.7274、加权 NLL 0.6071——应与 `tenhou_imitation_v3/report.json` 一致，可用来确认管线没走偏）。

---

## 4. A 臂（对照，32 宽 × 1 层，32 轮 cosine）

```powershell
python train_tenhou_imitation.py --data tenhou_data_v2 --output tenhou_imitation_v4_A --width 32 --layers 1 --heads 4 --epochs 32 --lr 0.0003 --schedule cosine --warmup-frac 0.05 --device cuda --threads 10 --seed 20261020 --dump-predictions
```

CPU 实测约 0.7 小时；CUDA 通常几十秒一轮（以 preflight 为准）。

## 5. B 臂（容量，128 宽 × 2 层，同样 32 轮 cosine）

```powershell
python train_tenhou_imitation.py --data tenhou_data_v2 --output tenhou_imitation_v4_B --width 128 --layers 2 --heads 4 --epochs 32 --lr 0.0003 --schedule cosine --warmup-frac 0.05 --device cuda --threads 10 --seed 20261020 --dump-predictions
```

CPU 实测约 4.5 小时。

两臂除了宽/层以外参数完全一致；都是**从零训练**（不加载 v2/v3 权重），这样"容量"是唯一变量。

> 断点续训没有实现：中途失败就删掉输出目录重跑（脚本会拒绝覆盖已有 `best.pth`）。

---

## 6. 比较

**决策看验证集**（A vs B，同一批 39,716 条）：

```powershell
python compare_runs.py --a tenhou_imitation_v4_A --b tenhou_imitation_v4_B --split validation --output v4_comparison_validation_AB.json
```

**测试集只报一次**（B vs v3，同一批 29,140 条）：

```powershell
python compare_runs.py --a v4_baseline --b tenhou_imitation_v4_B --split test --output v4_comparison_test_B_vs_v3.json
```

输出含：准确率差 + 配对自助 95% 区间、精确 McNemar（b/c 与 p 值）、加权 NLL 差、按类别分解。

---

## 7. 对局筛查（256 场/臂）

```powershell
python screen_match.py --candidate tenhou_imitation_v4_B/best.pth --opponent tenhou_imitation_v3/best.pth --clusters 64 --seats 4 --output v4_screening_B_vs_v3.json --threads 10
```

64 个种子 × 4 个座位 = 256 场；候选每场坐不同座位，另外三家是 v3。约 40–60 分钟（CPU）。

判读：主指标是 `summary.mean_rank` 与其 95% 区间。这个规模只能排除 **≥0.14** 的顺位退化，不能证明变强——报告里必须这么写。`duplicate_layout_fingerprints` 必须为空；不为空说明种子布局仍在复用，先停下查。

---

## 8. 跑完怎么判

| 结果 | 结论 |
|---|---|
| B 在验证集准确率 95% 区间排除 0、且差 ≥ 1.5 pp，加权 NLL 也降 | 容量是瓶颈，按方案进入下一档 |
| B 赢 A 但 < 1.5 pp | 容量有效但不够，先加一档（128×4 或 256×2） |
| 区间跨零或 B 更差 | **容量不是瓶颈**，转数据与 look-ahead 特征 |
| B 赢但测试集没跟上（< 74.5%） | 记下"验证-测试不一致"，检查是否 32 轮内过拟合 |

---

## 9. 常见故障

- **`禁止运行脚本`（Execution Policy）**：`run_v4.ps1` 被策略挡住时，直接用上面的 `python ...` 原命令；或 `powershell -NoProfile -ExecutionPolicy Bypass -File .\run_v4.ps1 -Stage A`。
- **`CUDA was requested but torch.cuda.is_available() is False`**：CUDA 版没装上，换 `--device cpu`。
- **`Choose a new output directory`**：目标目录已有 `best.pth`，脚本拒绝覆盖。要重跑先改名或删除。
- **显存不足**：B 臂在 8 GB 卡上占用很小，正常不会发生；若发生，先把 batch 相关代码改成可配（当前固定 256），别直接降 `--layers`——那会改变变量。
- **中途断电/关窗**：目录里残留半成品，删掉重跑；`best.pth` 只在验证改善时写入，不会留下半个文件。

---

## 10. 用包装脚本（可选）

```powershell
.\run_v4.ps1 -Stage status          # 看 torch / 目录 / 磁盘 / 数据集
.\run_v4.ps1 -Stage install-cuda
.\run_v4.ps1 -Stage preflight
.\run_v4.ps1 -Stage baseline
.\run_v4.ps1 -Stage A
.\run_v4.ps1 -Stage B
.\run_v4.ps1 -Stage compare
.\run_v4.ps1 -Stage screen
```

每个阶段都会把输出同时写到 `logs\<stage>_<时间>.log`，失败时抛出非零退出码。加 `-DryRun` 只打印命令不执行。


## 2026-10-22 事后勘误（不改变预注册规则）

原文为历史计划/运行说明，不能当成当前执行授权。A 实际运行了测试集；B 实际早停于 30 轮。筛查是 B 单席对三个 v3 的 256 场、64 簇，并非两臂各 256 场。现采用牌谱聚类区间，立直护栏仍判未通过；详见 V4_RESULTS.md。当前修复任务不安装依赖、不重训、不启动 v5。旧 compare 命令输出为历史数据，不要覆盖；新版预测要求身份验证，详见 v4_repair/REPRODUCE.md。
