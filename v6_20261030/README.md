# v6 使用说明

本轮已实现并验证，未运行 40 轮训练或四臂实验。输入是固定 `tenhou_data_v2` 的 train/validation 分片；输出均位于本目录的新子目录。已有子目录一律拒绝覆盖。以下命令在仓库根目录 `C:\pytorch_majang` 执行，PowerShell 可用。

## 依赖与环境

- Python 3.12.4（标准库负责命令行、文件、测试和报告）。
- torch 2.14.1+cu130（模型、优化器、GPU）；numpy 2.5.3（分片和统计）。
- 既有 `.test_deps` 的 riichienv==0.4.10（旧模块导入链和旧回归）。RTX 4060 Laptop，8 GiB 级别显存。
- 未新增或重装依赖。实际验证过的检查命令：

```powershell
python -c "import torch,numpy; print(torch.__version__,numpy.__version__); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory)"
python -c "import env_adapter"
```

本机依赖已经可用，未执行安装命令。若另一环境出现旧依赖缺失，仓库现有安装方式为 `python -m pip install --target .test_deps -r requirements-match.txt`；它仅修复既有 riichienv 依赖，不能替代正确版本的 PyTorch/CUDA。安装后必须重新检查真实导入，不能用 stub。

## 已执行的命令与输入输出

以下输出目录已存在，再次执行时请更换新名称。

```powershell
python evaluate_v6.py --checkpoint tenhou_imitation_v5/best.pth --schema full-policy-v1 --data tenhou_data_v2 --output v6_20261030/baseline_recheck --device cuda --baseline
python evaluate_v6.py --checkpoint tenhou_imitation_v5/best.pth --schema full-policy-v1 --data tenhou_data_v2 --output v6_20261030/baseline_final --device cuda --baseline
python verify_v6.py configs --output v6_20261030/configs
python verify_v6.py census --output v6_20261030/corpus_census
python verify_v6.py tests --output v6_20261030/tests_initial
python verify_v6.py tests --suite context-and-v6 --output v6_20261030/tests_passed
python verify_v6.py tests --suite v6 --output v6_20261030/tests_v6_acceptance
python verify_v6.py smoke --updates 100 --output v6_20261030/short_test_100
```

`tests_initial` 保存原始失败现场：旧 full_policy/tenhou 的 16 项已通过，包括用户特批的一次完整对局；context 测试的临时目录断言与最初的运行器重定向冲突，另有两项新测试断言需要修正。中间复跑目录与最终 v6 专项日志均保留。修正后 context 23 项、新测试全部通过，没有跳过；没有重复运行完整对局。

- 基线评估输入：显式 checkpoint、显式 schema、固定清单与验证分片；输出 `report.json` 和 `predictions.npz`。
- 例：基线报告 `evaluation.discard_tile` 为 `{"numerator":22195,"denominator":30446,"value":0.7289955987650266}`，并保留 3 列立直矩阵、4 列响应矩阵、变体统计、普通/加权 NLL。
- `census` 仅读取 train/validation，校验所有分片哈希，输出机会与响应窗口计数。test/gold 分片和标签未读。
- `smoke` 固定新建 256/8/8 模型，train 自然批次，最多 100 次优化器更新；输出短测 `last.pth` 与逐更新报告。该权重仅证明实现能训练，不能作为正式实验或准确率证据。
- 测试人工数据和模型仅写系统临时目录或 `v6_20261030/tmp`；本机统一使用后者。旧测试的临时目录常量只在运行器内临时重定向，实际断言、依赖和引擎未替换。

## 正式训练命令（仅交付，未执行）

每次训练固定 40 轮、无早停、从头初始化。单一入口通过 recipe 和容量开关区分四臂；不接受 `--index-arm`、旧初始化权重或情境重采样。

```powershell
python train_v6.py --arm A --seed 20261030 --recipe old --width 128 --layers 4 --heads 4 --data tenhou_data_v2 --device cuda
python train_v6.py --arm B --seed 20261030 --recipe new --width 128 --layers 4 --heads 4 --data tenhou_data_v2 --device cuda
python train_v6.py --arm C --seed 20261030 --recipe old --width 256 --layers 8 --heads 8 --data tenhou_data_v2 --device cuda
python train_v6.py --arm D --seed 20261030 --recipe new --width 256 --layers 8 --heads 8 --data tenhou_data_v2 --device cuda
```

全部 4×3 组配置在 `configs/`，完整命令在 `configs/formal_commands.ps1`。它是待用户主动运行的命令清单，没有自动执行。
每个种子在各臂使用相同的八场分组、自然样本顺序、花色置换及精确更新预算；组尾按真实有效样本数归一化。模型与优化器参数 FP32；CE/BCE 及其求和以 FP64 计算，避免极端有限 FP32 logits 的相减溢出；未启用 AMP。初始 micro=128，前反向 OOM 时重试 64，保持有效 batch=256、网络结构不变；step 期间 OOM 明确失败，避免重试部分更新。

训练输出：`v6_20261030/<arm>_<seed>/config.json`、`history.json`、`last.pth`、`report.json`、`predictions.npz`。仅存在满足护栏的 epoch 才写 `best.pth`，否则写 `best_diagnostic.json`，记录失败项。护栏内按人类弃牌牌种一致率最高、并列按条件弃牌 NLL 最低选权；74.40% 主指标目标单独验收，不作为写 best 的门槛。

## 显式评估新权重与事后验收

下列命令的文件需先经正式训练产生，本轮未执行：

```powershell
python evaluate_v6.py --checkpoint v6_20261030/D_20261030/last.pth --schema full-policy-v2 --data tenhou_data_v2 --output v6_20261030/D_last_eval_01 --device cuda
python evaluate_v6.py --checkpoint v6_20261030/D_20261030/best.pth --schema full-policy-v2 --data tenhou_data_v2 --output v6_20261030/D_best_eval_01 --device cuda --posthoc-a v6_20261030/A_20261030/report.json
```

A/C 仍使用 `full-policy-v1`；B/D 使用严格的 `full-policy-v2`，记录 86 维、辅助头与结构。schema 不符、哈希不符、空候选、非法标签、合法分数非有限值均报错，不回退。旧 checkpoint 可由统一评估器显式加载。新模型可用独立 `V6Agent` 推理，未加入本地模型列表，未修改 `local_game.py` 默认值。

逐条预测复用 `v4_statistics.write_identified`，schema 为 `tenhou-predictions-v2`，保存 game ID、decision、原 85 维有序候选签名、真实/预测候选与类型、CE，以及弃牌/机会派生统计。可用 `v4_statistics.aligned/cluster_ratio` 按整场牌谱聚类配对；本轮没有正式多臂/多种子结果，不输出跨种子置信区间。权重采用冻结 addendum 的 FP64 值及哈希；早期工具 `validate_manifest_coverage` 硬编码 FP32 权重口径，不适用于此 FP64 身份，未修改旧工具，不能静默混用历史预测文件。

评估只看 `final_logits.argmax`，不强制类型；条件弃牌指标仅作诊断。辅助 sigmoid 和最终 softmax 立直概率分别输出。验证集已反复参与开发，所有数字均为**开发验证**，不能称盲测；短测不证明准确率提升或牌力提升。
