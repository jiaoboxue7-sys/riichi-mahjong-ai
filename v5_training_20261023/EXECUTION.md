# v5 正式训练记录：先训练，gold 冻结后再最终评估

2026-10-23 用户调整执行顺序：可以先训练 v5，等 gold 补齐并冻结后再最终评估。本记录只放行本次 v5 训练；历史预注册文本与原始权重保留。gold 仍要求严格晚于旧库最大日期、至少 100 场、5 个日期，不更换隔离口径，不评分中间候选或现有未达标 gold。

## 冻结配置

- 新模型：128 宽、4 层、4 头、669,058 参数，局部牌型特征启用，从零初始化。
- 对照：既有 v4-B（128 宽、2 层），保持现有 checkpoint 不变。
- 数据：`tenhou_data_v2` 原划分，train 1,890 场/1,174,080 决策、validation 63 场/39,716 决策；manifest 哈希和从训练集计算的类别权重与 v4-B 一致。
- 同一随机种子 20261020，AdamW lr=0.0003、weight_decay=0.01、clip=1.0、batch≤256、花色增强、最多 32 轮 cosine、5% warmup；早停耐心 4。
- 只按验证集加权 NLL 最低选权；分类护栏与预注册阈值不变。
- CUDA、10 个 CPU 线程，使用已验证语义等价的 array 管线、cache=0；不整库预载。当前内存较紧张，避免预载或大缓存。
- 新输出目录 `tenhou_imitation_v5`，执行器拒绝复用任何既有输出目录，包括未产生 best.pth 的部分运行。

可复核的训练入口（本次由后台执行器运行，勿再次执行覆盖同一任务）：

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
python -u train_tenhou_imitation.py --data tenhou_data_v2 --output tenhou_imitation_v5 --width 128 --layers 4 --heads 4 --epochs 32 --lr 0.0003 --schedule cosine --warmup-frac 0.05 --patience 4 --deterministic 1 --seed 20261020 --threads 10 --device cuda --pipeline array --cache-mib 0 --dump-predictions
```

不带 `--evaluate-test`，不传 gold 数据目录。只导出最终最佳模型的验证集预测。训练入口启动时对旧库所有 shard（含旧 test）做字节哈希校验，这是完整性检查；旧 test 不进行样本解码、模型评分或选权。gold 不参与训练或选权。

## 证据与结束处理

- `launch.json`：实际参数、环境、源码/数据/基线哈希。`frozen_sources/` 保存相应输入快照。
- `preflight_tests.log`：管线、模型和牌谱编码共 33 项测试通过。
- `supervisor_tests.log`：后台执行器正常完成、拒绝复用目录、拒绝测试评分标志、处理非零退出共 4 项测试通过，全部使用临时合成文件，未启动正式训练。
- `protected_before.json`：启动前重新核验的 5,524 个旧数据/权重文件，含 219 个权重文件，与前一阶段一致。
- `training.log`：真实逐轮日志；`status.json`：running/complete/failed。只有训练成功、旧 test 指标为空且旧文件哈希仍一致时才标记 complete。
- 完成后执行器自动生成 `protected_after.json` 与 `candidate_frozen.json`，冻结本次候选产物哈希。失败时保存日志并标记 failed，不自动重训、降配或切换设备。

环境沿用 Python 3.12.4、PyTorch 2.14.1+cu130、NumPy 2.5.3，无新增依赖；GPU 为 RTX 4060 Laptop。与 v4-B 的科学对照是同数据和优化配方下的深度变化；语义等价的数据管线用于运行加速，不声称两次训练实际更新预算完全一致。

## 最终评估边界

训练期间不下载或评分 gold。未来须先在独立于模型结果的规则下补齐并冻结 gold，核验零交集，再冻结评价脚本和基线，对最终 v5、v4-B、v3 各评分一次并按牌谱聚类配对比较。当前训练结果只能说明验证集表现，不能证明 gold 泛化或实际棋力。

完整对局评估的对手池、种子和座位安排仍需在开跑前固定，本次执行器不新增对局。单训练种子的结果不能证明跨训练种子稳定。
