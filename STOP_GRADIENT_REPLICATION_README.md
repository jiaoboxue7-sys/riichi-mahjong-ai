# 三训练种子 × 32个新间隔对局种子复验

F0G0 与 F1G0 的训练模型各3个，默认防守模型保持原样。监督训练协议沿用上一轮，新增危险度输入仍取冻结 B 提供器的原始概率；G0 的辅助危险梯度不进入共享编码。没有强化学习或校准。

实际结果与证据统一保存于 `stop_gradient_replication_results`。主协议是其 `preregistration.json`：新训练种子20261028/20261029/20261030，32个新对局种子 `220000000+104729*i`，i=0..31。每个检查点512场，6个检查点3072场，加共享默认对照512场，共3584条正式半庄记录。每条记录均需完成精确重放，跨种子起手重用必须为零。

训练代码保持原样，其子目录配置中的旧8个评估种子及单种子描述不用于本轮评估。新评估器只读取根目录登记的32种子和3个训练种子。保存验证最佳权重用于留档，正式对局统一使用固定12轮的 `last.pth`，不根据测试或对局成绩选权。

训练与对局生成器支持指定目录，已登记目录不会被覆盖：

```powershell
python replicate_stop_gradient.py register --directory new_replication
python replicate_stop_gradient.py train --directory new_replication
python evaluate_stop_gradient_replication.py generate --directory new_replication --workers 8
python evaluate_stop_gradient_replication.py audit --directory new_replication --workers 8
```

登记器会拒绝已经使用的训练或评估种子。因此新一轮真正独立确认需要先修改**新副本**中的预先选择的种子，不应拿相同32种子再次声称全新确认。已完成目录支持生成阶段缓存核验和重新回放；已有部分训练配置时不会静默续训。

本轮默认目录在训练完成后一次性执行回归、对局、回放、全套测试、统计和报告：

```powershell
python finish_stop_gradient_replication.py --wait-for-training
```

默认目录各阶段也可分别执行；最终报告需要结构化测试记录：

```powershell
python regress_stop_gradient_replication.py
python verify_stop_gradient_replication.py
python stop_gradient_replication_stats.py
python summarize_stop_gradient_replication.py
```

统计同时重采样训练种子及对局种子，保持座位、风格、两模型之间的配对。默认模型512场只计算一次；绝不把共享对照复制成独立重复。所有率保留各模型自身总局数分母，主要结果对训练种子等权。详细口径、局限与结果见最终中文报告。
