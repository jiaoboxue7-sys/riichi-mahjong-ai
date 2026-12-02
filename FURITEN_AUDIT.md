# 振听专项核验（2026-11-01）

结论：在当前实际加载的四人天凤预设后端中，未发现本次覆盖场景的振听执行错误。
新增 `tests/test_furiten.py` 共 21 项专项测试，连同相关回归共 91 项全部通过，无失败或跳过。
这是具体场景核验，不是全部天凤规则或全部振听局面的穷尽认证。

## 判定依据与实际调用链

- 项目规范第 6.2、6.3 节；外部依据为 [天凤官方手册](https://cdn.tenhou.net/man/)的四人规则。
- `env_adapter.player_view()` 从后端 `legal_actions()` 取得候选。
- `MatchAdapter.step()` 只接受这些合法候选的有效编号，再交给后端执行。
- `local_game.LocalGame.advance()` 和 AI 决策使用同一适配器；没有另一套网页端荣和判定。
- 本机参考源码：`.test_deps/source_reference/riichienv-core/src/state/legal_actions.rs`、`mod.rs`、`player.rs`。
  核验也直接运行已安装的编译模块，不以参考源码代替运行证据。

## 本次通过的场景

| 类别 | 检查内容 |
| --- | --- |
| 舍牌振听 | 一端为自己舍牌时两端均不能荣和；被碰走的舍牌仍计入；改变等待可解除 |
| 牌种与役 | 赤五和普通五按同一牌种判定；无役一端也参与舍牌振听及同巡振听 |
| 同巡振听 | 过荣后，同巡内同一种和另一种待牌均不能荣和；本人摸打后恢复 |
| 副露 | 他家逆巡碰牌不能清除本人的临时标记；本人碰牌后的打牌会清除临时标记 |
| 立直 | 包含真实立直宣告、接受及供托流程；过荣后跨本人摸打仍不能荣和；允许振听立直 |
| 自摸 | 舍牌振听、临时振听及立直后过荣都不妨碍满足条件的自摸 |
| 抢杠 | 正常抢加杠可和；舍牌／临时振听不能抢杠；放弃抢杠后不能立即荣和岭上后的弃牌 |
| 状态与入口 | 重置清除可见过荣标记、立直及牌河；玩家候选与引擎一致；非法动作编号被拒绝且状态不变 |

测试使用合法的 136 张实体牌排列；每次脚本动作均来自合法动作集合，并检查实体牌与点数守恒。
部分测试显式设置已成立立直或已有过荣标记，另有实际宣告立直的完整流程对照。
重置测试检查公开接口能读取的标记；隐藏的立直过荣状态另以跨摸打后的合法动作验证。

## 已有特征限制

`defensive_policy.py` 的 `furiten`、`ron_ukeire` 等弃牌后特征只估计舍牌振听，
未完整表示此前过荣造成的临时／立直后振听；该限制已记在 `DEFENSIVE_POLICY_README.md`。
这些特征不能当作“现在可以荣和”的证明。实际动作仍受后端完整合法集合约束。
本次保留现有特征与网络输入，未修改规则实现、数据集或已有权重。

天凤手册明确写有同巡标记在打牌时解除、他家逆巡副露不解除。
不能直接将其他规则集的“摸牌或鸣牌即解除”作为本项目预期。规则书 U4 的更广泛事件窗口仍保留核验边界。

## 复现

环境：Python 3.12.4，现有 `riichienv==0.4.10`；相关回归沿用项目已有 NumPy、PyTorch，没有新增依赖。
本次加载 `.test_deps/riichienv/_riichienv.cp312-win_amd64.pyd`，SHA-256：
`7488980b0c139c2c131ea0f03101f989f873def3fc3ba0fdd5bd779c83b94666`。
结论针对该实际模块，不推定所有同版本安装包的编译内容相同。

```powershell
python -m unittest tests.test_furiten -v
python -m unittest tests.test_furiten tests.test_full_game tests.test_local_game tests.test_win_details tests.test_defensive_policy tests.test_event_policy -v
```

第二条命令实际结果：`Ran 91 tests in 45.430s`，`OK`。
原 `run_full_game_tests.py` 的覆盖报告仅加载原 `test_full_game.py`，其旧 R11 partial 标记不包含这里新增的专项测试。
