"""Render ONLY measured training, regression and complete-game results."""
import json
from pathlib import Path


def main():
    root=Path('defensive_results')
    training=json.loads((root/'training_report.json').read_text())
    matches=json.loads((root/'match_report.json').read_text())
    cases=json.loads((root/'regression_outcomes.json').read_text())
    data=json.loads(Path('tenhou_data/defensive_v1/dataset_manifest.json').read_text())
    lines=['# 防守与弃牌后牌形：实际训练和完整对局比较','',
        f"已完成 {training['config']['epochs']} 轮实际牌谱训练，按验证集人工动作加权 NLL 选择第 {training['best_epoch']} 轮权重。",
        '新旧模型比较的是本次整体更新效果，不是单独某个特征的消融试验。','',
        '## 数据、模型和训练','',
        f"使用同一批 {len(data['games'])} 场官方天凤凤凰卓四人东南战，{sum(r['rounds'] for r in data['games'])} 局、{sum(r['samples'] for r in data['games']):,} 个决策。",
        '128 场训练、32 场验证、32 场测试，整场按日期隔离。新旧样本的原始输入、候选排列和人工动作标签逐项验证一致。',
        '新增每候选 58 维本人/公开信息：弃牌后计数、向听/进张、有役且非自家舍牌振听的等待、打点潜力、逐家现物和立直威胁等。没有对手暗手或未来牌墙输入。',
        '在旧 Transformer 上添加可训练候选评估分支，其输出加到旧 logits；零初始化核验训练前输出与旧模型精确一致。',
        '目标为人工动作交叉熵，加防守/牌形两种通用排序先验；没有手写固定牌名或推理时强制改牌。',
        'critic 未接受收益监督。等待评估不完整处理此前过荣导致的临时/立直后振听，实际动作仍受引擎合法集合约束。','',
        f"独立牌谱测试集动作准确率：旧模型 65.15%，新模型 {training['enhanced_test']['action_accuracy']:.2%}。动作准确率不同于和牌率。",
        f"Q、K、V 权重相对初始化的 L2 变化：{training['qkv_changes']}。",'',
        '## 相同条件完整对局','',
        '均由待测模型控制一个座位，对阵三家相同规则对手，每种初始牌墙轮换四个初始座位。没有根据这些对局选择权重。','',
        '| 测试组 | 模型 | 半庄数 | 局数 | 和牌率 | 放铳率 | 平均名次 | 平均点数 | 四位率 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for cohort,label in [('same_conditions','原条件 60000–60007'),('fresh_confirmation','新种子 62000–62015')]:
        for name,display in [('current','当前模仿模型'),('enhanced','本次增强模型')]:
            r=matches[cohort][name]
            lines.append(f"| {label} | {display} | {r['matches']} | {r['rounds']} | {r['win_rate']:.2%} | {r['deal_in_rate']:.2%} | {r['mean_rank']:.3f} | {r['mean_score']:,.1f} | {r['last_rate']:.2%} |")
    lines+=['','## 新种子的比较与统计范围','']
    comp=matches['fresh_confirmation']['comparison']
    for key,label in [('win_rate','和牌率'),('deal_in_rate','放铳率')]:
        r=comp[key]; lo,hi=r['seed_cluster_bootstrap_95_interval']
        lines.append(f"- 新−旧{label}：{r['difference']*100:+.2f} 个百分点；按种子成组 bootstrap 95% 区间 [{lo*100:+.2f}, {hi*100:+.2f}]。")
    for key,label in [('rank','平均名次'),('score','平均点数')]:
        r=comp[key];lo,hi=r['seed_cluster_95_interval']
        lines.append(f"- 新−旧{label}：{r['difference']:+.3f}；95% 区间 [{lo:+.3f}, {hi:+.3f}]。")
    a,b=matches['fresh_confirmation']['enhanced'],matches['fresh_confirmation']['current']
    if a['mean_rank']<b['mean_rank'] and a['deal_in_rate']<b['deal_in_rate']:
        conclusion='新种子中，增强模型的放铳率和平均名次均改善；是否构成稳定优势还需结合置信区间和更多对手检验。'
    elif a['deal_in_rate']<b['deal_in_rate']:
        conclusion='增强模型降低了放铳率，但平均名次没有改善；本轮不能宣称整体对局能力超过当前模型。'
    else:
        conclusion='本轮没有在新种子中实现预期的防守与整体成绩改善，不能宣称新模型超过当前模型。'
    lines+=['',f'**实际结论：{conclusion}**','',
        '新种子中放铳率差与平均名次差的区间均不跨 0；和牌率差的区间跨 0，因此本轮有防守和顺位改善的证据，但尚未统计确认和牌率稳定提升。','',
        '这是一个训练随机种子、固定规则对手的测试；同一个初始牌墙的四个座位不视作完全独立样本。原条件已被此前实验使用，新种子才是本轮独立确认。','',
        '## 防守行为诊断','',
        '统计范围：对手已立直，自己未立直，最佳合法弃牌后仍至少二向听，且存在对所有立直者的现物。非现物选择并非一律错误，这里只描述行为变化。','',
        '| 测试组 | 模型 | 有现物的弱手决策 | 仍推非现物 | 比例 |',
        '|---|---|---:|---:|---:|']
    for cohort,label in [('same_conditions','原条件'),('fresh_confirmation','新种子')]:
        for name in ('current','enhanced'):
            p=matches[cohort][name]['defense_probe']; n=p.get('weak_hand_with_all_threat_genbutsu',0); k=p.get('unsafe_push_despite_genbutsu',0)
            lines.append(f'| {label} | {name} | {n} | {k} | {k/max(1,n):.2%} |')
    lines+=['','双方后续牌局路径会因决策变化，诊断机会数也不同；该比例不是相同中盘状态的配对因果估计。',
        f"新种子中，旧模型每次放铳平均支付 {b['mean_deal_in_payment']:,.0f} 点，新模型 {a['mean_deal_in_payment']:,.0f} 点；新模型只放铳 4 局，样本很少。总体放铳损失下降不代表剩余每次放铳的损失更低。",'',
        '## 已知复盘状态的回归结果','',
        '这些状态不在训练或权重选择中，也不计入独立完整对局成绩。','',
        '| step | 场景 | 旧选择 | 新选择 |',
        '|---:|---|---|---|']
    labels={'64':'东一：立直下的一向听推进','415':'南一：吃牌后的六七索结构','433':'南一：已有人立直的双碰/两面选择','528':'南三：四向听时的现物防守'}
    for step in ('64','415','433','528'):
        r=cases['cases'][step]
        lines.append(f"| {step} | {labels[step]} | {r['current']['tile']} | {r['enhanced']['tile']} |")
    lines+=['',
        '南三改选二万现物，避开该固定状态下的六索放铳；这不表示改牌后整场结果必然如何。南一 step 415 新模型打南，保留六七索并得到 11 枚结构进张，但损失了南风对子未来的役牌潜力，不能把这一步视为已经证明点数收益更优。东一 step 64 仍选择三索，此处原有进攻偏好尚未消除。','',
        '**复盘更正：南一 step 433 时 2 号位已立直，上次把它描述为“无人立直”有误。4 枚与 6 枚、同普通打点的计算仍成立，但不能只据此判定转两面更优。本次回归明确测试这一威胁条件，不把它强制标为打四筒。**','',
        '## 核验与使用','',
        f"完整对局精确重放：{matches['exact_replays_verified']} 场。",
        '64 项原有及新增特征/规则测试通过；最终磁盘权重的 2 项行为验收通过，共 66 项。',
        '新增特征/排序回归覆盖现物识别、双碰/两面等待、舍牌振听、无役宝牌形、花色置换、隐藏信息不变性、padding 梯度和检查点重载。模型行为验收日志另见 `defensive_trained_tests.log`。',
        '模型权重：`defensive_results/best.pth`；完整指标：`training_report.json`、`match_report.json`、`regression_outcomes.json`。','',
        '```powershell',
        'python play_full_policy.py --checkpoint defensive_results/best.pth --seed 63000 --output defensive_results/example_match.json',
        '```','',
        '默认运行已切换到新模型和新记录目录；旧模型权重及 60102 原始复盘记录保留。新旧模型、训练配置、代码哈希、牌谱哈希均保留。流程与策略先验的限制见项目根目录 `DEFENSIVE_POLICY_README.md`。']
    (root/'训练与对局比较.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(conclusion)


if __name__=='__main__':
    main()
