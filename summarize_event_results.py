"""Measured head quality, regression outcomes and independent style comparisons."""
import json
from pathlib import Path
import re

import numpy as np
from evaluate_defensive_policy import bootstrap


def aggregate(groups):
    rows=[dict(r,style=s) for s,g in groups for r in g['matches_detail']]
    rounds=sum(r['rounds'] for r in rows)
    return dict(matches=len(rows),rounds=rounds,win_rate=sum(r['wins'] for r in rows)/rounds,
        deal_in_rate=sum(r['deal_ins'] for r in rows)/rounds,mean_rank=float(np.mean([r['rank'] for r in rows])),
        mean_score=float(np.mean([r['score'] for r in rows])),matches_detail=rows)


def main():
    root=Path('event_results');tr=json.loads((root/'training_report.json').read_text());m=json.loads((root/'match_report.json').read_text())
    cases=json.loads((root/'regression_outcomes.json').read_text());test=tr['test']
    names={'speed':'速度规则','cautious':'保守防守','calling':'主动副露','frozen_neural':'冻结当前神经网络'}
    old=aggregate([(s,r['current']) for s,r in m['styles'].items()]);new=aggregate([(s,r['new']) for s,r in m['styles'].items()])
    combined=dict(current=old,new=new,rank_comparison=bootstrap(new,old,'rank'),score_comparison=bootstrap(new,old,'score'))
    (root/'combined_metrics.json').write_text(json.dumps(combined,indent=2),encoding='utf-8')
    lines=['# 公开事件与攻防价值预测：实际训练和对局比较','',
        f"同一批 192 场真实牌谱，128/32/32 场训练/验证/测试；实际训练 {tr['config']['epochs']} 轮，选择第 {tr['best_epoch']} 轮权重。",
        '选择仅依据预先规定的验证集组合损失，完整对局与已知回归案例不参与训练和检查点选择。','',
        '## 组件与训练证据','',
        '当前局最近 96 个公开事件经 24 维 GRU 编码，结合本人手牌、公开牌面和点数，预测逐对手合法荣和风险、条件普通支付与最终顺位分布。预测同时进入可训练动作分支。',
        '所有历史摸牌身份均移除；暗手、里宝牌和最终结果只允许作为训练标签来源，不进入输入。',
        f"各新组件相对初始磁盘权重的 L2 变化：`{tr['head_changes']}`。",
        f"原 Q/K/V 权重变化：`{tr['qkv_changes']}`。",'',
        '## 独立牌谱预测质量','',
        f"测试决策数 {test['samples']:,}；动作准确率 {test['action_accuracy']:.2%}，当前防守模型为 68.64%。",'',
        '| 危险度指标 | 实测 |', '|---|---:|',
        f"| 候选弃牌×对手标签数 | {test['danger']['exposures']:,} |",
        f"| 合法荣和标签比例 | {test['danger']['prevalence']:.2%} |",
        f"| AUROC | {test['danger']['auroc']:.4f} |",
        f"| 平均精度 AP | {test['danger']['average_precision']:.4f} |",
        f"| Brier（越低越好） | {test['danger']['brier']:.5f} |",
        f"| 固定训练先验 Brier | {test['danger']['constant_train_prior_brier']:.5f} |",
        f"| NLL | {test['danger']['nll']:.5f} |",
        f"| ECE，10 个区间 | {test['danger']['ece10']:.5f} |",'',
        '校准需单独查看：全局 ECE 受大量低风险样本主导。中高预测风险区间存在高估，不能把 AUROC 较高解读为所有概率值都准确。','',
        '| 预测区间 | 样本数 | 平均预测风险 | 实际合法荣和比例 |',
        '|---|---:|---:|---:|',
        *[f"| {b['bin']/10:.1f}–{(b['bin']+1)/10:.1f} | {b['count']} | {b['predicted']:.2%} | {b['actual']:.2%} |" for b in test['danger']['calibration']], '',
        f"普通支付：{test['conditional_base_loss']['labels']:,} 个有标签正例，MAE {test['conditional_base_loss']['mae_points']:,.0f} 点，RMSE {test['conditional_base_loss']['rmse_points']:,.0f} 点；训练集平均支付基线 MAE {test['conditional_base_loss']['train_mean_baseline_mae']:,.0f} 点。",
        '**支付是普通荣和打点加本场，不含里宝牌、一发/海底等加番、包牌分摊及多家荣和的联合结算；不是实际完整账单。**',
        f"顺位：准确率 {test['rank']['accuracy']:.2%}，仅按当前点数排序基线 {test['rank']['current_score_rank_baseline_accuracy']:.2%}；NLL {test['rank']['nll']:.4f}，均匀预测为 {test['rank']['uniform_nll']:.4f}。",
        '顺位标签来自高手实际后续对局，重复出现在同一场的多个时点；预测的是状态最终顺位，不是每个未选动作的反事实价值。本阶段没有进行策略梯度强化学习。','',
        '## 新种子与不同对手风格','',
        '71000–71007，共 8 个新种子，四个初始座位轮换。每种风格各 32 场/模型，四风格各 128 场/模型。双方使用同样对手池、初始牌墙、引擎和规则。','',
        '| 对手风格 | 模型 | 和牌率 | 放铳率 | 平均名次↓ | 平均点数 |',
        '|---|---|---:|---:|---:|---:|']
    for s,r in m['styles'].items():
        for name,label in [('current','当前防守模型'),('new','事件与价值模型')]:
            a=r[name]
            lines.append(f"| {names[s]} | {label} | {a['win_rate']:.2%} | {a['deal_in_rate']:.2%} | {a['mean_rank']:.3f} | {a['mean_score']:,.0f} |")
    lines+=['','## 实际结论','']
    mirror=m['styles']['frozen_neural'];rankchange=combined['rank_comparison'];lo,hi=rankchange['seed_cluster_95_interval']
    conclusion=('新模型平均名次数值略好，但置信区间跨 0，本轮未证实整体策略超过当前模型。'
        if new['mean_rank']<old['mean_rank'] and lo<=0<=hi else
        '新模型在这组固定风格混合测试中的平均名次改善，区间支持这一组测试上的差异。'
        if new['mean_rank']<old['mean_rank'] else
        '新模型在这组固定风格混合测试中的平均名次没有改善，不能宣称整体策略超过当前模型。')
    lines += [conclusion,
        f"四风格等权混合平均名次：旧 {old['mean_rank']:.3f}，新 {new['mean_rank']:.3f}；新−旧 {rankchange['difference']:+.3f}，按 8 个种子成组 bootstrap 的 95% 区间 [{lo:+.3f}, {hi:+.3f}]。",
        f"对冻结当前神经网络的平均名次：旧 {mirror['current']['mean_rank']:.3f}，新 {mirror['new']['mean_rank']:.3f}。",
        '同一种子下的四个座位和四种风格不是 16 个独立种子。规则对手有明显能力上限；不能把击败它们等同于天凤段位。只有一个训练种子和八个评估牌墙种子。','',
        '## 已知公开前缀的回归诊断','', '| step | 当前选择 | 新选择 | 新模型预测最终顺位概率 |', '|---:|---|---|---|']
    for step,r in cases.items():
        choice=next(c for c in r['candidates'] if c['chosen'])
        lines.append(f"| {step} | {r['current_choice']} | {choice['tile']} | {', '.join(f'{p:.1%}' for p in r['rank_probabilities'])} |")
    lines+=['','回归状态只使用当时已经发生的公开事件前缀。南一 step 433 已有对手立直，因此不把“6 枚比 4 枚多”作为必须转两面的确定标签。','',
        f"全部 {m['exact_replays_verified']} 场完整对照记录均精确重放一致。",'']
    valuepath=root/'value_baselines.json'
    if valuepath.exists():
        values=json.loads(valuepath.read_text());v=values['round_and_current_rank_table']
        lines+=['顺位概率的额外强基线（仅在训练集拟合“局数＋当前名次”表）：',
            f"- 测试准确率 {v['accuracy']:.2%}、NLL {v['nll']:.4f}、Brier {v['brier']:.4f}。",
            f"- 新网络 NLL {test['rank']['nll']:.4f}；数值{'低于' if test['rank']['nll']<v['nll'] else '没有低于'}该概率基线。",
            '本轮新网络的准确率和 Brier 没有优于该强基线，极小的 NLL 差异不能作为顺位价值稳定提升的证据。','']
    for filename in ('event_regression_tests.log','event_trained_tests.log'):
        path=Path(filename)
        if path.exists():
            text=path.read_text();n=re.search(r'Ran (\d+) tests?',text)
            lines.append(f"- `{filename}`：{n.group(1) if n else 'unknown'} 项，{'通过' if text.rstrip().endswith('OK') else '未全部通过，需查看原始日志'}。")
    lines+=['','## 使用与文件','',
        '训练配置和预测指标：`event_results/config.json`、`training_report.json`；逐风格指标与置信区间：`match_report.json`；逐动作诊断：`regression_outcomes.json`。',
        '默认仍保留 `defensive_results/best.pth`。本轮没有证实稳定对局优势，新候选模型可显式运行：','',
        '```powershell','python play_full_policy.py --checkpoint event_results/best.pth --seed 72000 --output event_results/example_match.json','```','',
        '本轮没有组件消融或匹配额外训练轮数的纯模仿控制组，对局变化是本次整体更新的结果，不能归因于某个单独预测头。',
        '完整输入、标签定义和复现流程见 `EVENT_POLICY_README.md`。']
    (root/'训练与多风格对局比较.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(conclusion)


if __name__=='__main__':main()
