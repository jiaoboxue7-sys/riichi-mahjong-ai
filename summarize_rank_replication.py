"""Three paired training seeds for rank auxiliary supervision (R versus B)."""
import json
from pathlib import Path
import re

import numpy as np

from evaluate_ablation import SEEDS
from train_ablation import write_json

ROOTS=[Path('ablation_results'),Path('ablation_rank_seed20261024'),Path('ablation_rank_seed20261025')]


def crossed_interval(reports,key):
    rng=np.random.default_rng(31)
    train_ids=rng.integers(0,3,(5000,3));eval_ids=rng.integers(0,8,(5000,8))
    def values(group):
        result=[]
        for report in reports:
            rows=report['groups'][group]['styles']['frozen_neural']['matches_detail']
            if key in ('win_rate','deal_in_rate'):
                field='wins' if key=='win_rate' else 'deal_ins'
                result.append([[sum(r[field] for r in rows if r['seed']==s),
                                sum(r['rounds'] for r in rows if r['seed']==s)] for s in SEEDS])
            else:
                field='rank' if key=='mean_rank' else 'score'
                result.append([np.mean([r[field] for r in rows if r['seed']==s]) for s in SEEDS])
        return np.asarray(result)
    x,y=values('R'),values('B')
    xx=x[train_ids[:,:,None],eval_ids[:,None,:]]
    yy=y[train_ids[:,:,None],eval_ids[:,None,:]]
    if x.ndim==3:
        xx,yy=xx.sum(2),yy.sum(2)
        differences=(xx[:,:,0]/xx[:,:,1]-yy[:,:,0]/yy[:,:,1]).mean(1)
        per_seed=[r['groups']['R']['styles']['frozen_neural'][key]-r['groups']['B']['styles']['frozen_neural'][key] for r in reports]
    else:
        differences=(xx-yy).mean((1,2));per_seed=(x-y).mean(1).tolist()
    return dict(difference=float(np.mean(per_seed)),per_training_seed_differences=per_seed,
        training_and_evaluation_seed_crossed_bootstrap_95_interval=np.quantile(differences,[.025,.975]).tolist(),
        training_seeds=3,evaluation_seed_clusters=8,repeats=5000,
        caveat='Only three training seeds, reused eight development evaluation seeds, exploratory interval')


def main():
    trains=[json.loads((r/'training_report.json').read_text(encoding='utf-8')) for r in ROOTS]
    games=[json.loads((r/'match_report.json').read_text(encoding='utf-8')) for r in ROOTS]
    regressions=[json.loads((r/'regression_outcomes.json').read_text(encoding='utf-8')) for r in ROOTS]
    if not all(t['completed'] for t in trains) or not all(g['completed'] for g in games):raise ValueError('Incomplete replication')
    traces={item['path']:item['sha256'] for g in games for group in g['groups'].values() for item in group['trace_audit']}
    if len(traces)!=1792:raise AssertionError('Expected 1792 distinct evaluation trace files')
    rows=[]
    for root,t,g in zip(ROOTS,trains,games):
        b,r=t['test']['B'],t['test']['R']
        rows.append(dict(directory=str(root),seed=t['config']['seed'],
            B_offline=b,R_offline=r,B_frozen_neural=g['groups']['B']['styles']['frozen_neural'],
            R_frozen_neural=g['groups']['R']['styles']['frozen_neural'],
            danger_auroc_difference=r['danger']['auroc']-b['danger']['auroc'],
            danger_brier_difference=r['danger']['brier']-b['danger']['brier'],
            danger_nll_difference=r['danger']['nll']-b['danger']['nll']))
    report=dict(comparison='R minus B, rank supervision only; neither actor receives rank probabilities',
        rows=rows,primary_pool='frozen_neural',training_seeds=[t['config']['seed'] for t in trains],
        comparisons={key:crossed_interval(games,key) for key in ('mean_rank','mean_score','win_rate','deal_in_rate')},
        distinct_verified_trace_files=len(traces),new_games=1536,reused_reference_games=256,
        all_regression_defense_cases_pass=all(r['all_known_defense_cases_pass'] for r in regressions),
        all_frozen_bases_identical=all(r['all_frozen_bases_identical'] for r in regressions),
        registry='ablation_rank_replication_plan.json',independent_confirmation=False,calibration=False,reinforcement_learning=False)
    write_json(ROOTS[0]/'rank_replication_report.json',report)
    lines=['## 顺位辅助监督：三个训练种子的配对复验','',
        'B 与 R 都不向策略输入顺位概率，唯一新增训练任务是 R 的顺位监督。两个额外种子在主体前三轮验证后登记，最终测试与新对局前启动；这是聚焦的探索性复验。','',
        '| 训练种子 | B 危险度AUROC | R 危险度AUROC | B 神经对手顺位 | R 神经对手顺位 | R−B顺位差 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        b,r=row['B_frozen_neural'],row['R_frozen_neural']
        lines.append(f"| {row['seed']} | {row['B_offline']['danger']['auroc']:.5f} | {row['R_offline']['danger']['auroc']:.5f} | {b['mean_rank']:.4f} | {r['mean_rank']:.4f} | {r['mean_rank']-b['mean_rank']:+.4f} |")
    rank=report['comparisons']['mean_rank'];lo,hi=rank['training_and_evaluation_seed_crossed_bootstrap_95_interval']
    lines+=['',f"三个训练种子的平均顺位差（R−B）：{rank['difference']:+.4f}；同时重采样训练种子和共同对局种子的探索性95%区间 [{lo:+.4f}, {hi:+.4f}]。",'',
        '三个训练种子仍偏少，八个对局种子仍是开发集，不能据此宣称跨新种子稳定胜出。危险度差异与对局差异分别解释；离线排序改善不等于策略收益。','',
        f"全部实验不同评估记录共 {len(traces)} 场：1536 场新生成对局、256 场历史参照，每份均经精确重放核验。引用同一历史参照不重复计算。",
        f"三个训练种子复盘防守案例全部通过：{report['all_regression_defense_cases_pass']}；旧主干完全一致：{report['all_frozen_bases_identical']}。",
        '本轮未实施校准或强化学习。完整逐种子离线与对局指标见 `rank_replication_report.json`。']
    path=ROOTS[0]/'消融实验报告.md'
    original=path.read_text(encoding='utf-8').split('\n## 顺位辅助监督：三个训练种子的配对复验')[0]
    if '\n## 本轮判断' in original:
        original=original.split('\n## 本轮判断')[0].rstrip()+'\n\n## 实验条件'+original.split('## 实验条件',1)[1]
    g=games[0]['groups'];p=games[0]['comparisons']['frozen_neural']
    h=g['H']['styles']['frozen_neural'];base=g['baseline']['styles']['frozen_neural']
    a=g['A']['styles']['frozen_neural'];b=g['B']['styles']['frozen_neural']
    h_ci=p['H-baseline']['mean_rank']['seed_cluster_95_interval']
    rank_ci=rank['training_and_evaluation_seed_crossed_bootstrap_95_interval']
    tests_log=Path('ablation_final_regression_tests.log').read_text(encoding='utf-8')
    test_count=int(re.findall(r'Ran (\d+) tests',tests_log)[-1])
    if '\nOK' not in tests_log or 'FAILED (' in tests_log:raise AssertionError('Regression suite did not pass')
    takeaways=[
        f"所有新组尚未证明稳定提高顺位，保持原默认模型。神经对手池中新组最好的顺位点估计来自H：{h['mean_rank']:.4f}，基准{base['mean_rank']:.4f}；差值95%区间[{h_ci[0]:+.4f}, {h_ci[1]:+.4f}]仍跨零。四风格汇总中所有新组的平均顺位点估计也均差于旧防守基准。",
        f"历史编码分支有值得复验的信号：H相对H0和牌率增加{100*p['H-H0']['win_rate']['difference']:.2f}个百分点；H相对旧基准放铳率由{base['deal_in_rate']:.2%}降至{h['deal_in_rate']:.2%}。但H对防守型规则对手的顺位由{g['baseline']['styles']['cautious']['mean_rank']:.4f}变为{g['H']['styles']['cautious']['mean_rank']:.4f}，存在风格退化，不能立即替换默认模型。",
        f"危险度预测有效不等于策略接入有效：A的测试AUROC为{trains[0]['test']['A']['danger']['auroc']:.5f}，但A相对H在神经对手池的放铳率增加{100*p['A-H']['deal_in_rate']['difference']:.2f}个百分点。这个比较同时改变风险监督和预测输入，尚不能分辨概率数值、共享表示或梯度路径各自的作用。",
        f"支付头能预测基础支付（B的MAE约{trains[0]['test']['B']['conditional_base_loss']['mae_points']:.0f}点，对照约{trains[0]['test']['B']['conditional_base_loss']['train_mean_baseline_mae']:.0f}点），但B−A没有观察到神经对手池的顺位增量。A/B在该池分别和牌{a['wins']}/{b['wins']}次，和牌率小幅变化包含实际局数分母变化，不能当作和牌能力已提高。",
        f"顺位辅助监督在三个训练种子上均降低危险度AUROC和AP，构成当前结构及损失权重下的负迁移信号；Brier/ECE并非全部同向。其顺位差R−B平均{rank['difference']:+.4f}，区间[{rank_ci[0]:+.4f}, {rank_ci[1]:+.4f}]跨零，不能只凭排序变差就认定顺位头对策略必然有害。顺位概率直接输入的C−R差异也很小。",
        "GRU特有时序优势尚未证实：完整多任务下，GRU、展平和无序池化的顺位差区间均跨零。H−H0支持继续研究历史分支，但不是GRU时序能力独立于表示容量的证明。",
        "原4个复盘节点在全部12个新训练版本中动作均保持一致。现物防守保留，但低收益进攻节点仍弃南，不能声称这次消融修复了该问题。新增差异局面只作诊断样本，不是独立泛化测试。",
        f"完成8组主体及B/R两次追加配对，共12个新训练版本；{test_count}项回归测试通过，1792份不同评估记录均精确重放一致。256场历史参照另自主重执行，逐步动作与结果一致；旧权重和数据清单均保留。没有校准或强化学习。"
    ]
    judgment='## 本轮判断\n\n'+'\n\n'.join(f'{i+1}. {s}' for i,s in enumerate(takeaways))
    judgment+='\n\nB−A的顺位bootstrap区间退化为[0,0]，是因为本次八个种子块的平均顺位差均为零；不代表总体真实效应已被证明精确为零。所有区间均为探索性，未作多重比较校正。\n\n'
    original=original.replace('## 实验条件',judgment+'## 实验条件',1)
    path.write_text(original+'\n'+'\n'.join(lines)+'\n',encoding='utf-8')
    findings_path=ROOTS[0]/'module_findings.json'
    findings=json.loads(findings_path.read_text(encoding='utf-8'))
    findings['interpretation']=takeaways
    findings['rank_supervision_replication']=report['comparisons']
    findings['regression_tests_passed']=test_count
    findings['distinct_verified_traces']=len(traces)
    write_json(findings_path,findings)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
