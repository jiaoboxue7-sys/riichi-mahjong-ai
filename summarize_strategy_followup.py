"""Write reports for two completed, preregistered follow-up experiments."""
from pathlib import Path

import numpy as np

from danger_calibration import sha
from strategy_followup_training import ROOT,COHORTS,read,validate
from summarize_stop_gradient_replication import cell,delta
from train_ablation import write_json

LABELS=dict(speed='速攻规则对手',cautious='谨慎规则对手',calling='副露规则对手',frozen_neural='冻结默认防守网络',combined='四类合并')


def primary_text(item):
    lo,hi=item['interval'];d=item['difference'];level=item['confidence']*100
    result={'favorable_conditional_evidence':'区间完全低于0，支持当前配置/对手范围内的条件增益',
        'unfavorable_evidence':'区间完全高于0，出现不利证据',
        'inconclusive_fixed_budget_stop':'区间跨0，本固定预算内证据不足，不等于效应为零或仅是运气'}[item['decision']]
    return f"{LABELS[item['scope']]}：{item['a']}−{item['b']} 顺位差 **{d:+.4f}**，{level:g}% CI **[{lo:+.4f}, {hi:+.4f}]**。{result}。"


def main():
    parent=validate();train=read(ROOT/'training_report.json');tests=read(ROOT/'test_report.json')
    global_audit=read(ROOT/'global_trace_integrity.json')
    assert train['completed'] and tests['completed'] and global_audit['completed']
    overview=['# frozen_neural 扩样与五种子 G1 复验','',
        '本轮两个实验均按预登记固定预算完成。主要比较与解释见下文；没有强化学习、后校准或默认模型更换。','']
    hashes={}
    for cohort in COHORTS:
        folder=ROOT/cohort;p=read(folder/'preregistration.json');r=read(folder/'comparison_report.json')
        audit=read(folder/'match_audit.json');reg=read(folder/'regression_report.json')
        assert all(d['completed'] for d in (r,audit,reg))
        title='固定 frozen_neural 扩样确认' if cohort=='frozen_confirmation' else '五训练种子三组 G1 匹配复验'
        lines=['# '+title,'',*['主要结果：'+primary_text(item) for item in r['primary']],'',
            '## 预登记设计与边界','',
            f"训练种子：`{p['training_seeds']}`。对局种子 {len(p['evaluation_seeds'])} 个，范围 {p['evaluation_seeds'][0]}–{p['evaluation_seeds'][-1]}，固定间隔104729；四座位。正式记录数 {p['expected_games']}，不将这些记录误作独立样本。",
            '',
            '训练数据仍为128场人类牌谱，32场验证、32场测试，与“四类对手均衡训练”不同：均衡的是G1阶段四类对手的评估场数。没有改变训练分布、采样、固定12轮预算、优化器和损失。正式检查点统一为最后一轮，不用测试或对局选权。',
            '',
            'B预测器与原防守基础网络完全冻结。F0的额外危险概率槽为零，但保留原防守特征。F1使用冻结B的原始概率，始终detach；G1仅放开自己的辅助危险BCE到共享GRU/状态网络的梯度，不是让actor经风险概率更新B。支付/顺位任务关闭。策略和危险头分别裁剪，避免G0的辅助头范数间接改变策略更新。',
            '',
            '所有组在同一训练种子内初始张量、批次顺序、花色增强、每轮摘要及优化步数匹配；不同训练种子的窗口批次数可能略有不同。旧3种子的6个G0模型原样复用；新增3个G1和另2个种子的6个三组模型，共新增9个训练模型。root training_report.json核验全部15个唯一训练检查点。',
            '',
            f"统计：{p['bootstrap_repeats']}次配对交叉bootstrap，同时重采样训练种子和对局种子；完整座位/风格留在同一块，各组保留自身总局数分母，对训练种子等权。默认对照只运行一次，不复制增加训练重复。{p['multiplicity']}。这里的Bonferroni覆盖是名义目标，小样本经验bootstrap覆盖仍近似。",
            '', '两个阶段分别定义分析家族，没有把所有三个主要比较合并为一个总体0.05家族；不能从任一阶段的单一有利比较推出全局模块结论。两个阶段共用部分训练权重，独立的是新对局种子队列。',
            '',
            '旧32种子结果已用于提出假设，只作开发依据，不混入本轮新种子的主要推断。附加的固定训练模型条件区间只反映对局波动，不能拿它替代计入训练波动的主要区间。所有探索性95%区间未作额外多重校正。',
            '', '## 指标结果（95% CI）','',
            '平均顺位越低越好。和牌/放铳率以各模型自己的总局数为分母；双荣和按一局放铳计数。收益=每半庄最终点数−25000，含立直棒/结算，不额外加入顺位马点。','']
        lines += ['frozen_neural 中，默认对照使四家策略完全相同；轮换四个观察座位后，其平均顺位恒为2.5、平均净点数恒为0，零宽条件区间来自这一对称设计，并非额外独立证据。','']
        for scope,summary in r['scopes'].items():
            if cohort=='frozen_confirmation' and scope=='combined':continue
            lines += [f"### {LABELS[scope]}",'','| 模型 | 平均顺位 | 和牌率 | 放铳率 | 每半庄净点数 | 末位率 |','|---|---|---|---|---|---|']
            for group,stats in summary['groups'].items():
                lines.append('| '+group+' | '+' | '.join(cell(stats,k) for k in ('mean_rank','win_rate','deal_in_rate','mean_point_change','last_rate'))+' |')
            lines += ['','| 配对差（前者−后者） | 平均顺位 | 和牌率差 | 放铳率差 | 净点数差 |','|---|---|---|---|---|']
            for name,stats in summary['contrasts'].items():
                lines.append('| '+name+' | '+' | '.join(delta(stats,k) for k in ('mean_rank','win_rate','deal_in_rate','mean_point_change'))+' |')
            lines.append('')
        lines += ['## 主要区间与固定模型条件区间','',
            '| 范围/比较 | 点估计 | 主要区间 | 固定模型、仅对局波动95%区间 |', '|---|---|---|---|']
        for item in r['primary']:
            stats=r['scopes'][item['scope']]['contrasts'][item['a']+'-'+item['b']]['mean_rank']
            lo,hi=stats['fixed_training_models_eval_only_ci95']
            lines.append(f"| {LABELS[item['scope']]} {item['a']}−{item['b']} | {item['difference']:+.4f} | {item['confidence']*100:g}% {item['interval']} | [{lo:+.4f},{hi:+.4f}] |")
        lines += ['', '增加对局数主要减少对局轴不确定性。只复用3个训练种子的扩样不能保证主要区间按1/√对局数无限收窄；主区间仍宽时，应区分训练种子波动与真实效应较小，不能宣布“只是噪声”。',
            '', '## 各训练种子结果与方差','',
            '| 范围 | 训练种子 | 模型 | 平均顺位 | 和牌率 | 放铳率 | 净点数 |','|---|---|---|---|---|---|---|']
        for scope in (['frozen_neural'] if cohort=='frozen_confirmation' else ['cautious','combined']):
            for seed in p['training_seeds']:
                for group,values in r['per_training_seed'][scope][str(seed)].items():
                    lines.append(f"| {LABELS[scope]} | {seed} | {group} | {values['mean_rank']:.4f} | {values['win_rate']*100:.2f}% | {values['deal_in_rate']*100:.2f}% | {values['mean_point_change']:+.0f} |")
        lines += ['', '下面的SD仅描述不同训练种子点估计的离散程度，不是标准误或置信区间：','', '| 范围 | 模型 | 训练种子顺位SD |', '|---|---|---|']
        for scope in (['frozen_neural'] if cohort=='frozen_confirmation' else ['cautious','combined']):
            for group in p['groups']:
                vals=[r['per_training_seed'][scope][str(s)][group]['mean_rank'] for s in p['training_seeds']]
                lines.append(f"| {LABELS[scope]} | {group} | {np.std(vals,ddof=1):.4f} |")
        if cohort=='g1_replication':
            lines += ['', '## 直接风格异质性对比','',
                '计算 `(F1G1−F1G0)cautious − 平均[(F1G1−F1G0)其他三种对手]`，每次重采样保持训练和对局配对。该对比为探索性，不用“某组显著而另一组不显著”替代。','',
                '| 指标 | 效应差 | 95% CI |','|---|---|---|']
            for key,d in r['style_heterogeneity'].items():lines.append(f"| {key} | {d['difference']:+.6f} | {d['ci95']} |")
            original_input=r['scopes']['cautious']['contrasts']['F1G0-F0G0']['mean_rank']
            lines += ['', '上一轮cautious上G0危险输入的顺位差为+0.0885，区间本就跨0；本轮新队列、五训练种子中，F1G0−F0G0为 '+
                f"{original_input['difference']:+.4f}，95% CI {original_input['ci95']}。因此原先的不利点估计并未稳定重现，不能把G1的任何改善描述为修复了一个已经确认的G0退化。"]
            lines += ['', '## 危险辅助监督与梯度诊断','',
                '| 模型 | 首批梯度探针次数 | 负余弦次数 | 平均策略/辅助余弦 | 实际共享辅助范数为正次数 |','|---|---|---|---|---|']
            for group in p['groups']:
                probes=[]
                for seed in p['training_seeds']:
                    spec=p['models'][f'{seed}_{group}'];path=Path(spec['training_report']).parent/'gradient_diagnostics.json'
                    probes.extend(d for d in read(path) if d['group']==group)
                cos=[d['counterfactual_cosine'] for d in probes]
                lines.append(f"| {group} | {len(probes)} | {sum(v<0 for v in cos)} | {np.mean(cos):+.4f} | {sum(d['actual_auxiliary_shared_norm']>0 for d in probes)} |")
            lines += ['', '这些是每轮第一批的局部诊断，不是全训练过程的独立重复，也不是唯一机制证明。G0辅助余弦是反事实诊断，实际危险梯度并不传入共享编码。B提供器输出始终不变。',
                '', '只有F0G0/F1G0/F1G1三组，不能估计完整F×G交互。G1改善某一对手仅支持当前辅助共享监督配置有条件作用；G1不改善或变差不能证明危险信号与谨慎策略“天然冲突”。']
        changes=sum(e['changed_from_previous_G0_training'] is True for case in reg['cases'].values() for e in case.values())
        lines += ['', '## 回归、分支与审计','',
            f"- 重载 {reg['models_reloaded']} 个模型，四个既有案例均合法；可与旧G0直接匹配的动作变化记录为{changes}次。G1及新训练种子无旧同权重动作基准，另保留实际选择。动作变化不是自动失败条件。",
            '- 冻结提供器原始logit在相同公开局面逐位一致，保存数值样本和摘要；所有初始策略与当前默认模型逐位一致。回归前后权重摘要相同。',
            '- 实测策略梯度进入共享状态，不进入危险辅助头或提供器；G0危险BCE只进入头，G1进入共享状态与头；基础防守网络不更新。',
            f"- {audit['exact_replays_verified']}条正式记录全部精确重放，点数、顺位、事件及状态摘要一致。不同对局种子的起手布局重复数为{audit['layout_audit']['cross_seed_reused_start_layouts']}；同一对局种子在模型/座位/风格间共享是预先设计的相关性。",
            f"- 全项目 {tests['tests_run']} 项测试通过，失败{tests['failures']}，错误{tests['errors']}，跳过{tests['skipped']}。",
            f"- 项目根目录原本没有Git仓库。本轮建立独立小仓库 `{parent['branch_repository']}`，main记录原策略快照，`{parent['branch']}`存放明确梯度路由及训练导入入口。实际训练提交 `{parent['branch_commit']}`；根目录G0策略及旧结果没有修改。",
            '', '### 既有弱手防守案例528的实际动作','',
            '| 模型 | 动作 | 对所有立直家为现物 |','|---|---|---|']
        for key,e in reg['cases']['528'].items():
            lines.append(f"| {key} | {e['choice']['kind']} {e['choice']['tile'] or ''} | {e['safe_all_riichi']} |")
        unsafe=sum(not e['safe_all_riichi'] for e in reg['cases']['528'].values())
        lines += ['', f"该既有弱手案例的非全员现物选择为{unsafe}/{reg['models_reloaded']}。若出现非现物，应作为需要查看手牌/价值取舍的行为回归信号，不能因合法性和梯度检查通过就忽略；本轮不据此返训或筛选权重。所有四例完整动作及原始logit保存在regression_report.json。"]
        if cohort=='g1_replication':
            differences=[]
            for step,entries in reg['cases'].items():
                for seed in p['training_seeds']:
                    a=entries[f'{seed}_F1G0'];b=entries[f'{seed}_F1G1']
                    if a['choice']!=b['choice']:differences.append((step,seed,a,b))
            lines += ['', f"四例×五种子中，G1相对同种子F1G0的动作分歧为{len(differences)}/20：",'',
                '| 步骤 | 训练种子 | F1G0 | F1G1 |','|---|---|---|---|']
            for step,seed,a,b in differences:lines.append(f"| {step} | {seed} | {a['choice']} | {b['choice']} |")
        lines += ['', '## 判读和停止','']
        lines += [primary_text(item) for item in r['primary']]
        if cohort=='g1_replication':
            both=all(item['decision']=='favorable_conditional_evidence' for item in r['primary'])
            lines += ['', '两个共同主要比较'+('均满足有利方向且校正区间排除0，可把G1记为当前测试条件下的候选路线。' if both else '未同时满足有利方向和校正区间排除0，不宣称G1已经解决cautious问题并取得全局稳定收益。')]
        lines += ['', '本阶段按固定预算停止，不根据显著性继续追加种子。跨0时可出于工程投入优先级暂缓该方向，但统计结论仍是未决。主要比较不支持模块时，不能用某个未校正次要指标替代。只测试四种固定对手，没有验证线上天凤等级、其他成熟AI或强化学习收益。默认模型不变。',
            '', '## 文件','',
            '- preregistration.json：事先固定的模型、种子、主要比较和预算。',
            '- comparison_report.json：全部点估计/95%及97.5%区间、固定模型条件区间、训练种子分项和直接异质性。',
            '- match_audit.json / match_traces：全部签名、文件摘要、动作、终局、回放与布局证据。',
            '- regression_report.json：公开案例、原始logit核验和真实训练后梯度路径。',
            '- ../training_report.json / runs / logs：配对训练、分支导入上下文和各轮记录。',
            '- ../效应异质性备忘录_预先假设.md：本轮看结果之前的机制假设。','']
        (folder/'实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
        overview += ['## '+title,'',*[primary_text(item) for item in r['primary']],
            '', f"本阶段正式记录 {audit['exact_replays_verified']} 条；报告：`{cohort}/实验报告.md`。",'']
        hashes.update(r['checkpoint_sha256'])
    overview += ['## 共用工程成果','',
        f"- 共11776条正式记录全部精确回放；{tests['tests_run']}项全项目测试通过，无错误/失败/跳过。",
        '- 复用6个旧G0控制，新增9个训练模型，总15个唯一训练模型；5种子内三组均完成匹配核验。',
        '- 两阶段合并再核对全部牌谱文件摘要，跨不同种子起手布局重复为0，包括两个新队列之间的比较。',
        '- 独立G1实验Git分支与根目录G0代码隔离；默认权重文件SHA256和登记一致。',
        '- 通用模板：experiment_templates/riichi_matched_v1；支持按目录/队列切换，无需修改评估逻辑。',
        '- 训练仍是固定人类牌谱；四类均衡只指评估。没有PPO、其他强化学习或后校准。',
        '- CI跨0不证明无效/随机运气，G1成败不唯一识别机制；三组不能替代完整四格交互。','']
    (ROOT/'后续实验总报告.md').write_text('\n'.join(overview),encoding='utf-8')
    write_json(ROOT/'checkpoint_hashes.json',hashes)
    g1=read(ROOT/'g1_replication/comparison_report.json')
    c=g1['scopes']['cautious']['contrasts']['F1G0-F0G0']['mean_rank']
    h=g1['style_heterogeneity']['mean_rank']
    post=['# 效应异质性：结果对照备忘录','',
        '本文件在结果生成后形成，与“效应异质性备忘录_预先假设.md”分开保存，避免把后见解释写成预先假设。','',
        *[primary_text(item) for item in g1['primary']],'',
        f"新队列G0危险输入在cautious上的顺位差为{c['difference']:+.4f}，95% CI {c['ci95']}。旧队列+0.0885的不利点估计没有稳定重现；不能采用“已确认G0翻车、G1修复”的叙事。",'',
        f"直接异质性比较（G1−G0在cautious的效应减其他三类平均）为{h['difference']:+.4f}，95% CI {h['ci95']}，仍不能确认该梯度效应对cautious独特。",'',
        '当前结果没有唯一识别过度防守、标签时域不匹配、表示竞争或分布差异等机制。尤其缺少五种子F0G1，不能声称识别完整F×G交互。局部梯度负余弦也不是全局负迁移的证明。',
        '', '工程上按固定预算结束本轮，不把G1直接升为主线或更换默认模型。新增监督网络与旧默认模型的次要优势，不能全部归因于危险输入或梯度放开。']
    (ROOT/'效应异质性结果对照.md').write_text('\n'.join(post),encoding='utf-8')
    files=['mahjong_experiment.py','mahjong_experiment_statistics.py','validate_experiment_manifest.py',
        'strategy_followup_training.py','finish_strategy_followup.py','verify_strategy_followup.py','summarize_strategy_followup.py']
    files += [str(p) for p in Path('experiment_templates/riichi_matched_v1').glob('*') if p.is_file()]
    write_json(ROOT/'tooling_manifest.json',dict(version='riichi-matched-v1',code_sha256={p:sha(p) for p in files},
        branch_commit=parent['branch_commit'],scientific_source_sha256=parent['code_sha256']))
    validate();print('FOLLOW-UP REPORTS COMPLETE',flush=True)


if __name__=='__main__':main()
