"""Render the completed, hash-audited experiment into a Chinese report."""
import json
from pathlib import Path
import re

from danger_calibration import sha
from train_ablation import write_json


def main():
    root=Path('calibration_results')
    load=lambda name:json.loads((root/name).read_text(encoding='utf-8'))
    pre=load('preregistration.json');offline=load('offline_report.json');matches=load('match_report.json')
    regress=load('regression_report.json');audit=load('heldout_invariance_report.json');changed=load('decision_change_report.json')
    independent=load('independent_match_report.json');correction=load('seed_independence_correction.json')
    assert all(r['completed'] for r in (offline,matches,regress,audit,changed,independent,correction))
    # Preserve all recorded results/signatures while making the correction visible
    # to a reader opening the old machine-readable report directly.
    if 'independence_warning' not in matches:
        matches=dict(independence_warning='Both consecutive-seed cohorts reuse round layouts; their bootstrap intervals are nominal only and must not be used for independent inference',
            superseded_for_confirmation_by='independent_match_report.json',
            original_scope=matches['scope'],**matches)
        matches['scope']='CORRECTED: development and fresh are correlated diagnostic cohorts; see spaced-seed independent report'
        write_json(root/'match_report.json',matches)
    assert sha(pre['checkpoint'])==pre['checkpoint_sha256']==offline['checkpoint_sha256']
    assert sha(root/'preregistration.json')==offline['preregistration_sha256']
    assert len(set(audit['raw_danger_logits_sha256'].values()))==1
    assert audit['network_tensor_sha256_before']==audit['network_tensor_sha256_after']
    assert audit['all_raw_danger_logits_bitwise_identical']
    assert not set(pre['old_seeds'])&set(pre['fresh_seeds'])
    for mode in ('platt','isotonic'):
        art=load(mode+'.json')
        assert art['fit_split']=='validation' and art['fit_game_ids']==pre['split_ids']['validation']
        assert not set(art['fit_game_ids'])&set(pre['split_ids']['test'])
        assert sha(root/(mode+'.json'))==offline['calibrator_sha256'][mode]==matches['calibrator_sha256'][mode]
        assert art['checkpoint_sha256']==pre['checkpoint_sha256']
        for source,digest in art['code_sha256'].items():assert sha(source)==digest
    for signature in matches['signatures'].values():
        for source,digest in signature['code_sha256'].items():assert sha(source)==digest
    for signature in independent['signatures'].values():
        for source,digest in signature['code_sha256'].items():assert sha(source)==digest
        assert signature['independent_generator_sha256']==sha('evaluate_independent_calibration.py')
    for item in matches['trace_audit']+independent['trace_audit']:
        assert sha(item['path'])==item['sha256']
    assert matches['exact_replays_verified']==768
    assert independent['exact_replays_verified']==384
    assert independent['start_layout_audit']['cross_seed_reused_start_layouts']==0
    assert sha(root/'independent_preregistration.json')==independent['amendment_sha256']
    assert independent['calibrator_sha256']==offline['calibrator_sha256']
    assert len(changed['trajectory_changes'])==24 and len(changed['examples'])==12
    cli=load('cli_smoke_report.json')
    assert cli['completed'] and cli['all_three_modes_match_registered_evaluation']
    assert all(g['combined']['matches']==128 for c in matches['cohorts'].values() for g in c['groups'].values())
    tests=Path('calibration_all_tests.log').read_text(encoding='utf-8',errors='replace')
    assert re.search(r'Ran (\d+) tests',tests) and tests.rstrip().endswith('OK')
    test_count=int(re.search(r'Ran (\d+) tests',tests).group(1))
    integrity=dict(completed=True,all_1152_trace_hashes_valid=True,all_1152_exact_replays_verified=True,
        model_frozen=True,raw_logits_bitwise_identical=True,validation_only_fitting=True,
        test_never_used_to_fit=True,source_hashes_valid=True,full_suite_tests_passed=test_count,
        independent_cohort_cross_seed_start_layout_reuse=0,consecutive_seed_inference_claims_withdrawn=True,
        cli_raw_platt_isotonic_verified=True,
        checkpoint_sha256=pre['checkpoint_sha256'],calibrator_sha256=offline['calibrator_sha256'],
        raw_logits_sha256=audit['raw_danger_logits_sha256']['raw'])
    write_json(root/'integrity_report.json',integrity)
    lines=['# 危险度概率后校准实验报告','',
        '## 结论边界','',
        '同一份 B 组 checkpoint 全程冻结，仅替换 actor 的危险概率和相应期望支付特征。'
        '两种校准器仅使用 validation 拟合；test 只评估，且先保存校准器再读取 test。'
        '本轮没有训练神经网络、没有强化学习，也没有更换默认模型。','',
        '校准改善了本次 test 概率误差。是否改善对局，应以独立且有足够间隔的新种子配对差值和区间判断；'
        '不能把离线 ECE 下降直接当成放铳下降，也不能把一次无收益实验当成 actor 是唯一根源的证明。','',
        '## 数据和方法','',
        '- 模型：`ablation_results/B/last.pth`，原匹配训练 seed 20261023、第 12 轮。',
        '- validation：32 场、496,029 个候选弃牌 × 对手标签、4,934 个正例。',
        '- test：32 场、20,399 个决策、524,859 个标签、5,093 个正例。',
        '- 标签为当前合法荣和可能性，不直接等于实战放铳概率。',
        '- Platt：无加权 NLL，正斜率约束；`sigmoid(0.98978784695*z - 0.21416221455)`。',
        '- Isotonic：同值合并后的加权 PAVA，67 个块、134 个节点，块间线性插值，范围外取端点。',
        '- 整段概率范围统一变换；无阈值拼接、无 test 调参、两种方法都报告。','',
        '## test 离线概率指标','',
        '| 模式 | ECE（10 个等宽 bin） | Brier | NLL | AUROC | AP |',
        '|---|---:|---:|---:|---:|---:|']
    findings=['本轮判断：**概率校准改善，但没有证据支持把校准器设为默认来稳定降低放铳、改善顺位。**','']
    for mode in ('platt','isotonic'):
        observed=independent['groups'][mode]['styles']['frozen_neural']
        baseline=independent['groups']['raw']['styles']['frozen_neural']
        delta=independent['comparisons']['frozen_neural'][mode+'-raw']
        lo,hi=delta['deal_in_rate']['seed_cluster_95_interval']
        findings.append(f"- 间隔种子 frozen_neural，{mode}：放铳率 {baseline['deal_in_rate']:.3%} → {observed['deal_in_rate']:.3%}，差 {delta['deal_in_rate']['difference']*100:+.3f} pp，95% 区间 [{lo*100:+.3f}, {hi*100:+.3f}]；平均顺位 {baseline['mean_rank']:.5f} → {observed['mean_rank']:.5f}；平均终局分变化 {delta['mean_score']['difference']:+.1f} 点。")
    pooled=independent['comparisons']['combined']['isotonic-raw']['mean_score']
    lo,hi=pooled['seed_cluster_95_interval']
    findings+=['',f"四类对手汇总，Isotonic 平均终局分增加 {pooled['difference']:.1f} 点，探索性配对 95% 区间 [{lo:.1f}, {hi:.1f}]，存在点数收益信号；但平均顺位不变，放铳率未下降，末位率上升。不能将这一汇总信号忽略，也不能据此声称所有对手条件下均获益。"]
    findings+=['','Platt 在该预先指定重点对手下，和牌率点估下降、放铳上升；Isotonic 和牌率上升，但顺位未改善、末位率上升。'
        '多项指标未作多重比较校正，样本仍只有八个间隔种子，不作跨对手稳定收益承诺。'
        '保留 raw 默认和两个可切换校准文件；若继续，优先扩大间隔种子或做 stop-gradient 四格消融，检验概率输入与辅助梯度的作用。'
        '本轮不执行这些后续实验，也不做强化学习。','']
    lines[4:4]=findings
    for mode,v in offline['test'].items():
        lines.append(f"| {mode} | {v['ece10']:.9f} | {v['brier']:.9f} | {v['nll']:.6f} | {v['auroc']:.6f} | {v['average_precision']:.6f} |")
    lines+=['','同一批 raw 概率 > 0.1 的 17,117 个标签，实际正例比例为 11.252%。','',
        '| 模式 | 该固定高风险子集预测均值 | 子集 Brier | Brier 相对 raw 的整场 bootstrap 95% 区间（全 test） |',
        '|---|---:|---:|---|']
    for mode,v in offline['test'].items():
        interval=v.get('brier_change_vs_raw_game_cluster_95_interval')
        ci='—' if interval is None else f'[{interval[0]:.9f}, {interval[1]:.9f}]'
        tail=v['raw_probability_above_0_1']
        lines.append(f"| {mode} | {tail['predicted']:.3%} | {tail['brier']:.8f} | {ci} |")
    lines+=['','Isotonic 在 validation 拟合诊断中的 ECE 接近零，不作为成功证据。'
        '其 test AP 下降，来自保序映射产生平坦区间后的排序并列；概率误差改善不能创造额外信息。'
        'test Brier 区间按 32 个完整牌谱对局抽样，不把相关标签误当成独立样本。','',
        '## 完整对局','',
        '旧种子 71000–71007：每模式 128 场；raw 直接复用上一轮 B 组原文件，校准各新跑 128 场。'
        '相邻新种子 91020000–91020007：原计划作为确认组，但事后牌局重用审计不通过，降为 pilot 诊断组。'
        '两组连续种子的 bootstrap 独立性假设不成立，不将其 nominal 区间作为有效置信区间。'
        '另登记间隔 104729 的八个种子 120000000 + 104729*i（i=0..7），三模式各 128 场，用作修正后的独立确认。'
        '此修订在发现结构性重复后、生成这些新对局前登记，未重拟合校准器，未按收益挑选种子。'
        '共 1024 场新生成、128 场复用、1152 条记录，全部精确重放通过。'
        '每批均为四座位、四类对手；frozen_neural 固定旧防守模型。','',
        '### 种子重用审计','',
        '在真实对局首次分歧中发现不同种子的同型完整手牌，进一步审计确认相邻 seed 的后续局会重用其它 seed 的起手牌。'
        '审计使用四家的完整起手牌（对座位旋转不敏感）及宝牌指示牌的哈希，只在局后检查，不作为模型输入。'
        '证据与修订登记见 `seed_independence_correction.json`、`independent_preregistration.json`。'
        '修正后的确认组对全部模式、座位和风格的起局布局检查，跨种子重复数为零。'
        '这排除了本轮观察到的确定性重用问题，并不声称仅靠哈希就证明随机数发生器的所有统计独立性质。','',
        '平均顺位越低越好；终局分为原始点数，起始 25,000 点；和牌率、放铳率按局数统计。']
    for cohort,title in [('independent','间隔种子（主要确认）'),('development','旧连续种子（匹配诊断）'),('fresh','相邻新种子（pilot，独立性主张撤回）')]:
        group=independent if cohort=='independent' else matches['cohorts'][cohort]
        lines+=['',f'### {title}','','| 对手 | 模式 | 场数 / 局数 | 平均顺位 | 和牌率 | 放铳率 | 末位率 | 平均终局分 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for style in [*pre['styles'],'combined']:
            for mode,g in group['groups'].items():
                v=g['combined'] if style=='combined' else g['styles'][style]
                lines.append(f"| {style} | {mode} | {v['matches']} / {v['rounds']} | {v['mean_rank']:.5f} | {v['win_rate']:.3%} | {v['deal_in_rate']:.3%} | {v['last_rate']:.3%} | {v['mean_score']:.1f} |")
        lines+=['','各校准模式减 raw 的差值；和牌率、放铳率、末位率按百分点显示。']
        if cohort=='independent':
            lines+=['95% 区间来自 5,000 次配对种子块 bootstrap，仅 8 个间隔起始种子；所有座位同块抽样。'
                '这些是探索性区间，未作多重比较校正。']
        else:
            lines+=['此连续种子组存在跨种子牌局重用，下表撤去原 nominal 区间，仅保留描述性差值。']
        lines+=['','| 对手 | 对比 | 指标 | 差值 | 95% 区间 |','|---|---|---|---:|---|']
        names=dict(mean_rank='平均顺位',mean_score='平均终局分',win_rate='和牌率 pp',deal_in_rate='放铳率 pp',last_rate='末位率 pp')
        for style,comparisons in group['comparisons'].items():
            for comparison,metrics in comparisons.items():
                for key,value in metrics.items():
                    scale=100 if key in ('win_rate','deal_in_rate','last_rate') else 1
                    lo,hi=[v*scale for v in value['seed_cluster_95_interval']]
                    ci=f'[{lo:+.5f}, {hi:+.5f}]' if cohort=='independent' else '撤回：种子间牌局重用'
                    lines.append(f"| {style} | {comparison} | {names[key]} | {value['difference']*scale:+.5f} | {ci} |")
    lines+=['','## 冻结核验与动作变化','',
        f'- 全套 {test_count} 项测试通过；包括单调性、PAVA 同值池化、Platt 参数恢复、test 拟合拒绝、模型绑定、特征位置和配对统计。',
        '- 四个原复盘案例 64 / 415 / 433 / 528：三模式均选择 3s / 南 / 4p / 2m；本轮允许动作改变，并未用原动作硬性约束校准策略。',
        '- 全 test 20,399 个决策的原始危险 logits 逐位相同、条件打点相同、actor 前 195 列相同；只改变末六列概率及期望支付。',
        f"- test 决策变化：Platt {audit['changed_decisions']['platt']} / 20,399，Isotonic {audit['changed_decisions']['isotonic']} / 20,399。",
        '- 神经网络每个参数 requires_grad=False，推理前后整个 state_dict 的字节哈希一致。',
        '- 命令行 raw / Platt / Isotonic 均实际运行一个完整半庄并重放，与正式确认组中对应条件的完整动作轨迹和结果完全一致。这三次为同局复跑验收，不增加正式样本量。',
        '- `regression_report.json` 保存四个案例全部原始 logit；`heldout_invariance_report.json` 保存全量相等证明和变化记录。',
        '- `decision_change_report.json` 保存各组真实对局轨迹变化数量、首个分歧处的手牌/牌河/候选动作及概率；首个分歧前公开历史完全相同。','',
        '| 批次 / 模式 / 对手 | 轨迹发生变化的半庄数（每格 32 场） |','|---|---:|']
    for key,v in changed['trajectory_changes'].items():lines.append(f"| {key} | {v['changed_matches']} |")
    lines+=['','### 哈希','',f"- B checkpoint SHA256：`{pre['checkpoint_sha256']}`。",
        f"- Platt 文件 SHA256：`{offline['calibrator_sha256']['platt']}`。",
        f"- Isotonic 文件 SHA256：`{offline['calibrator_sha256']['isotonic']}`。",
        f"- 三模式相同的全 test 原始危险 logits SHA256：`{audit['raw_danger_logits_sha256']['raw']}`。",'','## 下一步判读','',
        '先看间隔独立新种子 frozen_neural 下放铳与顺位是否同向改善、区间是否足以排除无改善；再看四类对手是否一致。'
        '若证据不足，保留 raw 默认，继续扩大独立种子验证；不能仅因 test ECE 更小就切换默认。'
        '若主要表现是离线更准而对局变化有限，可优先做 stop-gradient 四格消融，检验危险特征利用与辅助梯度冲突。'
        '本轮结果不支持直接跳到 PPO，也没有执行任何 RL。','',
        '支付分布、局内点差分布、立直后放铳率保留在 `independent_match_report.json`（确认组）及 `match_report.json`（旧诊断组）；完整运行方式见项目根目录 `CALIBRATION_README.md`。'
        '固定研究环境下的重放一致不代表完整天凤规则已得到官方认证。','']
    (root/'危险度后校准实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    print('REPORT COMPLETE',flush=True)


if __name__=='__main__':main()
