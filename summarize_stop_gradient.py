"""Integrity audit and Chinese report for the completed matched four-cell run."""
import json
from pathlib import Path
import re

import numpy as np
import torch

from ablation_policy import tensor_hash
from danger_calibration import sha
from stop_gradient_policy import SPECS,StopGradientAgent
from train_ablation import write_json


def main():
    torch.set_num_threads(2);root=Path('stop_gradient_results')
    load=lambda name:json.loads((root/name).read_text(encoding='utf-8'))
    pre=load('preregistration.json');training=load('training_report.json');match=load('match_report.json')
    regression=load('regression_report.json');changes=load('decision_change_report.json');probes=load('gradient_diagnostics.json')
    assert all(r['completed'] for r in (training,match,regression,changes))
    config=training['config']
    for source,digest in pre['code_sha256'].items():assert sha(source)==digest
    for source,digest in config['code_sha256'].items():assert sha(source)==digest
    assert sha(root/'preregistration.json')==config['preregistration_sha256']
    assert sha(config['provider_checkpoint'])==config['provider_checkpoint_sha256']
    assert len(set(config['initial_full_hashes'].values()))==1
    assert len(set(c['batch_digest'] for c in training['changes'].values()))==1
    assert len(set(c['steps'] for c in training['changes'].values()))==1
    assert regression['initial_policies_bitwise_equal_to_same_frozen_baseline']
    assert match['exact_replays_verified']==768 and match['layout_audit']['cross_seed_reused_start_layouts']==0
    staged=load('partial_generation_report.json');cli=load('cli_smoke_report.json')
    assert staged['newly_generated']+match['newly_generated']==640 and cli['completed']
    assert all(v['actions_identical'] and v['result_identical'] for v in cli['checks'])
    for group,g in match['groups'].items():assert g['combined']['matches']==128
    for signature in match['signatures'].values():
        for source,digest in signature['code_sha256'].items():assert sha(source)==digest
    for trace in match['trace_audit']:assert sha(trace['path'])==trace['sha256']
    old=json.loads(Path('calibration_results/independent_match_report.json').read_text(encoding='utf-8'))
    assert old['signatures']['raw']['independent_generator_sha256']==sha('evaluate_independent_calibration.py')
    assert old['amendment_sha256']==sha('calibration_results/independent_preregistration.json')
    checkpoint_hashes={}
    for group in SPECS:
        model=StopGradientAgent(checkpoint=root/group/'last.pth').model
        initial=StopGradientAgent(checkpoint=root/group/'initial.pth').model
        saved=torch.load(root/group/'last.pth',weights_only=True)
        assert saved['epoch']==config['epochs'] and saved['seed']==config['seed'] and saved['trained']
        assert tensor_hash(initial.state_dict())==config['initial_full_hashes'][group]
        assert tensor_hash(model.base.state_dict())==config['base_parameter_hash']
        assert tensor_hash(model.provider.state_dict())==config['provider_parameter_hash']
        history=json.loads((root/group/'history.json').read_text(encoding='utf-8'))
        assert len(history)==config['epochs']
        for other in SPECS:
            h=json.loads((root/other/'history.json').read_text(encoding='utf-8'))
            assert [(r['steps'],r['shared_batch_digest']) for r in history]==[(r['steps'],r['shared_batch_digest']) for r in h]
        checkpoint_hashes[group]=sha(root/group/'last.pth')
        assert checkpoint_hashes[group]==regression['checkpoint_sha256'][group]
    log=Path('stop_gradient_all_tests.log').read_text(encoding='utf-8',errors='replace')
    assert log.rstrip().endswith('OK') and 'skipped=' not in log
    count=int(re.search(r'Ran (\d+) tests',log).group(1))
    gradients={}
    for group in SPECS:
        rows=[r for r in probes if r['group']==group]
        active=[r for r in rows if r['policy_norm']>1e-12 and r['counterfactual_auxiliary_norm']>1e-12]
        assert len(rows)==config['epochs']
        assert all(r['shared_auxiliary_gradient_transmitted']==SPECS[group]['shared_aux_gradient'] for r in rows)
        if not SPECS[group]['shared_aux_gradient']:assert all(r['actual_auxiliary_shared_norm']==0 for r in rows)
        gradients[group]=dict(probes=len(rows),nonzero_probes=len(active),
            mean_cosine=float(np.mean([r['counterfactual_cosine'] for r in active])) if active else None,
            negative_cosine_fraction=float(np.mean([r['counterfactual_cosine']<0 for r in active])) if active else None,
            actual_shared_auxiliary_gradient_enabled=SPECS[group]['shared_aux_gradient'])
    write_json(root/'integrity_report.json',dict(completed=True,tests_passed=count,matched_initialization=True,
        matched_batches_and_budgets=True,base_and_provider_frozen=True,all_768_trace_hashes_valid=True,
        all_768_exact_replays_verified=True,cross_seed_start_layout_reuse=0,checkpoint_sha256=checkpoint_hashes,
        gradient_routing_passed=True,calibration=False,reinforcement_learning=False,
        new_games_across_stages=640,historic_B_games_reused=128,cli_four_cells_match_registered_games=True,
        single_training_seed_only=True,spaced_seeds_reused_development=True))
    write_json(root/'gradient_summary.json',gradients)
    primary=match['factorial_contrasts']['frozen_neural']
    findings=dict(completed=True,primary='frozen_neural mean rank',
        input_effect_at_G0=primary['input_at_G0']['mean_rank'],input_effect_at_G1=primary['input_at_G1']['mean_rank'],
        gradient_effect_at_F0=primary['gradient_at_F0']['mean_rank'],gradient_effect_at_F1=primary['gradient_at_F1']['mean_rank'],
        input_main_effect=primary['input_main_effect']['mean_rank'],
        gradient_main_effect=primary['gradient_main_effect']['mean_rank'],interaction=primary['interaction']['mean_rank'],
        best_point_estimate_cell=min(SPECS,key=lambda g:match['groups'][g]['styles']['frozen_neural']['mean_rank']),
        stable_input_benefit_demonstrated=False,stable_negative_transfer_proven=False,
        local_gradient_conflicts_observed=any(v['negative_cosine_fraction'] and v['negative_cosine_fraction']>0 for g,v in gradients.items() if SPECS[g]['shared_aux_gradient']),
        default_changed=False,promotion_recommended=False,
        limitation='one training seed, eight reused spaced development seeds; rank intervals include zero; repeat before causal generalization')
    write_json(root/'module_findings.json',findings)
    names=dict(mean_rank='平均顺位',mean_score='平均终局分',win_rate='和牌率 pp',deal_in_rate='放铳率 pp',last_rate='末位率 pp')
    lines=['# stop-gradient 危险度四格消融报告','',
        '## 范围与主要结论','',
        '本轮完成四格匹配监督训练、回归和完整对局。没有校准、没有强化学习，没有替换默认模型。'
        '四格分别控制固定危险度输入和危险度辅助梯度，不把预测器数值变化混入输入有无的比较。'
        '只有一个训练随机种子，区间不覆盖训练不确定性；对局使用已用于校准实验的间隔开发种子，不能称未见过的最终确认。','',
        '**本轮没有证实任一因素稳定提高主要对手下的顺位；F1G0 是值得复验的候选，默认仍保持旧防守模型。**','',
        '- 危险输入在 G0 时有利的点估计、在 G1 时不利的点估计；两个简单效应及输入主效应区间均跨零，不能宣布“危险输入有效”或“危险输入无用”。',
        '- 共享危险度监督在两种 F 条件下都提高了辅助头 test AUROC/AP、改善 Brier，但降低了 test 动作匹配率；主要对手下的顺位点估计变差。顺位差的区间仍跨零，尚未证实稳定策略负迁移。',
        '- G1 的 11 个非零梯度探针中各有 7 个余弦为负，但平均余弦略为正。确实存在局部方向冲突，不能将它直接等同为对局变差的唯一根因。',
        '- 四池汇总的无输入条件下，G1 顺位点估计反而改善，说明对手条件会影响结论；应看主要对手、分项和交互，不能只挑汇总均值。',
        '- F1G0 在四格中主要对手与四池汇总的点估计最好，但它没有降低放铳率。不能只根据平均顺位点估计就替换默认；优先对这一配对做多训练 seed 复验，并使用未使用的新间隔种子。','',
        '### frozen_neural 主要对手下的效应','',
        '| 对比 | 平均顺位差（负更好） | 配对 95% 区间 |','|---|---:|---|']
    for key in ('input_at_G0','input_at_G1','gradient_at_F0','gradient_at_F1','input_main_effect','gradient_main_effect','interaction'):
        value=primary[key]['mean_rank'];lo,hi=value['seed_cluster_95_interval']
        lines.append(f"| {key} | {value['difference']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    lines+=['','输入 F：actor 概率来自同一冻结 B 提供器，并始终 stop-gradient。共享监督 G：G0 只更新辅助危险度头，G1 同时更新共享编码。'
        'G0 不是未经训练的随机危险度头；四组都训练辅助头。所有组的支付及顺位任务/输入均关闭，GRU 保留。'
        '因此本实验解释的是该隔离条件下的危险概率特征与共享监督，不等价于旧 B/C 联合模型的所有梯度机制。','',
        '## 训练和梯度控制','',
        f"- 单个训练 seed {config['seed']}，四组各 {config['epochs']} 轮；最终每组 {next(iter(training['changes'].values()))['steps']} 次优化。",
        '- 数据：128 场 train / 32 场 validation / 32 场 test，保持整场与日期隔离。test 只在训练后评估，不拟合或选权。',
        '- 相同完整初始权重、每批公开输入/标签/风险 mask/花色增强摘要和步数；AdamW lr0.0005、weight_decay0.01、batch128。',
        '- 原防守主干（包括 Transformer Q/K/V）和独立 B 提供器完全冻结。训练新增事件嵌入、GRU、状态网络、actor、辅助危险头。',
        '- 各组行为克隆、防守、牌形损失相同；风险 BCE 无类别重加权。共享/策略参数与辅助头分开裁剪，阈值均为 1，避免风险头范数通过统一裁剪影响 G0 策略。',
        '- 正式使用固定第 12 轮 last.pth；另存最佳 validation BC 仅供观察，未用于本次对局。',
        '- 并行启动时 Windows 拒绝创建 F0G1 目录，该组尚无训练配置或权重。顺序创建目录后按相同源码、seed、12 轮及线程数从头补跑；其它三组保留。完整批次摘要、初始权重和步数均重新核对，未拼接不同运行的中间权重。详见 operational_recovery.json；后续入口已先顺序准备 worker 目录。',
        '- 四组 actor 均不能通过危险输入反传至危险头；G0 额外在辅助头入口 detach，共享状态仍正常接收直接 actor 路径梯度。','',
        '| 组别 | F：actor 使用冻结危险概率 | G：辅助风险梯度回传共享 | 可训练参数数 |',
        '|---|---|---|---:|']
    for group,factors in SPECS.items():
        lines.append(f"| {group} | {'是' if factors['risk_input'] else '否'} | {'是' if factors['shared_aux_gradient'] else '否'} | {config['parameters'][group]['trainable']} |")
    lines+=['','### 共享参数的梯度方向探针','',
        '每轮第一批训练数据记录策略梯度与未阻断风险梯度的余弦。G0 的后者为反事实探针，实际不更新共享参数。'
        '排除策略/辅助范数为零的探针；第一轮 actor 零初始化可能导致共享策略梯度为零。'
        '这些少量预定批次只说明局部方向关系，不能单独证明稳定负迁移。','',
        '| 组别 | 有效探针数 | 平均余弦 | 负余弦比例 | 实际辅助梯度进入共享 |','|---|---:|---:|---:|---|']
    for group,v in gradients.items():
        cosine='不适用' if v['mean_cosine'] is None else f"{v['mean_cosine']:.5f}"
        negative='不适用' if v['negative_cosine_fraction'] is None else f"{v['negative_cosine_fraction']:.2%}"
        lines.append(f"| {group} | {v['nonzero_probes']} / {v['probes']} | {cosine} | {negative} | {'是' if v['actual_shared_auxiliary_gradient_enabled'] else '否'} |")
    lines+=['','## test 离线指标','',
        '下表危险度指标属于各组自己的辅助头；F1 actor 实际使用的冻结 B 提供器没有更新，其预测不随组别改变。','',
        '| 组别 | 动作匹配率 | 加权 BC NLL | 辅助头 AUROC | AP | ECE10 | Brier |','|---|---:|---:|---:|---:|---:|---:|']
    for group,value in training['test'].items():
        d=value['danger']
        lines.append(f"| {group} | {value['action_accuracy']:.3%} | {value['weighted_nll']:.6f} | {d['auroc']:.6f} | {d['average_precision']:.6f} | {d['ece10']:.6f} | {d['brier']:.8f} |")
    lines+=['','## 完整对局','',
        '种子固定为 120000000 + 104729*i（i=0..7），四座位、speed / cautious / calling / frozen_neural 四池。'
        '所有神经网络对手均固定旧防守权重。每版本 128 场；四格模型新跑 512 场，默认 defensive 新跑 128 场，B-raw 复用上轮 128 场。'
        '共 640 场新生成、128 场复用、768 条正式记录，逐一精确重放核对日志与最终指纹；跨种子起手牌/宝牌布局重用为零。'
        '同一种子跨座位、模式、风格的牌山共用属于预期匹配设计，不算跨种子重用。','',
        '| 对手 | 版本 | 场数 / 局数 | 平均顺位 | 和牌率 | 放铳率 | 末位率 | 平均终局分 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for style in [*config['opponents'],'combined']:
        for group,data in match['groups'].items():
            v=data['combined'] if style=='combined' else data['styles'][style]
            lines.append(f"| {style} | {group} | {v['matches']} / {v['rounds']} | {v['mean_rank']:.5f} | {v['win_rate']:.3%} | {v['deal_in_rate']:.3%} | {v['last_rate']:.3%} | {v['mean_score']:.1f} |")
    lines+=['','### 简单效应、主效应、交互与参考差值','',
        '所有差值方向为名称中的前者减后者；input_main_effect 是两个输入简单效应的均值，gradient_main_effect 同理。'
        'interaction=(F1G1−F0G1)−(F1G0−F0G0)。顺位、放铳、末位率的负差值更好。'
        '按八个间隔起始种子块配对 bootstrap 5,000 次；同块保留所有座位和风格，率使用各模型自己的总局数作分母。'
        '区间为探索性、未校正多重比较、不包含训练 seed 波动。旧 B 与新组的输入来源、支付分支、初始化和梯度规则不同，参考差值不能全部归因于 stop-gradient。','',
        '| 对手 | 对比 | 指标 | 差值 | 配对 95% 区间 |','|---|---|---|---:|---|']
    for style,comparisons in match['factorial_contrasts'].items():
        for name,metrics in comparisons.items():
            for key,value in metrics.items():
                scale=100 if key in ('win_rate','deal_in_rate','last_rate') else 1
                lo,hi=[v*scale for v in value['seed_cluster_95_interval']]
                lines.append(f"| {style} | {name} | {names[key]} | {value['difference']*scale:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    lines+=['','## 回归与行为变化','',f'- 全套 {count} 项测试通过，无跳过；包括已训练权重回载与梯度路由。',
        '- G0 的风险标签反转并放大损失 100 倍时，优化一步后的非风险头参数逐位一致，证明分离裁剪切断了间接更新影响。',
        '- 四个原案例 64 / 415 / 433 / 528 的动作与语义另列；动作变化不自动算结构 bug。弱手牌防守案例 528 的安全性单独报告。',
        '- 四组初始策略在四个案例上均与同一冻结防守基线逐位一致；不同 feature 槽不会带来初始动作优势。',
        '- 冻结提供器的原始 logit 在相同公开输入下逐位一致；四组新训练辅助头的 logits 可以不同，不能要求它们与旧模型相同。',
        '- 回归中的梯度探针不执行 optimizer.step，所有模型 state_dict 哈希前后不变。','',
        '| 案例 | F0G0 | F1G0 | F0G1 | F1G1 | B-raw | defensive |','|---|---|---|---|---|---|']
    for step,entries in regression['cases'].items():
        lines.append('| '+step+' | '+' | '.join(str(entries[g]['choice']['tile'] or entries[g]['choice']['kind']) for g in [*SPECS,'B-raw','defensive'])+' |')
    lines+=['',f"案例 528 所选动作对所有立直者为现物：`{regression['weak_case_528_safety']}`。",'',
        '四组也通过命令行新格式入口各完整运行并重放一个半庄，动作轨迹及终局结果与正式对应条件完全一致；这些为重复验收，不增加正式样本数。','',
        '`decision_change_report.json` 保存四个简单效应的真实首次轨迹分歧，在完全相同的公开历史下回载全部四组推理，记录手牌、牌河、候选动作、固定提供器风险以及各组辅助风险与 actor 输入。'
        '最终成绩差是整个后续分歧轨迹的结果，不能全归因于首个弃牌。','',
        '| 对比 / 对手 | 改变轨迹的半庄数（每格 32 场） |','|---|---:|']
    for key,value in changes['trajectory_changes'].items():lines.append(f"| {key} | {value['changed_matches']} |")
    lines+=['','## 审计信息','',f"- 公共初始完整张量哈希：`{next(iter(config['initial_full_hashes'].values()))}`。",
        f"- 公共训练批次摘要：`{next(iter(training['changes'].values()))['batch_digest']}`。",
        f"- B 提供器 checkpoint SHA256：`{config['provider_checkpoint_sha256']}`。"]
    for group,value in checkpoint_hashes.items():lines.append(f'- {group} 最终 checkpoint SHA256：`{value}`。')
    lines+=['','根目录 `STOP_GRADIENT_README.md` 给出方法边界和复现命令。对局支付、局内点差、立直后放铳分布保留在 `match_report.json`。'
        '本轮不执行后续校准、强化学习或默认权重切换；若要推断跨训练初始化的稳定结论，需独立预注册多个训练 seed，并在未使用的新间隔种子上确认。','']
    (root/'stop-gradient四格消融报告.md').write_text('\n'.join(lines),encoding='utf-8')
    print('REPORT AND INTEGRITY AUDIT COMPLETE',flush=True)


if __name__=='__main__':main()
