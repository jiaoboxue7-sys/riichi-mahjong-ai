"""Build the Chinese replication report from completed verified evidence."""
import json

from danger_calibration import sha
from replicate_stop_gradient import ROOT, GROUPS, validate
from train_ablation import write_json

LABELS=dict(speed='速攻规则对手',cautious='谨慎规则对手',calling='副露规则对手',frozen_neural='冻结防守网络',combined='四类合并')


def cell(d,key):
    x=d[key];v=x['estimate'];lo,hi=x['ci95']
    if key in ('win_rate','deal_in_rate','last_rate'):return f'{v*100:.2f}% [{lo*100:.2f}, {hi*100:.2f}]'
    if key in ('mean_score','mean_point_change'):return f'{v:+.0f} [{lo:+.0f}, {hi:+.0f}]'
    return f'{v:.4f} [{lo:.4f}, {hi:.4f}]'


def delta(d,key):
    x=d[key];v=x['difference'];lo,hi=x['ci95']
    if key in ('win_rate','deal_in_rate','last_rate'):return f'{v*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] pp'
    if key in ('mean_score','mean_point_change'):return f'{v:+.0f} [{lo:+.0f}, {hi:+.0f}]'
    return f'{v:+.4f} [{lo:+.4f}, {hi:+.4f}]'


def main():
    p=validate(ROOT)
    report=json.loads((ROOT/'comparison_report.json').read_text(encoding='utf-8'))
    audit=json.loads((ROOT/'match_audit.json').read_text(encoding='utf-8'))
    training=json.loads((ROOT/'training_report.json').read_text(encoding='utf-8'))
    regression=json.loads((ROOT/'regression_report.json').read_text(encoding='utf-8'))
    tests=json.loads((ROOT/'test_report.json').read_text(encoding='utf-8'))
    assert all(d['completed'] for d in (report,audit,training,regression,tests))
    lines=['# F1G0 / F0G0 三训练种子匹配复验','',
        '本轮实际执行监督模仿学习训练和完整半庄评测；没有强化学习、没有后校准，也没有更换默认防守模型。',
        '', '## 预登记与实验控制','',
        f"- 三个全新训练种子：`{p['training_seeds']}`。每个种子内 F0G0/F1G0 相同全部初始张量、相同批次及花色增强摘要；跨训练种子初始化与批次不同。",
        '- 两组均阻断危险度辅助损失到共享编码的梯度，并将危险头/策略分别裁剪；F1G0 额外输入固定 B 预测器的原始危险概率，F0G0 对应槽为零。支付/顺位分支关闭。',
        '- F0G0 仍保留原有防守特征和冻结防守基础模型；本比较衡量额外三维学习式危险概率的增量价值，不能解释为“有防守”与“完全无防守”的比较。',
        '- 防守基础网络及 B 危险预测器完全冻结。两组新增事件编码、GRU、状态和残差 actor 正常学习，辅助危险头也实际学习。本轮只复验 G0 下危险度输入的效果，不能重新估计 G1 梯度冲突效应。',
        '- 同一 128 场训练 / 32 场验证 / 32 场测试牌谱划分，核验全部分片；训练固定 12 轮、batch128、AdamW lr0.0005、weight_decay0.01；固定最后一轮权重用于正式对局。验证最佳文件仅保存，不参与正式选权，测试/回归/对局均未用于拟合或选权。',
        f"- 对局种子在首次训练前登记为 `220000000 + 104729*i, i=0..31`，范围 {p['evaluation_seeds'][0]}–{p['evaluation_seeds'][-1]}。扫描既有种子文件和配置确认无重叠；没有按收益挑选、删除或补换种子。",
        '- 每个模型 32 种子 × 4 座位 × 4 类对手 =512 场；6 个训练模型共3072场，固定默认防守对照另跑512场，共3584条正式半庄记录。对照共享，绝不把它复制成1536个独立样本。',
        '- 对手为 speed / cautious / calling / frozen_neural，三名对手均来自当前指定风格；冻结网络对手始终使用同一默认防守检查点。对局引擎、规则、输入信息边界均与上轮一致。',
        '- 保留旧训练器源代码以免破坏历史实验哈希。其子目录 config 内旧8种子、单次复验等遗留描述不驱动本轮评估；本轮根目录 preregistration.json 是唯一评估协议。',
        '', '## 统计口径','',
        '平均顺位越低越好；和牌率=和牌局数/总局数；放铳率=放铳局数/总局数，双荣和按一局放铳计数；收益=最终点数−25000，单位为每半庄点数，含立直棒与结算。此收益不是额外添加马点的天凤段位收益。',
        '',
        '合并估计对三个训练种子等权：先在每个训练种子内计算指标，再取平均。四类对手各有相同场数，合并和牌/放铳率在每个训练种子内使用其总局数作分母。单次训练与简单池化描述统计另存 JSON，池化率与训练种子等权率可能略有差异。',
        '',
        '表中方括号是95%置信区间：进行10000次配对交叉 bootstrap，同时重采样3个训练种子和32个对局种子；同一重采样用于两组，所有相关座位和风格保留在同一对局种子块，各模型保留自己的局数分母。默认模型只重采样32个对局种子，不引入虚构训练重复。另报告每个训练种子的配对区间，后者只覆盖对局变异。',
        '',
        '预登记主要比较：冻结防守网络对手下 F1G0−F0G0 的平均顺位。其余指标、风格和相对默认模型比较为次要结果；区间未作多重比较校正。只有3个训练种子，训练不确定性估计仍较粗，区间不能当成全面强度证明。',
        '', '## 对局结果：点估计 [95% CI]','']
    budget=['## 实际训练预算核验','', '| 训练种子 | 两组各自优化步数 | 初始参数摘要（两组相同） | 批次摘要（两组相同） | 配对训练进程耗时（秒） |', '|---|---|---|---|---|']
    for seed,r in training['reports'].items():
        change=r['changes']['F0G0'];initial=r['config']['initial_full_hashes']['F0G0']
        budget.append(f"| {seed} | {change['steps']} | {initial[:16]}… | {change['batch_digest'][:16]}… | {r['elapsed_seconds']:.1f} |")
    budget+=['', '摘要完整值、每轮匹配记录和模块更新范数均保存在 training_report.json 及各训练目录 history.json。跨种子的窗口批次数可略有差异，但每一对的输入、标签、增强与步数完全一致。','']
    i=lines.index('## 统计口径');lines[i:i]=budget
    for style,d in report['scopes'].items():
        lines += [f'### {LABELS[style]}','',
            '| 模型 | 平均顺位 | 和牌率 | 放铳率 | 每半庄收益 | 末位率 |',
            '|---|---|---|---|---|---|']
        for group,stats in d['groups'].items():
            lines.append('| '+group+' | '+' | '.join(cell(stats,k) for k in ('mean_rank','win_rate','deal_in_rate','mean_point_change','last_rate'))+' |')
        lines += ['', '| 配对差值（前者−后者） | 平均顺位 | 和牌率差 | 放铳率差 | 收益差 |', '|---|---|---|---|---|']
        for name,stats in d['contrasts'].items():
            lines.append('| '+name+' | '+' | '.join(delta(stats,k) for k in ('mean_rank','win_rate','deal_in_rate','mean_point_change'))+' |')
        lines.append('')
    lines += ['## 各训练种子是否复现','', '| 对手范围 | 训练种子 | F1G0−F0G0 顺位差 [仅对局 CI] | 和牌率差 | 放铳率差 | 收益差 |', '|---|---|---|---|---|---|']
    for style,dd in report['per_training_seed'].items():
        for seed,d in dd.items():
            stats=d['contrasts']['F1G0-F0G0']
            lines.append('| '+LABELS[style]+' | '+seed+' | '+' | '.join(delta(stats,k) for k in ('mean_rank','win_rate','deal_in_rate','mean_point_change'))+' |')
    lines += ['', '完整的每个训练种子、每种对手和默认模型的绝对指标与区间保存在 comparison_report.json。',
        '', '## 回归与真实性核验','',
        f"- 新增统计测试与原有完整测试共 {tests['tests_run']} 项，失败 {tests['failures']}，错误 {tests['errors']}，跳过 {tests['skipped']}。",
        '- 六个末轮检查点均重新加载，四个既有复盘公开局面均输出合法动作。原始冻结提供器危险 logit 在全部六模型间逐位一致，并保存数值样本及摘要；初始策略 logit 与默认防守模型逐位一致。新增共享编码与策略训练后允许改变输出，不能要求六个训练后的策略 logit 相同。',
        f"- 本轮四案例 × 六模型共24次决策中，相对上轮单训练种子的动作变化为 {sum(e['changed_from_previous_training_seed'] for case in regression['cases'].values() for e in case['models'].values())} 次；这四个案例的稳定性不能替代新种子完整对局评估。",
        '- 对全部六模型验证：策略损失能更新共享编码，不能进入辅助危险头或冻结提供器；危险度 BCE 只能进入自己的危险头，不进入共享编码。回归运行前后全部网络张量摘要一致。',
        f"- 全部 {audit['exact_replays_verified']} 条正式记录按保存动作精确重放，终局点数、顺位、完整事件及状态摘要均一致；跨32种子重复起手布局为 {audit['layout_audit']['cross_seed_reused_start_layouts']}。相同种子下跨模型/座位/风格的牌墙共享属于配对设计。",
        '- 512条默认对照记录只生成一次。冻结网络风格中四人策略均相同，轮换观察四个座位后默认平均顺位恒为2.5，其零宽条件区间是该对称设计的结果。3584是正式记录数，不是3584个独立样本。',
        '- 生成器接入时修正了一次不存在的完成状态字段：首轮未写出任何正式牌谱；保留修正前签名日志，全部正式牌谱使用同一修正后生成器签名。',
        '', '| 复盘步骤 | 模型 | 本轮动作 | 相对上轮单训练种子是否变化 | 全员立直现物标记 |', '|---|---|---|---|---|']
    for step,case in regression['cases'].items():
        for key,e in case['models'].items():
            lines.append(f"| {step} | {key} | {e['choice']['kind']} {e['choice']['tile'] or ''} | {e['changed_from_previous_training_seed']} | {e['safe_all_riichi']} |")
    lines += ['', '动作变化只作为独立复验的观察记录，不据此重新调参、筛选训练种子或强求动作匹配。现物标记用于描述，不等价于完整防守质量结论。',
        '', '## 结论边界','']
    main=report['scopes']['frozen_neural']['contrasts']['F1G0-F0G0']['mean_rank']
    lo,hi=main['ci95']
    if lo<=0<=hi:
        lines.append(f"主要比较顺位差为 {main['difference']:+.4f}，95% CI [{lo:+.4f}, {hi:+.4f}]，仍跨0。此次复验没有确认危险度特征在 G0 条件下稳定改善顺位；点估计的方向与收益/放铳等次要变化应一起阅读，不能据此宣布模块有用或无用。")
    else:
        direction='改善' if hi<0 else '恶化'
        lines.append(f"主要比较顺位差为 {main['difference']:+.4f}，95% CI [{lo:+.4f}, {hi:+.4f}]，本次32种子队列支持 G0 条件下危险度输入导致顺位{direction}。此结论限定于当前数据、架构与四类固定对手；3个训练种子仍不足以覆盖广泛训练变异。")
    per_seed=report['per_training_seed']['frozen_neural']
    lines+=['', '神经网络对手下，三个训练种子的 F1G0−F0G0 顺位点估计依次为：'+
        '、'.join(f"{seed}: {d['contrasts']['F1G0-F0G0']['mean_rank']['difference']:+.4f}" for seed,d in per_seed.items())+
        '。点估计方向与置信区间是否排除零是两件事；前者不能替代后者。']
    combined=report['scopes']['combined']['contrasts']
    lines+=['', '四类合并的新增危险输入效应：顺位差 '+delta(combined['F1G0-F0G0'],'mean_rank')+
        '；和牌率差 '+delta(combined['F1G0-F0G0'],'win_rate')+
        '；放铳率差 '+delta(combined['F1G0-F0G0'],'deal_in_rate')+
        '；每半庄收益差 '+delta(combined['F1G0-F0G0'],'mean_point_change')+
        '。应同时评估和牌、防守及收益的取舍，不能只看较低的放铳点估计。',
        '', 'F1G0 相对默认模型，四类合并的放铳率差为 '+delta(combined['F1G0-defensive'],'deal_in_rate')+
        '，顺位差为 '+delta(combined['F1G0-defensive'],'mean_rank')+
        '，收益差为 '+delta(combined['F1G0-defensive'],'mean_point_change')+
        '。这些属于未作多重校正的次要比较，不据此更换默认模型。']
    lines += ['', 'F1G0−F0G0 是匹配的新增危险概率输入效应；两组相对旧默认模型的差异则同时包含新增编码/策略及本轮监督训练，不能全部归因于危险概率。本轮没有 G1 复验，不能仅凭 F1G0/F0G0 推断多任务梯度冲突是根因。也没有测试新对手架构、线上天凤水平或长期自博弈改进；保持当前默认模型。',
        '', '## 文件与复现','',
        '- preregistration.json：先于训练/评估登记的种子、训练、对局和统计口径。',
        '- runs/<训练种子>/<F0G0或F1G0>/{initial,last,best_validation_bc}.pth：六套实际权重；正式只用last。',
        '- training_report.json、regression_report.json、test_report.json：预算、批次、冻结参数、回归和测试证据。',
        '- comparison_report.json：全部绝对/配对指标与置信区间、分训练种子结果、分布和完整记录索引。',
        '- match_audit.json / match_traces：逐条记录文件哈希、模型/规则/代码签名、回放和布局审计。',
        '- checkpoint_hashes.json：模型文件 SHA256；默认权重文件哈希和预登记一致。',
        '', '```powershell',
        '# 已完成实验可重新审计与统计；不会重新训练或更改默认模型',
        'python replicate_stop_gradient.py consolidate',
        'python regress_stop_gradient_replication.py',
        'python evaluate_stop_gradient_replication.py audit --workers 8',
        'python stop_gradient_replication_stats.py',
        'python summarize_stop_gradient_replication.py',
        '```','']
    hashes={str(ROOT/'runs'/str(s)/g/'last.pth'):sha(ROOT/'runs'/str(s)/g/'last.pth') for s in p['training_seeds'] for g in GROUPS}
    hashes['defensive_results/best.pth']=sha('defensive_results/best.pth')
    write_json(ROOT/'checkpoint_hashes.json',hashes)
    (ROOT/'F1G0与F0G0三种子匹配复验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    print('CHINESE REPLICATION REPORT WRITTEN',flush=True)


if __name__=='__main__':main()
