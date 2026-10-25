"""Render a report from completed measurements; never pick weights from games."""
import argparse
import json
from pathlib import Path

from train_ablation import write_json

LABELS={'baseline':'旧防守基准','C-old':'历史 event（主干曾更新）',
        'H0':'新增状态与策略分支','H':'GRU，无辅助头','A':'GRU＋危险度',
        'B':'GRU＋危险度＋支付','C':'GRU＋全部头','D':'展平历史＋全部头',
        'P':'顺序无关池化＋全部头','R':'GRU＋全部监督，顺位不输入策略'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('ablation_results'))
    args=parser.parse_args();root=args.directory
    train=json.loads((root/'training_report.json').read_text(encoding='utf-8'))
    games=json.loads((root/'match_report.json').read_text(encoding='utf-8'))
    regression=json.loads((root/'regression_outcomes.json').read_text(encoding='utf-8'))
    dependency=json.loads((root/'dependency_diagnostics.json').read_text(encoding='utf-8'))
    if not train['completed'] or not games['completed']:raise ValueError('Experiment incomplete')
    lines=['# 冻结主干匹配消融：实际训练与完整对局比较','',
        '本报告由保存的训练与对局指标生成。所有数字均为实际运行结果；未做概率校准或强化学习。','',
        '## 实验条件','',
        f"- 主体8组均从同一旧防守权重初始化并冻结其全部参数；训练随机种子 {train['config']['seed']}，固定 12 轮，使用最后一轮。",
        '- 128 场训练、32 场验证、32 场测试，保持原有日期与整场划分；测试与复盘案例不参与拟合或选权重。',
        '- 每组共用相同批次与花色增强；共同参数显式复制，初始残差为零；停用头没有监督或预测特征。',
        '- 原 71000–71007 共 8 个开发对局种子，四席轮换、四类固定对手，每组 128 场完整半庄。',
        '- Baseline 和 C-old 经签名核验后复用原牌谱，本轮重新精确重放；新组对局实际重新生成。',
        '- 另对全部256场历史参照重新执行当前策略自主决策，要求逐步动作及终局结果与缓存一致，见 reference_policy_reexecution.json。',
        '- C-old 更新过旧主干，仅作为历史部署参考，不充当匹配 C。',
        '- H0−Baseline 包含新增4维公共上下文（含局次）、状态/策略分支和额外训练的联合影响；H−H0 才保持上下文一致来检查历史表示。',
        f"- 主体精确重放核验 {games['exact_replays_verified']} 场，使用一个训练随机种子；B/R另有两个种子的复验，见末节。",'',
        '## 四类对手完整对局','',
        '| 组别 | 速度型顺位 | 防守型顺位 | 副露型顺位 | 神经对手顺位 | 汇总顺位 | 汇总和牌率 | 汇总放铳率 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,g in games['groups'].items():
        c=g['combined'];s=g['styles']
        lines.append(f"| {name}：{LABELS[name]} | {s['speed']['mean_rank']:.4f} | {s['cautious']['mean_rank']:.4f} | {s['calling']['mean_rank']:.4f} | {s['frozen_neural']['mean_rank']:.4f} | {c['mean_rank']:.4f} | {c['win_rate']:.2%} | {c['deal_in_rate']:.2%} |")
    lines+=['','规则对手池可能出现顺位天花板；主比较关注冻结神经对手池。汇总和牌率按实际局数加权，平均顺位按各组相同场数平均。','',
        '## 模块增量：神经对手池的成对比较','',
        '差值为前组减后组：顺位负值更好，和牌率正值更好，放铳率负值更好。区间按同一对局种子包含的四席共同重采样，5000 次。','',
        '| 比较 | 顺位差 [95%区间] | 和牌率差（百分点） | 放铳率差（百分点） |',
        '| --- | ---: | ---: | ---: |']
    summaries={}
    for pair in ('H0-baseline','H-H0','A-H','B-A','C-B','D-C','P-C','R-B','C-R','C-C-old'):
        c=games['comparisons']['frozen_neural'][pair];r=c['mean_rank'];lo,hi=r['seed_cluster_95_interval']
        lines.append(f"| {pair} | {r['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {100*c['win_rate']['difference']:+.2f} | {100*c['deal_in_rate']['difference']:+.2f} |")
        summaries[pair]=dict(rank=r,win_rate=c['win_rate'],deal_in_rate=c['deal_in_rate'],
            interpretation=('探索性区间支持前组顺位更好；待独立训练复验' if hi<0 else
                            '探索性区间支持前组顺位更差；待独立训练复验' if lo>0 else
                            '区间跨零或触及零，尚不能区分稳定贡献'))
    lines+=['','这些是多项探索比较，未作多重比较校正，不能把一次筛查胜出称为稳定因果贡献。各比较的和牌/放铳区间、四风格汇总区间见 `match_report.json`。','',
        '## 离线预测与参数核验','',
        '| 组别 | 动作准确率 | 危险度 AUROC | AP | ECE10 | 支付 MAE（点） | 顺位准确率 | 可训练参数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,v in train['test'].items():
        d=v['danger'];p=v['conditional_base_loss'];r=v['rank']
        risk=[f"{d[k]:.5f}" for k in ('auroc','average_precision','ece10')] if d else ['—']*3
        lines.append(f"| {name} | {v['action_accuracy']:.2%} | {' | '.join(risk)} | "+
                     (f"{p['mae_points']:.0f}" if p else '—')+' | '+
                     (f"{r['accuracy']:.2%}" if r else '—')+f" | {train['config']['parameters'][name]['trainable']} |")
    lines+=['','停用任务指标记为不适用。所有新组的旧主干/QKV 变化为零，这正是冻结实验应有的结果；启用的新分支更新量见 `training_report.json`。',
        'D 使用每事件 32→2 的低秩投影后展平到 192→24，保留位置顺序；P 为掩码均值池化＋MLP，忽略事件先后。编码器参数量分别报告于配置，编码器对照仍有结构与容量差异。','',
        '## 顺位监督与预测输入的区分','',
        '- R−B：增加顺位辅助监督，不向 actor 提供顺位概率，观察共享表示是否受益。',
        '- C−R：启用顺位概率输入及其行为克隆梯度路径；不能单独归因为“概率数值有用”。',
        '- C−B：顺位模块整体增量。完整的冻结外部顺位预测器四格实验留待必要时追加；本轮不声称已完全隔离梯度冲突。','',
        '## 现有模型输入依赖诊断','',
        '固定 C-old，在验证集逐项置零。它衡量输入敏感性，可能产生分布外特征，不是重训练因果消融。','',
        '| 置零项 | 动作翻转数 / 决策数 | 翻转率 |',
        '| --- | ---: | ---: |']
    for name,d in dependency['diagnostics'].items():
        lines.append(f"| {name} | {d['action_flips']} / {d['samples']} | {d['action_flip_rate']:.2%} |")
    lines+=['','## 复盘回归案例','',
        f"- 旧主干完全一致核验：{regression['all_frozen_bases_identical']}。",
        f"- 已确认的弱手对立直现物防守案例全部通过：{regression['all_known_defense_cases_pass']}。",
        '- 其他战略案例允许合理改变动作，逐组记录，不锁定为原策略动作；尤其步骤 433 已存在对手立直。','',
        '| 组别 | step64 | step415 | step433 | step528 |',
        '| --- | --- | --- | --- | --- |']
    for name,r in regression['groups'].items():
        lines.append('| '+name+' | '+' | '.join(r['cases'][str(s)]['chosen'] for s in (64,415,433,528))+' |')
    change_path=root/'decision_change_cases.json'
    if change_path.exists():
        changed=json.loads(change_path.read_text(encoding='utf-8'))
        lines+=['','另保存新旧策略在神经对手对局中出现不同决策的公开局面，见 `decision_change_cases.json`。这是按差异筛选的少量例子，不是代表性动作翻转率，也不参与本轮训练或权重选择。',
                '这些快照只含己方手牌与公开状态；候选概率均来自新模型，baseline 栏表示旧策略会选择的动作。']
    lines+=['','## 证据边界与下一步','']
    for pair,value in summaries.items():lines.append(f"- {pair}：{value['interpretation']}。")
    lines+=['','主体筛查只适用于当前96条截断的压缩公开事件表示、数据规模、冻结主干和12轮预算；编码器优劣不能推广为GRU在麻将上普遍有用或无用。相同开发种子的结果不能代替新种子确认，一个训练种子也不能评估训练波动。默认模型不据此自动更换。',
        '已知危险度高概率区间可靠性问题仍保留；本轮没有校准或强化学习。危险度标签为“对手可合法荣和”，支付标签为条件基础支付，顺位为状态预测而非动作反事实价值。','',
        '复现命令、分组定义、原始文件位置见项目根目录 `ABLATION_README.md`。']
    (root/'消融实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(root/'module_findings.json',dict(primary_pool='frozen_neural',pairs=summaries,
        stable_causal_claim=False,training_replicates=1,independent_evaluation_seeds=8,
        calibration=False,reinforcement_learning=False))
    print(root/'消融实验报告.md')


if __name__=='__main__':main()
