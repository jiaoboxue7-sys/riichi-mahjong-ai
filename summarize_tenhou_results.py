"""Write an auditable Chinese summary using saved data, weights and test logs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import torch

from evaluate_full_policy import paired_interval
from full_policy import FullPolicyAgent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def test_count(path):
    text = Path(path).read_text(encoding='utf-8', errors='replace')
    count = re.search(r'Ran (\d+) tests?', text)
    if count is None or not re.search(r'^OK\s*$', text, re.MULTILINE):
        raise RuntimeError(f'Test log does not confirm success: {path}')
    return int(count[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path('tenhou_imitation_results'))
    p.add_argument('--data', type=Path, default=Path('tenhou_data'))
    args = p.parse_args()
    torch.set_num_threads(2)
    training, matches = read(args.directory/'report.json'), read(args.directory/'match_report.json')
    dataset, provenance = read(args.data/'dataset_manifest.json'), read(args.data/'manifest.json')
    if hashlib.sha256((args.data/'dataset_manifest.json').read_bytes()).hexdigest() != training['config']['dataset_manifest_sha256']:
        raise ValueError('Training report and current dataset manifest differ')
    before = FullPolicyAgent(checkpoint=args.directory/'initial.pth').model
    after = FullPolicyAgent(checkpoint=args.directory/'best.pth').model
    delta = after.block.attention.qkv.weight.detach()-before.block.attention.qkv.weight.detach()
    training['q_k_v_change_l2'] = {k: float(v.norm()) for k, v in zip(('Q','K','V'), delta.chunk(3, dim=0))}
    if not all(v > 0 for v in training['q_k_v_change_l2'].values()):
        raise ValueError('At least one attention projection did not update')
    (args.directory/'report.json').write_text(json.dumps(training, indent=2), encoding='utf-8')
    matches['human_vs_rule_baseline'] = paired_interval(matches['human_imitation'], matches['rule_baseline'])
    calls = Counter()
    for row in matches['human_imitation']['matches_detail']:
        trace = read(args.directory/'match_traces'/'human_imitation'/f'seed{row["seed"]}_seat{row["seat"]}.json')
        for event in trace['mjai_events']:
            if event.get('actor') == row['seat'] and event['type'] in ('chi','pon','daiminkan','ankan','kakan','reach','hora','dahai'):
                calls[event['type']] += 1
    matches['human_action_event_counts'] = dict(calls)
    (args.directory/'match_report.json').write_text(json.dumps(matches, indent=2), encoding='utf-8')
    tests = test_count('tenhou_imitation_tests.log')+test_count('tenhou_regression_tests.log')
    selfplay = read(args.directory/'selfplay_example.json')
    if not selfplay['completed']:
        raise ValueError('All-network selfplay example is incomplete')
    lines = ['# 天凤高手牌谱模仿学习：实际训练报告', '',
             '原始牌谱直接来自天凤官方凤凰卓索引，筛选四人东南战、食断与赤宝牌开启。',
             f"共{len(provenance['games'])}场，四个座位的记录段位为七至十段，Rating范围2019.00–2302.21。",
             '来源URL和文件校验和见`tenhou_data/manifest.json`；原始牌谱及样本仅保存在本地。', '',
             f"严格回放{sum(g['rounds'] for g in dataset['games'])}局，检查物理牌、合法动作、摸牌和宝牌顺序、结算、跨局点数供托及最终点数。",
             f"拒收{len(dataset['rejected'])}场，排除{sum(a['suppressed_ambiguous_passes'] for g in dataset['games'] for a in g['round_audit'])}个有歧义的跳过标签。", '',
             '| 数据集 | 完整场数 | 决策样本 |', '| --- | ---: | ---: |']
    for key, title in [('train','训练'),('validation','验证'),('test','测试')]:
        row = dataset['summary'][key]
        lines.append(f"| {title} | {row['games']} | {row['samples']:,} |")
    lines += ['', '按整场和日期隔离，最新取样日2026-10-10只用于测试。没有赢家筛选，也没有最低向听标签。', '',
              f"从原有完整策略初始化权重微调{training['epochs_completed']}轮，按验证加权NLL选中第{training['best_epoch']}轮。",
              '损失是实际玩家动作的加权交叉熵，训练包含万筒索交换增强。价值头未按和牌结果回归训练。', '',
              '| 独立牌谱测试 | 训练前 | 训练后 |', '| --- | ---: | ---: |',
              f"| 实际动作匹配率 | {training['initial_test']['action_accuracy']:.2%} | {training['imitation_test']['action_accuracy']:.2%} |",
              f"| 加权NLL，越低越好 | {training['initial_test']['weighted_nll']:.4f} | {training['imitation_test']['weighted_nll']:.4f} |", '',
              '| 动作 | 测试样本 | 训练后严格动作匹配率 |', '| --- | ---: | ---: |']
    kind_names = {'discard':'弃牌','pass':'跳过','riichi':'立直','ron':'荣和','tsumo':'自摸',
                  'chi':'吃','pon':'碰','ankan':'暗杠','kakan':'加杠','daiminkan':'大明杠','kyushu_kyuhai':'九种九牌'}
    for key, row in training['imitation_test']['by_kind'].items():
        lines.append(f"| {kind_names.get(key,key)} | {row['support']} | {row['exact_action_accuracy']:.2%} |")
    lines += ['', '匹配率不是最优率，也不是和牌率。明杠、加杠等类别样本很少，百分比不代表稳定掌握。', '',
              '## 完整半庄对照', '',
              '使用60000–60007八个新牌山种子，每个初始座位各一场，各模型对抗三个相同规则对手。', '',
              '| 模型 | 半庄数 | 局数 | 和牌次数 | 和牌率 | 放铳率 | 平均名次 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    names = {'mlp':'原MLP','old_transformer':'原Transformer','before_human_imitation':'同架构训练前',
             'rule_baseline':'规则基线','human_imitation':'高手牌谱模仿模型'}
    for key, name in names.items():
        row = matches[key]
        lines.append(f"| {name} | {row['matches']} | {row['rounds']} | {row['wins']} | {row['win_rate']:.2%} | {row['deal_in_rate']:.2%} | {row['mean_rank']:.3f} |")
    change = matches['human_vs_rule_baseline']
    lo, hi = change['seed_cluster_bootstrap_95_interval']
    lines += ['', f"相对规则基线，本轮和牌率差为{change['difference']*100:+.2f}个百分点；按种子组重采样的95%区间为[{lo*100:+.2f}, {hi*100:+.2f}]个百分点。",
              '这是一种固定规则对手下、8个初始牌山种子的探索性测试，不能解释为线上段位或对不同风格对手的稳定棋力。', '',
              f"训练后模型实战事件计数：{json.dumps(dict(calls),ensure_ascii=False)}。",
              f"全部{matches['exact_replays_verified']}场对照牌谱逐一重放一致。四个座位均由新网络控制的额外半庄完成{selfplay['result']['rounds']}局，并已核验重放。",
              f"解析与原有回归合计{tests}项测试通过。", '',
              f"重载磁盘权重后确认Q/K/V分别变化L2：{training['q_k_v_change_l2']}。", '',
              '## 文件与复现', '',
              '- `best.pth`：验证集选择的完整策略权重。',
              '- `report.json`：独立牌谱测试和训练记录摘要。',
              '- `match_report.json`、`match_traces/`：实际完整半庄指标与可重放牌谱。',
              '- 项目根目录`TENHOU_IMITATION_README.md`：下载、解析、训练、评估命令与数据使用条件。']
    (args.directory/'训练结果.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Summary written:', args.directory/'训练结果.md')


if __name__ == '__main__':
    main()
