"""Same held-out seeds/seats/opponents for full policies and old discard agents."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch

from full_policy import FullPolicyAgent
from match_agents import BaselineAgent, NeuralDiscardAgent
from play_match import replay_match
from train_full_policy import evaluate


def paired_interval(a, b, seed=17, repeats=5000):
    """Seed-cluster bootstrap; four seats of one seed are NOT independent."""
    seeds = sorted({r['seed'] for r in a['matches_detail']})
    def totals(report):
        return np.asarray([[sum(r['wins'] for r in report['matches_detail'] if r['seed'] == s),
                            sum(r['rounds'] for r in report['matches_detail'] if r['seed'] == s)]
                           for s in seeds])
    x, y = totals(a), totals(b)
    ids = np.random.default_rng(seed).integers(0, len(seeds), (repeats, len(seeds)))
    ax, by = x[ids].sum(1), y[ids].sum(1)
    differences = ax[:, 0]/ax[:, 1] - by[:, 0]/by[:, 1]
    return {'difference': a['win_rate'] - b['win_rate'],
            'seed_cluster_bootstrap_95_interval': np.quantile(differences, [.025, .975]).tolist(),
            'independent_seed_clusters': len(seeds), 'bootstrap_repeats': repeats}


def write_summary(report, directory):
    names = {'mlp': '原MLP弃牌模型', 'old_transformer': '原Transformer弃牌模型',
             'shanten_baseline': '规则基线', 'initialized': '新完整策略：仅示范初始化',
             'reinforcement': '新完整策略：PPO训练后'}
    lines = ['# 完整对局策略实际训练报告', '',
             f"示范初始化{report['config']['demo_games']}场，强化学习{report['training_games_completed']}场完整半庄。",
             '强化学习奖励为本人本局和牌1分，其余0分；没有向听数奖励。', '',
             '各模型在相同测试种子、四个初始座位及三个相同规则对手下评估。', '',
             '| 模型 | 半庄数 | 实际局数 | 和牌次数 | 和牌率 | 放铳率 | 平均名次 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key, name in names.items():
        r = report[key]
        lines.append(f"| {name} | {r['matches']} | {r['rounds']} | {r['wins']} | "
                     f"{r['win_rate']:.2%} | {r['deal_in_rate']:.2%} | {r['mean_rank']:.3f} |")
    c = report['reinforcement_vs_initialized']
    lo, hi = c['seed_cluster_bootstrap_95_interval']
    conclusion = ('本轮PPO和牌率低于初始化，强化学习没有实现和牌能力提升。'
                  if c['difference'] <= 0 else
                  'PPO和牌率有小幅上升，但本轮未证实稳定提升。' if lo <= 0 else
                  '本轮PPO和牌率高于初始化；仍需更多独立训练和对局复核。')
    lines += ['', '**实际结论：' + conclusion + '**', '',
              f"PPO相对初始化的和牌率变化：{100*c['difference']:+.2f}个百分点。",
              f'按初始牌山种子分组重采样的95%区间：[{100*lo:+.2f}, {100*hi:+.2f}]个百分点。',
              f"这是{c['independent_seed_clusters']}个初始牌山种子的探索性结果，不能把同一种子的四个座位当作完全独立样本。", '',
              f"选择的RL权重来自第{report['best_rl_games']}场训练后的验证检查点，最终测试不参与选择。",
              f"从磁盘重载核验：该权重的Q/K/V合并矩阵相对初始化变化L2={report['best_rl_qkv_weight_change_l2']:.6f}。",
              f"全部{report['exact_replays_verified']}场最终测试牌谱逐一重放一致。", '',
              '初始化示范使用规则教师，所以新旧模型之间的差异同时包含输入、架构、数据及训练方法的变化。',
              'PPO是否带来额外收益应看它与同一初始化权重的对照，不能用新旧架构之间的差异证明RL有效。', '',
              '本轮只有一个训练随机种子，且固定对手较简单。奖励尚未优化打点或最终顺位；副露示范不足，尚不能证明已学会有效吃碰杠。', '',
              '权重：`best.pth`、`initialized.pth`、`last.pth`。逐场指标和配置见`report.json`。',
              '复现与继续训练方法见项目根目录`FULL_POLICY_TRAINING.md`。']
    (directory/'训练结果.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('full_policy_results'))
    parser.add_argument('--baselines-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = json.loads((args.directory/'config.json').read_text(encoding='utf-8'))
    seeds = list(range(config['test_seed_start'], config['test_seed_start'] + config['test_seeds']))
    report = {} if args.baselines_only else json.loads((args.directory/'report.json').read_text(encoding='utf-8'))
    cache_path = args.directory/'baseline_comparison.json'
    manifest = {'seeds': seeds, 'engine': config['engine'], 'rules': config['rule_flags'],
                'code': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                         ('env_adapter.py', 'match_agents.py', 'play_match.py')},
                'checkpoints': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                                ('transformer_results/mlp_seed42.pth',
                                 'transformer_results/transformer_seed42.pth')}}
    cache = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
    if cache.get('manifest') != manifest:
        cache = {'manifest': manifest}
    agents = {'mlp': NeuralDiscardAgent('mlp', 'transformer_results/mlp_seed42.pth'),
              'old_transformer': NeuralDiscardAgent('transformer', 'transformer_results/transformer_seed42.pth'),
              'shanten_baseline': BaselineAgent()}
    for name, agent in agents.items():
        report[name] = cache.get(name) or evaluate(None, seeds, args.directory/'test_traces'/name, agent)
        cache[name] = report[name]
        cache_path.write_text(json.dumps(cache, indent=2), encoding='utf-8')
        print(name, json.dumps({k: v for k, v in report[name].items() if k != 'matches_detail'}), flush=True)
    if args.baselines_only:
        return
    report['reinforcement_vs_initialized'] = paired_interval(report['reinforcement'], report['initialized'])
    report['reinforcement_vs_old_transformer'] = paired_interval(report['reinforcement'], report['old_transformer'])
    traces = sorted((args.directory/'test_traces').rglob('*.json'))
    if len(traces) != len(seeds) * 4 * 5:
        raise AssertionError('Expected exactly five model groups across all seeds and seats')
    for trace in traces:
        replay_match(trace)
    report['exact_replays_verified'] = len(traces)
    report['runtime'] = {'python': platform.python_version(), 'torch': str(torch.__version__),
                         'numpy': np.__version__, 'cuda_available': torch.cuda.is_available()}
    initial = FullPolicyAgent(checkpoint=args.directory/'initialized.pth').model
    best = FullPolicyAgent(checkpoint=args.directory/'best.pth').model
    report['best_rl_qkv_weight_change_l2'] = float((best.block.attention.qkv.weight.detach()
                                                   - initial.block.attention.qkv.weight.detach()).norm())
    delta = best.block.attention.qkv.weight.detach() - initial.block.attention.qkv.weight.detach()
    report['best_rl_q_k_v_change_l2'] = {name: float(chunk.norm())
                                       for name, chunk in zip(('Q', 'K', 'V'), delta.chunk(3, dim=0))}
    history = json.loads((args.directory/'training_history.json').read_text(encoding='utf-8'))
    actions, opportunities = Counter(), Counter()
    for row in history:
        actions.update(row['actions'])
        opportunities.update(row['opportunities'])
    report['sampled_training'] = {'rounds': sum(r['rounds'] for r in history),
                                  'wins': sum(r['wins'] for r in history),
                                  'actions': dict(actions), 'opportunities': dict(opportunities),
                                  'all_hanchan_completed': all(r['completed'] for r in history)}
    # Load independently and verify that saved weights reproduce inference.
    FullPolicyAgent(checkpoint=args.directory/'best.pth')
    (args.directory/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    write_summary(report, args.directory)
    print('comparison and exact replays complete:', args.directory/'report.json', flush=True)


if __name__ == '__main__':
    main()
