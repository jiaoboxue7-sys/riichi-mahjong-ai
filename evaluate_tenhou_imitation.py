"""Fresh complete hanchan evaluation, separate from imitation action accuracy."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from env_adapter import ENGINE_VERSION, RULE_FLAGS
from evaluate_full_policy import paired_interval
from full_policy import FullPolicyAgent
from match_agents import BaselineAgent, NeuralDiscardAgent
from play_match import replay_match
from train_full_policy import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=Path('tenhou_imitation_results'))
    p.add_argument('--seed-start', type=int, default=60000)
    p.add_argument('--seeds', type=int, default=8)
    p.add_argument('--baselines-only', action='store_true')
    args = p.parse_args()
    if args.seeds < 1:
        p.error('Need at least one seed')
    args.directory.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    seeds = list(range(args.seed_start, args.seed_start+args.seeds))
    initial_path = Path('full_policy_results/local_patterns/initialized.pth')
    if (args.directory/'config.json').exists():
        cfg = json.loads((args.directory/'config.json').read_text())
        initial_path = Path(cfg['initialize_from']) if cfg.get('initialize_from') else args.directory/'initial.pth'
    paths = [initial_path, Path('transformer_results/mlp_seed42.pth'),
             Path('transformer_results/transformer_seed42.pth'), Path('env_adapter.py'),
             Path('full_policy.py'), Path('match_agents.py'), Path('play_match.py')]
    signature = {'engine': ENGINE_VERSION, 'rule_flags': RULE_FLAGS, 'seeds': seeds,
                 'files': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    cache_path = args.directory/'match_baselines.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache.get('signature') != signature:
        cache = {'signature': signature}
    agents = {'mlp': NeuralDiscardAgent('mlp', paths[1]),
              'old_transformer': NeuralDiscardAgent('transformer', paths[2]),
              'rule_baseline': BaselineAgent(),
              'before_human_imitation': FullPolicyAgent(checkpoint=initial_path)}
    for name, agent in agents.items():
        if name not in cache:
            cache[name] = evaluate(None, seeds, args.directory/'match_traces'/name, agent)
            cache_path.write_text(json.dumps(cache, indent=2), encoding='utf-8')
        print(name, {k: v for k, v in cache[name].items() if k != 'matches_detail'}, flush=True)
    if args.baselines_only:
        return
    human = FullPolicyAgent(checkpoint=args.directory/'best.pth')
    report = {**cache, 'human_imitation': evaluate(human.model, seeds, args.directory/'match_traces'/'human_imitation')}
    report['human_vs_initial'] = paired_interval(report['human_imitation'], report['before_human_imitation'])
    report['human_vs_mlp'] = paired_interval(report['human_imitation'], report['mlp'])
    report['human_vs_rule_baseline'] = paired_interval(report['human_imitation'], report['rule_baseline'])
    traces = sorted((args.directory/'match_traces').rglob('*.json'))
    if len(traces) != args.seeds*4*5:
        raise ValueError('Unexpected number of evaluation traces')
    for trace in traces:
        replay_match(trace)
    report['exact_replays_verified'] = len(traces)
    (args.directory/'match_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('human_imitation', {k: v for k, v in report['human_imitation'].items() if k != 'matches_detail'}, flush=True)
    print('All complete matches replayed exactly:', len(traces), flush=True)


if __name__ == '__main__':
    main()
