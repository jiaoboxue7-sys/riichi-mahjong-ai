"""Seat-rotated full-game comparison; descriptive scores, not discard accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from env_adapter import ENGINE_VERSION, ROOT, RULE_FLAGS
from match_agents import BaselineAgent, NeuralDiscardAgent
from play_match import replay_match, run_match


def evaluate(seeds, architectures, checkpoint_seed, seats, output, max_steps=20000):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {'engine': f'riichienv=={ENGINE_VERSION}', 'mode': '4p-red-half',
              'rule_flags': RULE_FLAGS, 'rules_document': '本项目四人日本立直麻将规则规范_v1.md',
              'rules_sha256': hashlib.sha256((ROOT/'本项目四人日本立直麻将规则规范_v1.md').read_bytes()).hexdigest(),
              'seeds': list(seeds), 'seats': list(seats), 'checkpoint_seed': checkpoint_seed,
              'opponents': 'three minimum-shanten discard agents; take wins/riichi; pass calls',
              'neural_scope': 'discard only; take wins/riichi, pass calls, keep red on score ties',
              'tenhou_fidelity': 'research backend; rulebook U1-U10 not certified',
              'runs': [], 'checkpoints': {}}
    for name in architectures:
        checkpoint = ROOT/'transformer_results'/f'{name}_seed{checkpoint_seed}.pth'
        report['checkpoints'][name] = {'path': str(checkpoint),
                                     'sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        neural = NeuralDiscardAgent(name, checkpoint)
        for seed in seeds:
            for seat in seats:
                agents = {pid: BaselineAgent('shanten', seed*4+pid) for pid in range(4)}
                agents[seat] = neural
                path = output/f'{name}_seed{seed}_seat{seat}.json'
                result = run_match(seed, agents, path, max_steps)['result']
                replay_match(path)
                report['runs'].append({'architecture': name, 'seed': seed, 'seat': seat,
                                       'trace': path.name, 'replay_verified': True, **result})
                (output/'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
                print(f'{name} seed={seed} seat={seat} rank={result["ranks"][seat]} score={result["scores"][seat]} rounds={result["rounds"]}', flush=True)
    report['summary'] = {}
    for name in architectures:
        rows = [r for r in report['runs'] if r['architecture'] == name]
        rounds = sum(r['rounds'] for r in rows)
        report['summary'][name] = {
            'matches': len(rows), 'rounds': rounds,
            'mean_rank': statistics.mean(r['ranks'][r['seat']] for r in rows),
            'mean_final_score': statistics.mean(r['scores'][r['seat']] for r in rows),
            'mean_point_change': statistics.mean(r['scores'][r['seat']]-25000 for r in rows),
            'first_rate': sum(r['ranks'][r['seat']] == 1 for r in rows)/len(rows),
            'last_rate': sum(r['ranks'][r['seat']] == 4 for r in rows)/len(rows),
            'win_rate_per_round': sum(r['wins'][r['seat']] for r in rows)/rounds,
            'deal_in_rate_per_round': sum(r['deal_in_rounds'][r['seat']] for r in rows)/rounds,
        }
    report['interpretation'] = ('Small descriptive benchmark. Same seed pairs opening walls; '
        'actions change subsequent trajectories. Seat rotations and repeated seeds are correlated. '
        'No claim of statistical superiority or strong-opponent playing strength.')
    (output/'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', nargs='+', type=int, default=[100, 101, 102])
    p.add_argument('--models', nargs='+', choices=['mlp', 'transformer'], default=['mlp', 'transformer'])
    p.add_argument('--checkpoint-seed', type=int, default=42)
    p.add_argument('--seats', nargs='+', type=int, choices=range(4), default=[0, 1, 2, 3])
    p.add_argument('--output', type=Path, default=ROOT/'match_results'/'comparison')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--max-steps', type=int, default=20000)
    args = p.parse_args()
    if args.threads < 1 or args.max_steps < 1:
        p.error('threads and max-steps must be positive')
    if any(len(values) != len(set(values)) for values in (args.seeds, args.models, args.seats)):
        p.error('Duplicate seeds/models/seats would inflate the reported sample size')
    import torch
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    report = evaluate(args.seeds, args.models, args.checkpoint_seed, args.seats, args.output, args.max_steps)
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
