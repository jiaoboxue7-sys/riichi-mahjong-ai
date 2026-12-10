"""Evaluate a v7 agent (System-1 or MIBS) against three Mortal agents on shared walls."""
import argparse
import json
from pathlib import Path
import time
import torch

from env_adapter import ENGINE_VERSION, MatchAdapter, RULE_FLAGS
from evaluate_external_mortal import summarize
from mortal_bridge import MortalBridge
from play_match import match_result
from v7_agent import V7System1Agent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, default=16)
    p.add_argument('--seed-base', type=int, default=720000000)
    p.add_argument('--device', type=str, default=None)
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    agent = V7System1Agent(args.checkpoint, device=args.device)
    seeds = [args.seed_base + i * 104729 for i in range(args.seeds)]

    rows = []
    t0 = time.perf_counter()
    for seed in seeds:
        for seat in range(4):
            game = MatchAdapter(seed)
            mortal = {pid: MortalBridge(pid) for pid in range(4) if pid != seat}
            while not game.env.done():
                if game.steps >= 20000:
                    raise RuntimeError('Match exceeded step limit')
                views = game.views()
                choices = {
                    pid: (agent.choose(view, game.env.mjai_log)
                          if pid == seat
                          else mortal[pid].choose(view, game.env.mjai_log))
                    for pid, view in views.items()
                }
                game.step(choices)
            res = match_result(game)
            rows.append(dict(
                seed=seed, seat=seat, rank=res['ranks'][seat],
                score=res['scores'][seat], rounds=res['rounds'],
                wins=res['wins'][seat], deal_ins=res['deal_in_rounds'][seat],
            ))
            if len(rows) % 4 == 0:
                s = summarize(rows)
                dt = time.perf_counter() - t0
                print(
                    f"[{len(rows)}/{args.seeds*4} {dt:.1f}s] "
                    f"rank={s['mean_rank']:.3f} score={s['mean_score']:.0f} "
                    f"win={s['win_rate_per_round']:.1%} dealin={s['deal_in_rate_per_round']:.1%}",
                    flush=True,
                )

    summary = summarize(rows)
    report = {
        'checkpoint': str(args.checkpoint.resolve()),
        'engine': ENGINE_VERSION,
        'rules': RULE_FLAGS,
        'seeds': seeds,
        'summary': summary,
        'games': rows,
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print('FINAL:', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
