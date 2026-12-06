"""Random four-seat wall-block sampling for the frozen E5 diagnostics."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
import diagnose_e45_bundle as diagnostic
import e45_followup as follow


def sample(rows, blocks_per_table, rng, excluded):
    groups = defaultdict(dict)
    for row in rows:
        if row['trace'] not in excluded:
            key = (row['table'], row['seed'])
            if row['seat'] in groups[key]:
                raise ValueError('Duplicate seat')
            groups[key][row['seat']] = row
    by_table = defaultdict(list)
    for (table, seed), seats in groups.items():
        if set(seats) == set(range(4)):
            by_table[table].append((seed, seats))
    if len(by_table) != 4 or any(len(v) < blocks_per_table for v in by_table.values()):
        raise ValueError('Insufficient complete blocks in one or more tables')
    output = []
    for table in sorted(by_table):
        for _, seats in rng.sample(sorted(by_table[table]), blocks_per_table):
            output.extend(seats[i] for i in range(4))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--blocks-per-table', type=int, default=16)
    p.add_argument('--seed', type=int, default=20261206)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.blocks_per_table < 1:
        p.error('blocks-per-table must be positive')
    old = diagnostic.ROOT/'diagnostics/e45_diagnostic_expanded_20261206_v1/report.json'
    prior = json.loads(old.read_bytes())
    confirm = follow.e.load(diagnostic.SOURCE/'manifest.json')
    models, _, manifest = follow.verified_models()
    if confirm['models'] != manifest['models'] or follow.e.load(diagnostic.SOURCE/'progress.json')['state'] != 'completed':
        raise ValueError('Model manifest or completion mismatch')
    torch.set_num_threads(1)
    rng = random.Random(a.seed)
    selected = {}
    for name, job in confirm['jobs'].items():
        excluded = {g['trace'] for g in prior['jobs'][name]['games']}
        rows = follow.e.load(diagnostic.SOURCE/name/'report.json')['games']
        selected[name] = sample(rows, a.blocks_per_table, rng, excluded)
    a.out.mkdir(parents=True, exist_ok=False)
    result = {'config': {'blocks_per_table': a.blocks_per_table, 'seed': a.seed},
              'source_sha256': follow.e.sha(diagnostic.SOURCE/'manifest.json'),
              'excluded_report_sha256': follow.e.sha(old), 'script_sha256': follow.e.sha(__file__),
              'diagnostic_sha256': follow.e.sha(diagnostic.__file__),
              'selection': {k: [x['trace'] for x in v] for k,v in selected.items()}, 'jobs': {}}
    follow.e.atomic_json(a.out/'manifest.json', result)
    for name, job in confirm['jobs'].items():
        games = []
        for row in selected[name]:
            games.append(diagnostic.inspect_game(diagnostic.SOURCE/name, row, models[job['candidate']], 0))
            print(name, len(games), '/', len(selected[name]), flush=True)
        result['jobs'][name] = {'summary': diagnostic.summarize(games), 'games': games}
        follow.e.atomic_json(a.out/'report.partial.json', result)
    follow.e.atomic_json(a.out/'report.json', result)


if __name__ == '__main__':
    main()
