"""P0 replay diagnostics on the 768 previously audited games."""
import json
import torch
import evaluate_p0 as p
import diagnose_e45_bundle as d

ROOT = p.ROOT/'diagnostics/p0_e5_dynamic_prior_6144_v1'
OUT = p.ROOT/'diagnostics/p0_expanded_branches_v1'

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    models, manifest = p.prepare(False)
    saved = p.e.load(ROOT/'manifest.json')
    p.require(saved['models'] == manifest['models'] and saved['jobs'] == manifest['jobs'], 'P0 manifest mismatch')
    OUT.mkdir(exist_ok=True)
    for name, job in manifest['jobs'].items():
        folder = ROOT/name
        rows = [r for r in p.e.load(folder/'report.json')['games'] if r['decision_audit']]
        if len(rows) != 128:
            raise ValueError('Unexpected audited sample count')
        target = OUT/name
        target.mkdir(exist_ok=True)
        for i, row in enumerate(rows):
            dest = target/f'{row["seed"]}_{row["seat"]}.json'
            if not dest.exists():
                result = d.inspect_game(folder, row, models[job['candidate']], 1)
                p.e.atomic_json(dest, result)
            print(name, i+1, '/', len(rows), flush=True)
        games = [p.e.load(target/f'{r["seed"]}_{r["seat"]}.json') for r in rows]
        p.e.atomic_json(target/'summary.json', d.summarize(games))
    print('Expanded replay and branch analysis complete', flush=True)

if __name__ == '__main__':
    main()
