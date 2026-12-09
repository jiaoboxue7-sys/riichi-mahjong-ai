"""P0 South-round flip rates, stratified four-seat wall bootstrap."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / 'diagnostics'
SOURCE = ROOT / 'p0_e5_dynamic_prior_6144_v1'


def analyze(code):
    rng = np.random.default_rng(20261207)
    totals = np.zeros((20001, 3, 2), dtype=np.int64)
    for repeat in range(1, 4):
        games = json.loads((SOURCE/f'{code}_r{repeat}'/'report.json').read_bytes())['games']
        tables = defaultdict(lambda: defaultdict(dict))
        for game in games:
            audit = game['decision_audit']
            if audit:
                seats = tables[game['table']][game['seed']]
                if game['seat'] in seats:
                    raise ValueError('Duplicate seat')
                seats[game['seat']] = [[audit.get(tag, {}).get(k, 0) for k in ('changed','states')]
                                       for tag in ('all','south_leading','south_chasing')]
        if len(tables) != 4:
            raise ValueError('Missing table')
        for walls in tables.values():
            if len(walls) != 8 or any(set(s) != set(range(4)) for s in walls.values()):
                raise ValueError('Incomplete wall blocks')
            blocks = np.array([list(s.values()) for s in walls.values()]).sum(axis=1)
            totals[0] += blocks.sum(axis=0)
            totals[1:] += blocks[rng.integers(8, size=(20000,8))].sum(axis=1)
    rates = totals[:,:,0] / totals[:,:,1]
    delta = rates[:,2] - rates[:,1]
    return dict(counts=totals[0].tolist(), rates=rates[0].tolist(), chasing_minus_leading=delta[0],
                ci95=np.quantile(delta[1:],[.025,.975]).tolist())


if __name__ == '__main__':
    report = {'order':['all','south_leading','south_chasing'], 'counts_order':['flips','states'],
              'beta2':analyze('A'), 'beta1':analyze('B')}
    print(report)
    out = ROOT/'p0_margins_v1'
    out.mkdir(exist_ok=True)
    (out/'south.json').write_text(json.dumps(report,indent=2),encoding='utf8')
