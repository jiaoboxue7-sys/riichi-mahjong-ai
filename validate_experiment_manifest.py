"""Preflight a new manifest and reject repeated, close or unbalanced seeds."""
import argparse
from pathlib import Path
import re

from danger_calibration import sha
from strategy_followup_training import read,validate


def check(root):
    p=validate(root)
    if any('FILL_' in str(v) for v in p.values()):raise ValueError('Unfilled preregistration placeholders')
    if not p['code_sha256']:raise ValueError('Scientific source hashes required')
    assert p['training_seeds'] and p['epochs']==12,'v1 uses nonempty training seeds and fixed12 epochs'
    assert set(p['expected_initial_parameter_hashes'])=={str(s) for s in p['training_seeds']}
    assert len(set(p['training_seeds']))==len(p['training_seeds'])
    used=set()
    for path in Path('.').rglob('seed*_seat*.json'):
        if path.resolve().is_relative_to(root.resolve()):continue
        match=re.match(r'seed(\d+)_seat',path.name)
        if match:used.add(int(match[1]))
    for path in Path('.').rglob('*preregistration.json'):
        if path.resolve().is_relative_to(root.resolve()):continue
        d=read(path)
        for key in ('evaluation_seeds','independent_seeds','fresh_seeds','seeds'):
            used.update(s for s in d.get(key,[]) if isinstance(s,int))
    cohort_seeds=set();counts={}
    for path in root.glob('*/preregistration.json'):
        c=read(path);seeds=c['evaluation_seeds']
        assert c.get('include_defensive',True),'v1 expects one shared defensive reference'
        assert len(set(c['training_seeds']))==len(c['training_seeds']) and set(c['training_seeds'])<=set(p['training_seeds'])
        assert len(set(c['groups']))==len(c['groups']) and len(set(c['styles']))==len(c['styles'])
        assert c['groups'] and set(c['groups'])<={'F0G0','F1G0','F0G1','F1G1'}
        assert c['styles'] and set(c['styles'])<={'speed','cautious','calling','frozen_neural'}
        for primary in c['primary']:
            assert primary['scope'] in [*c['styles'],'combined'] and 0<primary['confidence']<1
            assert primary['a'] in c['groups'] and primary['b'] in [*c['groups'],'defensive']
            if primary['b']!='defensive':
                assert c['groups'].index(primary['a'])>c['groups'].index(primary['b']),'v1 contrasts later treatment minus earlier control'
        assert c['parent_preregistration_sha256']==sha(root/'preregistration.json')
        if not seeds or len(set(seeds))!=len(seeds):raise ValueError('Unique nonempty evaluation seeds required')
        if min((b-a for a,b in zip(sorted(seeds),sorted(seeds)[1:])),default=100000)<100000:raise ValueError('Seed spacing too small')
        if used&set(seeds):raise ValueError('Previously used evaluation seed')
        if cohort_seeds&set(seeds):raise ValueError('Fresh cohorts overlap')
        cohort_seeds.update(seeds)
        expected={f'{s}_{g}' for s in c['training_seeds'] for g in c['groups']}
        assert set(c['models'])==expected and sorted(c['seats'])==[0,1,2,3]
        count=(len(expected)+1)*len(seeds)*4*len(c['styles'])
        assert c['expected_games']==count;counts[c['cohort']]=count
        for key,spec in c['models'].items():
            assert spec['training_seed'] in c['training_seeds'] and spec['group'] in c['groups']
    return counts


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--directory',type=Path,required=True)
    a=ap.parse_args();print(check(a.directory))
