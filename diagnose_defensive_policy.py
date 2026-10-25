"""Run the four known public-only regression states, never used to fit/select."""
import json
from pathlib import Path

import torch

from defensive_policy import DefensiveAgent, encode_defensive, INDEX
from env_adapter import Candidate, DecisionView
from full_policy import FullPolicyAgent, collate
from riichienv.convert import tid_to_mjai


def main():
    torch.set_num_threads(2)
    fixture=json.loads(Path('tests/fixtures/seed60102_public_decisions.json').read_text())
    agents={'current':FullPolicyAgent(checkpoint='tenhou_imitation_results/best.pth'),
            'enhanced':DefensiveAgent(checkpoint='defensive_results/best.pth')}
    report={'source_log_sha256':fixture['source_log_sha256'],'cases':{}}
    for step,fields in fixture['cases'].items():
        fields={**fields,'candidates':tuple(Candidate(c['kind'],c['tile'],tuple(c['consume_tiles'])) for c in fields['candidates'])}
        view=DecisionView(**fields)
        x=encode_defensive(view)
        report['cases'][step]={'riichi_declared':view.riichi_declared}
        for name,agent in agents.items():
            chosen=agent.choose(view)
            # Feature merging is based on original action meaning.
            j=next(j for j,i in enumerate(x.indices) if i==chosen)
            action=view.candidates[chosen]
            report['cases'][step][name]=dict(kind=action.kind,
                tile=tid_to_mjai(action.tile) if action.tile is not None else None,
                features={n:float(x.actions[j,i]) for n,i in INDEX.items()})
    Path('defensive_results/regression_outcomes.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
