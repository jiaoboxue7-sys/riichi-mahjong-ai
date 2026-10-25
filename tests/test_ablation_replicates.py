import json
from pathlib import Path
import unittest

import torch

from ablation_policy import AblationAgent, tensor_hash
from defensive_policy import DefensiveAgent, encode_defensive, INDEX
from diagnose_event_policy import load_case


ROOTS=[Path('ablation_results'),Path('ablation_rank_seed20261024'),Path('ablation_rank_seed20261025')]


@unittest.skipUnless(all((r/'training_report.json').exists() for r in ROOTS),'Replicate training not complete')
class RankReplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_three_distinct_training_seeds_same_data_and_paired_exposure(self):
        reports=[json.loads((r/'training_report.json').read_text(encoding='utf-8')) for r in ROOTS]
        self.assertEqual({r['config']['seed'] for r in reports},{20261023,20261024,20261025})
        self.assertEqual(len({r['config']['dataset_sha256'] for r in reports}),1)
        self.assertEqual(len({r['config']['baseline_sha256'] for r in reports}),1)
        for r in reports:
            self.assertEqual(r['config']['epochs'],12)
            self.assertEqual(r['changes']['B']['shared_batch_digest'],r['changes']['R']['shared_batch_digest'])
            self.assertEqual(r['changes']['B']['steps'],r['changes']['R']['steps'])
            self.assertFalse(r['config']['calibration']);self.assertFalse(r['config']['reinforcement_learning'])

    def test_reloaded_replica_weights_preserve_base_and_rank_input_intervention(self):
        base=tensor_hash(DefensiveAgent(checkpoint='defensive_results/best.pth').model.state_dict())
        for root in ROOTS:
            for name in ('B','R'):
                agent=AblationAgent(checkpoint=root/name/'last.pth')
                self.assertEqual(tensor_hash(agent.model.base.state_dict()),base)
                self.assertFalse(agent.model.spec['rank_input'])
                self.assertEqual(agent.model.spec['rank'],name=='R')

    def test_replicates_preserve_known_genbutsu_defense(self):
        view=load_case(528);x=encode_defensive(view)
        for root in ROOTS:
            for name in ('B','R'):
                agent=AblationAgent(checkpoint=root/name/'last.pth')
                j=x.indices.index(agent.choose(view))
                self.assertTrue(x.actions[j,INDEX['safe_all_riichi']],str(root/name))


if __name__=='__main__':unittest.main()
