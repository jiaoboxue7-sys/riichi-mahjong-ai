import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from defensive_policy import (DefensivePolicy, DefensiveAgent, INDEX, EXTRA,
    encode_defensive, ranking_pairs, ranking_loss, save_defensive)
from env_adapter import Candidate, DecisionView, ROOT, player_view, tenhou_rule
from full_policy import FullPolicyAgent, encode, collate
from tests.test_tenhou_imitation import synthetic_round
from tenhou_replay import prepare_round, replay_round
from train_defensive_policy import augment
from riichienv import RiichiEnv


def fixture(step):
    data=json.loads((ROOT/'tests/fixtures/seed60102_public_decisions.json').read_text())['cases'][str(step)]
    data['candidates']=tuple(Candidate(c['kind'],c['tile'],tuple(c['consume_tiles'])) for c in data['candidates'])
    data['melds']=tuple(tuple(tuple(m) for m in ms) for ms in data['melds'])
    return DecisionView(**data)


def candidate(x,v,q,drawn=False):
    return next(j for j,i in enumerate(x.indices) if v.candidates[i].kind=='discard'
        and v.candidates[i].tile//4==q
        and (not drawn or v.candidates[i].tile==v.drawn_tile))


class DefensiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_deal_in_fixture_encodes_actual_safe_alternative(self):
        v=fixture(528); x=encode_defensive(v)
        unsafe=candidate(x,v,23,True); safe=candidate(x,v,1)
        self.assertAlmostEqual(x.actions[unsafe,INDEX['shanten']]*6,4)
        self.assertAlmostEqual(x.actions[safe,INDEX['shanten']]*6,4)
        self.assertEqual(x.actions[safe,INDEX['safe_all_riichi']],1)
        self.assertEqual(x.actions[unsafe,INDEX['safe_all_riichi']],0)
        defense,_=ranking_pairs(*collate([x])[2:])
        self.assertTrue(bool(defense[0,safe,unsafe]))

    def test_wider_wait_fixture_must_not_ignore_existing_riichi_threat(self):
        v=fixture(433); x=encode_defensive(v)
        bad,good=candidate(x,v,11),candidate(x,v,12)
        self.assertEqual(round(x.actions[bad,INDEX['ron_ukeire']]*136),4)
        self.assertEqual(round(x.actions[good,INDEX['ron_ukeire']]*136),6)
        self.assertAlmostEqual(x.actions[bad,INDEX['min_ron_points']]*48000,2900,places=2)
        self.assertEqual(x.actions[bad,INDEX['min_ron_points']],x.actions[good,INDEX['min_ron_points']])
        self.assertEqual(x.actions[good,INDEX['furiten']],0)
        _,shape=ranking_pairs(*collate([x])[2:])
        self.assertTrue(v.riichi_declared[2])
        # A wider wait is not automatically better while pushing into riichi.
        self.assertFalse(bool(shape[0,good,bad]))

    def test_one_away_cannot_destroy_two_sided_shape_without_comparison(self):
        v=fixture(415); x=encode_defensive(v)
        bad,good=candidate(x,v,23),candidate(x,v,21)
        self.assertEqual(round(x.actions[bad,INDEX['ukeire']]*136),6)
        self.assertEqual(round(x.actions[good,INDEX['ukeire']]*136),11)
        _,shape=ranking_pairs(*collate([x])[2:])
        self.assertTrue(bool(shape[0,good,bad]))

    def test_all_shape_waits_are_furiten_when_one_wait_is_own_discard(self):
        v=fixture(433)
        rivers=[list(r) for r in v.discards]; rivers[0].append(4*10)
        v=dataclasses.replace(v,discards=rivers)
        x=encode_defensive(v); j=candidate(x,v,12)
        self.assertEqual(x.actions[j,INDEX['furiten']],1)
        self.assertEqual(x.actions[j,INDEX['ron_ukeire']],0)

    def test_open_dora_only_shape_is_not_counted_as_yaku_legal_wait(self):
        v=fixture(64)
        hand=list(v.hand); hand.remove(v.drawn_tile)
        draw=next(t for t in range(100,104) if t not in hand)  # 8s
        hand.append(draw)
        counts=tuple(sum(t//4==q for t in hand) for q in range(34))
        discard=next(t for t in hand if t//4==22)  # 5s
        v=dataclasses.replace(v,hand=tuple(hand),counts=counts,drawn_tile=draw,
                              candidates=(Candidate('discard',discard,()),))
        x=encode_defensive(v)
        self.assertEqual(x.actions[0,INDEX['shanten']],0)
        self.assertGreater(x.actions[0,INDEX['shape_waits']],0)
        self.assertEqual(x.actions[0,INDEX['ron_ukeire']],0)

    def test_padded_candidates_never_enter_ranking_gradients(self):
        x=encode_defensive(fixture(528)); y=encode_defensive(fixture(433))
        inputs=collate([x,y]); model=DefensivePolicy()
        logits,_=model(*inputs)
        self.assertTrue(torch.isneginf(logits[1,len(y.actions):]).all())
        pairs=ranking_pairs(inputs[2],inputs[3])
        loss=ranking_loss(logits,pairs[0])+ranking_loss(logits,pairs[1])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_no_opponent_hand_or_future_wall_dependence(self):
        info=prepare_round(synthetic_round())
        def get(wall):
            env=RiichiEnv(game_mode='4p-red-single',rule=tenhou_rule(),seed=0)
            obs=env.reset(wall=wall,scores=info['scores'],honba=0,kyotaku=0,round_wind=0,oya=0)
            return encode_defensive(player_view(obs[0]))
        wall=list(info['wall']); wall[4],wall[8]=wall[8],wall[4]; wall[60],wall[61]=wall[61],wall[60]
        a,b=get(info['wall']),get(wall)
        for name in ('tiles','global_state','actions'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))

    def test_augmentation_and_ranking_gradient_are_consistent(self):
        x=encode_defensive(fixture(528)); inputs=collate([x])
        first=augment(inputs,[1,2,0]); restored=augment(first,[2,0,1])
        for a,b in zip(inputs,restored):
            self.assertTrue(torch.equal(a,b))
        original=ranking_pairs(inputs[2],inputs[3]); changed=ranking_pairs(first[2],first[3])
        for a,b in zip(original,changed):
            self.assertTrue(torch.equal(a,b))
        model=DefensivePolicy(); logits,_=model(*inputs)
        loss=ranking_loss(logits,original[0]); loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_zero_residual_preserves_baseline_and_roundtrip(self):
        core=FullPolicyAgent(checkpoint=ROOT/'tenhou_imitation_results/best.pth').model
        model=DefensivePolicy(core).eval(); v=fixture(433)
        x=encode_defensive(v)
        self.assertTrue(torch.equal(core(*collate([encode(v)]))[0],model(*collate([x]))[0]))
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path=Path(directory)/'model.pth'; save_defensive(model,path)
            loaded=DefensiveAgent(checkpoint=path)
            self.assertTrue(torch.equal(model(*collate([x]))[0],loaded.model(*collate([x]))[0]))

    def test_parser_retains_labels_and_legal_candidate_prefix(self):
        a,y,k,audit=replay_round(synthetic_round())
        b,z,l,audit2=replay_round(synthetic_round(),sample_encoder=encode_defensive)
        # Single actor/explicit ron fixture avoids simultaneous ordering ambiguity.
        self.assertEqual(y,z); self.assertEqual(k,l); self.assertEqual(audit,audit2)
        for old,new in zip(a,b):
            np.testing.assert_array_equal(old.actions,new.actions[:,:85])
            self.assertEqual(new.actions.shape[1],85+EXTRA)


if __name__=='__main__':
    unittest.main()
