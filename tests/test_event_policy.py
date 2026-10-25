import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from env_adapter import Candidate,MatchAdapter,ROOT,player_view,public_history,digest
from defensive_policy import DefensiveAgent,encode_defensive
from event_policy import EventPolicy,EventAgent,sequence,inputs,save,EVENTS
from event_labels import oracle
from full_policy import encode,collate
from tests.fixture_tools import ron_fixture,rigged_env,find_action
from train_event_policy import augment,binary_metrics
from style_opponents import CautiousAgent,CallingAgent


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_public_whitelist_removes_private_draws_hands_ura_and_future_results(self):
        events=[dict(type='start_kyoku',kyoku=1,tehais=[[0]],dora_marker='1p',ura_markers=['2m']),
            dict(type='tsumo',actor=1,pai='5mr'),dict(type='dahai',actor=2,pai='3s',tsumogiri=True),
            dict(type='hora',actor=1,ura_markers=['3p'],deltas=[-8000,8000,0,0])]
        history=public_history(events)
        text=json.dumps(history)
        self.assertNotIn('5mr',text);self.assertNotIn('tehais',text);self.assertNotIn('ura',text);self.assertNotIn('hora',text)
        self.assertEqual(history[2][2],'3s')

    def test_current_round_only_and_sequence_order_matters(self):
        a=MatchAdapter(5);v=next(iter(a.views().values()))
        history=public_history([dict(type='start_kyoku',kyoku=1),dict(type='dahai',actor=0,pai='9m'),
            dict(type='start_kyoku',kyoku=2),dict(type='dahai',actor=1,pai='1s'),dict(type='dahai',actor=2,pai='2s')])
        self.assertFalse(any(e[2]=='9m' for e in history))
        x=dataclasses.replace(v,public_events=history);y=dataclasses.replace(x,public_events=history[:1]+tuple(reversed(history[1:])))
        tx,cx=sequence(x);ty,cy=sequence(y)
        self.assertFalse(np.array_equal(tx,ty));np.testing.assert_array_equal(cx,cy)
        model=EventPolicy();inp=inputs([(encode_defensive(x),tx,cx),(encode_defensive(y),ty,cy)])
        out=model.predict(*inp)
        self.assertFalse(torch.equal(out['rank_logits'][0],out['rank_logits'][1]))

    def test_hidden_counterfactual_changes_labels_but_not_actor_inputs(self):
        # Swap hidden opponents' hands while preserving the actor/public state.
        env,obs=ron_fixture(players=2);view=player_view(obs[0]);before=digest(env.mjai_log)
        x=encode(view);r,p,m,l=oracle(env,view,x)
        self.assertEqual(before,digest(env.mjai_log))
        j=next(j for j,i in enumerate(x.indices) if view.candidates[i].tile//4==27)
        self.assertEqual(r[j,:2].tolist(),[1,1]);self.assertGreater(p[j,0],0)
        changed=env.clone();hands=changed.hands;hands[1],hands[3]=hands[3],hands[1];changed.hands=hands
        alternate=player_view(changed.get_observation(0))
        # Native get_observation on a cloned GameState omits the returned
        # observation's event log. Explicitly hold public history fixed.
        alternate=dataclasses.replace(alternate,public_events=view.public_events,kyoku_number=view.kyoku_number)
        xx=encode_defensive(view);yy=encode_defensive(alternate)
        for name in ('tiles','global_state','actions'):np.testing.assert_array_equal(getattr(xx,name),getattr(yy,name))
        for a,b in zip(sequence(view),sequence(alternate)):np.testing.assert_array_equal(a,b)
        rr,_,_,_=oracle(changed,alternate,encode(alternate))
        self.assertEqual(rr[j,0],0);self.assertEqual(rr[j,2],1)

    def test_missed_ron_furiten_is_respected_by_oracle(self):
        env,obs=ron_fixture(players=2);flags=env.missed_agari_doujun;flags[1]=True;env.missed_agari_doujun=flags
        v=player_view(env.get_observation(0));x=encode(v);r,_,_,_=oracle(env,v,x)
        j=next(j for j,i in enumerate(x.indices) if v.candidates[i].tile//4==27)
        self.assertEqual(r[j,0],0);self.assertEqual(r[j,1],1)

    def test_non_discard_actions_have_no_oracle_risk_label(self):
        env,obs=ron_fixture(players=2)
        responses=env.step({0:find_action(obs[0],'discard',27)})
        v=player_view(responses[1]);r,p,m,l=oracle(env,v,encode(v))
        self.assertFalse(m.any());self.assertFalse(l.any())

    def test_public_draw_identity_cannot_leak_even_through_forged_history(self):
        v=next(iter(MatchAdapter(5).views().values()))
        a=dataclasses.replace(v,public_events=(('tsumo',1,'1m',False,-1,()),))
        b=dataclasses.replace(v,public_events=(('tsumo',1,'9p',False,-1,()),))
        for x,y in zip(sequence(a),sequence(b)):np.testing.assert_array_equal(x,y)

    def test_initial_actor_matches_current_and_checkpoint_roundtrip(self):
        v=next(iter(MatchAdapter(5).views().values()));x=encode_defensive(v);t,c=sequence(v)
        base=DefensiveAgent(checkpoint=ROOT/'defensive_results/best.pth').model
        model=EventPolicy(base).eval();inp=inputs([(x,t,c)])
        self.assertTrue(torch.equal(base(*inp[:4])[0],model.predict(*inp)['logits']))
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path=Path(folder)/'policy.pth';save(model,path);loaded=EventAgent(checkpoint=path)
            self.assertTrue(torch.equal(model.predict(*inp)['rank_logits'],loaded.model.predict(*inp)['rank_logits']))

    def test_all_auxiliary_heads_receive_finite_supervised_gradients(self):
        env,obs=ron_fixture(players=2);v=player_view(obs[0]);x=encode_defensive(v);t,c=sequence(v)
        risk,pay,rm,lm=oracle(env,v,x);model=EventPolicy();out=model.predict(*inputs([(x,t,c)]))
        loss=F.binary_cross_entropy_with_logits(out['risk_logits'][0][torch.tensor(rm)],torch.tensor(risk)[torch.tensor(rm)])
        loss+=F.mse_loss(out['loss_scaled'][0][torch.tensor(lm)],torch.tensor(pay)[torch.tensor(lm)])
        loss+=F.cross_entropy(out['rank_logits'],torch.tensor([0]));loss.backward()
        for module in (model.danger,model.loss,model.rank,model.history):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_suit_augmentation_roundtrip_and_history_tile_consistency(self):
        v=next(iter(MatchAdapter(5).views().values()));x=encode_defensive(v);t,c=sequence(v)
        original=inputs([(x,t,c)]);changed=augment(original,[1,2,0]);restored=augment(changed,[2,0,1])
        for a,b in zip(original,restored):self.assertTrue(torch.equal(a,b))

    def test_calibration_metrics_handle_ties_and_perfect_predictions(self):
        m=binary_metrics([0,1,0,1],[.1,.9,.1,.9],.5)
        self.assertAlmostEqual(m['auroc'],1);self.assertAlmostEqual(m['average_precision'],1)
        self.assertLess(m['brier'],m['constant_train_prior_brier'])

    def test_cautious_opponent_uses_public_genbutsu_on_known_weak_hand(self):
        from diagnose_event_policy import load_case
        v=load_case(528);index=CautiousAgent().choose(v)
        self.assertEqual(v.candidates[index].tile//4,1)

    def test_calling_and_cautious_styles_really_choose_different_actions(self):
        env,obs=rigged_env({1:'123m456p1155z78s9p'},draw='1z')
        response=env.step({0:find_action(obs[0],'discard',27)})
        v=player_view(response[1])
        self.assertEqual(v.candidates[CallingAgent().choose(v)].kind,'pon')
        self.assertEqual(v.candidates[CautiousAgent().choose(v)].kind,'pass')


if __name__=='__main__':unittest.main()
