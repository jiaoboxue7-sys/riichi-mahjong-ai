import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

from env_adapter import (Candidate, MatchAdapter, RED_TILES, ROOT, RULE_FLAGS,
                         digest, player_view, tenhou_rule, validate_state)
from match_agents import BaselineAgent, NeuralDiscardAgent
from play_match import replay_match, run_match
from riichienv import (Conditions, HandEvaluator, Meld, MeldType, calculate_score,
                       calculate_shanten, parse_hand)
from tests.fixture_tools import choose_responses, find_action, rigged_env, ron_fixture


def covers(*ids):
    def decorate(fn):
        fn.rule_cases = ids
        return fn
    return decorate


def hand_result(text, tile_type, *, conditions=None, dora=None, ura=None, melds=None):
    tiles, _ = parse_hand(text)
    winning = next(t for t in range(tile_type*4, tile_type*4+4) if t not in tiles)
    return HandEvaluator(tiles, melds or []).calc(
        winning, dora_indicators=dora or [], ura_indicators=ura or [],
        conditions=conditions or Conditions(player_wind=1, round_wind=0))


def finish_exhaustive(env, obs):
    """Actually play the whole hand: discard draws, pass calls/wins/riichi.

    The 13-tile starting hands remain unchanged, so end-of-hand tenpai has an
    independent expected answer. Do not trim env.wall: the backend also has a
    separate drawable-count field, which a raw wall setter does not update.
    """
    for _ in range(500):
        actions = {}
        for pid, observation in obs.items():
            legal=observation.legal_actions()
            action=next((a for a in legal if Candidate.from_action(a).kind=='discard' and a.tile==env.drawn_tile),None)
            if action is None:
                action=find_action(observation,'pass')
            actions[pid]=action
        obs=env.step(actions)
        validate_state(env)
        if any(event['type']=='end_kyoku' for event in env.mjai_log):
            return obs
    raise AssertionError('Controlled exhaustive-draw hand did not finish')


class RuleEnvironmentTests(unittest.TestCase):
    @covers('R01')
    def test_physical_deck_and_red_fives(self):
        e = MatchAdapter(42).env
        validate_state(e)
        self.assertEqual(set(t for h in e.hands for t in h) | set(e.wall), set(range(136)))
        self.assertEqual(len(RED_TILES), 3)
        bad = e.clone()
        hands = bad.hands
        hands[0][0] = hands[1][0]
        bad.hands = hands
        with self.assertRaises(AssertionError):
            validate_state(bad)

    def test_explicit_tenhou_preset_flags(self):
        r = tenhou_rule()
        for key, value in RULE_FLAGS.items():
            self.assertEqual(getattr(r, key), value, key)

    @covers('R02')
    def test_chi_only_from_previous_player(self):
        hands = {1: '45m147p258s12345z', 2: '45m147p258s12345z'}
        e, obs = rigged_env(hands, '3m')
        obs = e.step({0: find_action(obs[0], 'discard', 2)})
        self.assertTrue(any(Candidate.from_action(a).kind == 'chi' for a in obs[1].legal_actions()))
        self.assertFalse(any(Candidate.from_action(a).kind == 'chi' for a in e.get_observation(2).legal_actions()))

    @covers('R03', 'R11')
    def test_pon_beats_chi_and_called_discard_stays_in_history(self):
        e, obs = rigged_env({1: '45m147p258s12345z', 2: '33m147p258s12345z'}, '3m')
        obs = e.step({0: find_action(obs[0], 'discard', 2)})
        choices = choose_responses(obs)
        choices[1] = find_action(obs[1], 'chi')
        choices[2] = find_action(obs[2], 'pon')
        obs = e.step(choices)
        self.assertFalse(e.melds[1])
        self.assertEqual(e.melds[2][0].meld_type, MeldType.Pon)
        self.assertEqual(e.current_player, 2)
        self.assertIn(e.discards[0][-1], e.melds[2][0].tiles)
        validate_state(e)
        # R11 here verifies history retention; the combined furiten-after-call
        # scenario is still listed separately in the coverage report.

    @covers('R03')
    def test_ron_beats_pon(self):
        e, obs = rigged_env({1: '123m456p789s5551z', 2: '11z147m258p369s23z'}, '1z')
        obs = e.step({0: find_action(obs[0], 'discard', 27)})
        actions = choose_responses(obs)
        actions[1] = find_action(obs[1], 'ron')
        actions[2] = find_action(obs[2], 'pon')
        e.step(actions)
        self.assertTrue(e.done())
        self.assertFalse(e.melds[2])
        self.assertEqual([x['actor'] for x in e.mjai_log if x['type']=='hora'], [1])

    @covers('R04')
    def test_double_ron_deposit_and_honba_paid_once(self):
        e, obs = ron_fixture(2, honba=1, kyotaku=2, scores=[25000,24000,24000,25000])
        obs = e.step({0: find_action(obs[0], 'discard', 27)})
        e.step(choose_responses(obs, (1,2)))
        self.assertEqual(e.scores(), [19900,27900,27200,25000])
        self.assertEqual(e.riichi_sticks, 0)
        self.assertEqual(sum(x['type']=='hora' for x in e.mjai_log), 2)
        validate_state(e)

    @covers('R05')
    def test_triple_ron_is_abortive_draw(self):
        e, obs = ron_fixture(3)
        obs = e.step({0: find_action(obs[0], 'discard', 27)})
        e.step(choose_responses(obs, (1,2,3)))
        self.assertEqual(e.scores(), [25000]*4)
        self.assertFalse(any(x['type']=='hora' for x in e.mjai_log))
        self.assertIn('sanchaho', [x.get('reason') for x in e.mjai_log])

    @covers('R06')
    def test_no_yaku_even_with_dora(self):
        meld = Meld(MeldType.Chi, [0,4,8], True, 3)
        result = hand_result('456m789p23s11z', 21, melds=[meld], dora=[20])
        self.assertTrue(result.has_win_shape)
        self.assertFalse(result.is_win)

    @covers('R07')
    def test_open_tanyao(self):
        meld = Meld(MeldType.Chi, [4,8,12], True, 3)
        result = hand_result('345p456s67m22p', 7, melds=[meld])
        self.assertTrue(result.is_win)
        self.assertIn('断', ''.join(y.name for y in result.yaku_list()))

    @covers('R08', 'R23')
    def test_ankan_keeps_closed_status_and_kokushi_cannot_rob_it(self):
        e, obs = rigged_env({0: '111z123m456p789s2z', 1: '19m19p19s234567z2z'}, '1z')
        obs = e.step({0: find_action(obs[0], 'ankan', 27)})
        self.assertFalse(e.melds[0][0].opened)
        self.assertFalse(any(Candidate.from_action(a).kind=='ron' for a in e.get_observation(1).legal_actions()))
        meld = Meld(MeldType.Ankan, [108,109,110,111], False)
        result = hand_result('123m456p789s2z', 28, melds=[meld],
                             conditions=Conditions(tsumo=True, player_wind=0, round_wind=0))
        self.assertTrue(result.is_win)
        self.assertIn('門前清自摸和', [y.name for y in result.yaku_list()])
        validate_state(e)

    @covers('R09')
    def test_four_identical_tiles_do_not_make_two_chiitoi_pairs(self):
        tiles, _ = parse_hand('1111m22p44p66s113z')
        result = HandEvaluator(tiles).calc(117, conditions=Conditions(player_wind=1))
        self.assertFalse(result.is_win)

    @covers('R10')
    def test_discard_furiten_blocks_other_end_of_wait(self):
        for furiten in (False, True):
            e, obs = rigged_env({1: '123m555z789p23s11z', 2: '44s147m258p12345z'}, '4s')
            if furiten:
                wall = e.wall
                old = next(t for t in wall if t//4 == 18)  # Previously discarded 1s.
                wall.remove(old)
                e.wall = wall
                river=e.discards; river[1].append(old); e.discards=river
            obs = e.step({0: find_action(obs[0], 'discard', 21)})
            can_ron = 1 in obs and any(Candidate.from_action(a).kind=='ron' for a in obs[1].legal_actions())
            self.assertEqual(can_ron, not furiten)
            validate_state(e)

    @covers('R12')
    def test_riichi_missed_ron_survives_next_own_draw_discard(self):
        for reached in (False,True):
            e,obs=rigged_env({1:'123m555z789p23s11z'},'1s')
            if reached:
                flags=e.riichi_declared; flags[1]=True; e.riichi_declared=flags
                stages=e.riichi_stage; stages[1]=True; e.riichi_stage=stages
                e.set_state(scores=[25000,24000,25000,25000],riichi_sticks=1)
            # Make P1's next draw a non-wait. Reorder only; conserve all tiles.
            wall=e.wall
            junk=next(i for i,t in enumerate(wall[14:]) if t//4 not in (18,21))+14
            wall[junk],wall[-1]=wall[-1],wall[junk]; e.wall=wall
            obs=e.step({0:find_action(obs[0],'discard',18)})
            self.assertIsNotNone(find_action(obs[1],'ron'))
            obs=e.step(choose_responses(obs))  # P1 deliberately declines Ron.
            self.assertIn(1,obs)
            drawn=e.drawn_tile
            # After P1 has completed a normal draw/discard, P2 discards 4s.
            wall=e.wall
            at=next(i for i,t in enumerate(wall[14:]) if t//4==21)+14
            wall[at],wall[-1]=wall[-1],wall[at]; e.wall=wall
            action=next(a for a in obs[1].legal_actions() if Candidate.from_action(a).kind=='discard' and a.tile==drawn)
            obs=e.step({1:action})
            while 2 not in obs or not any(Candidate.from_action(a).kind=='discard' for a in obs[2].legal_actions()):
                obs=e.step(choose_responses(obs))
            obs=e.step({2:find_action(obs[2],'discard',21)})
            can_ron=1 in obs and any(Candidate.from_action(a).kind=='ron' for a in obs[1].legal_actions())
            self.assertEqual(can_ron,not reached)
            validate_state(e)

    @covers('R13')
    def test_riichi_1000_points_and_zero_not_bust(self):
        for score, allowed in [(1000,True),(900,False)]:
            e, obs = rigged_env({0:'123456m789p23s11z'}, '4z', scores=[score,34000-score,33000,33000], mode='4p-red-half')
            can_reach = any(Candidate.from_action(a).kind=='riichi' for a in obs[0].legal_actions())
            self.assertEqual(can_reach, allowed)
            if allowed:
                obs = e.step({0: find_action(obs[0], 'riichi')})
                obs = e.step({0: find_action(obs[0], 'discard',30)})
                if not e.riichi_declared[0]:
                    obs = e.step(choose_responses(obs))
                self.assertEqual(e.scores()[0], 0)
                self.assertEqual(e.riichi_sticks, 1)
                self.assertFalse(e.done())
                validate_state(e)

    @covers('R14')
    def test_riichi_declaration_ron_does_not_pay_new_deposit(self):
        e, obs = rigged_env({0:'123456m789p23s55p',1:'456m123p789s5551z'}, '1z')
        obs = e.step({0: find_action(obs[0], 'riichi')})
        obs = e.step({0: find_action(obs[0], 'discard',27)})
        e.step(choose_responses(obs, (1,)))
        self.assertFalse(any(x['type']=='reach_accepted' for x in e.mjai_log))
        self.assertEqual(e.riichi_sticks,0)
        self.assertEqual(sum(e.scores()),100000)

    @covers('R15', 'R16')
    def test_red_and_dora_stack_ura_requires_riichi(self):
        hand='123m406p789s555z1m'
        base=hand_result(hand,0)
        dora=hand_result(hand,0,dora=[48])  # 4p -> 5p.
        self.assertEqual(dora.han,base.han+1)
        self.assertIn('赤', ''.join(y.name for y in base.yaku_list()))
        # The standalone calculator accepts caller-supplied ura even without
        # riichi. Test the real environment's gating, not that low-level API.
        e,obs=rigged_env({0:hand},'1m')
        e.is_first_turn=False
        e.step({0:find_action(e.get_observation(0),'tsumo')})
        hora=next(x for x in e.mjai_log if x['type']=='hora')
        self.assertEqual(hora['ura_markers'],[])
        self.assertFalse(any('裏' in y.name for y in e.win_results[0].yaku_list()))

    @covers('R17')
    def test_pinfu_tsumo_20_fu_and_payments(self):
        r=hand_result('123456m789p23s55p',21,conditions=Conditions(tsumo=True,player_wind=1,round_wind=0))
        self.assertEqual((r.han,r.fu,r.tsumo_agari_ko,r.tsumo_agari_oya),(2,20,400,700))

    @covers('R18')
    def test_double_wind_pair_4_fu(self):
        melds=[Meld(MeldType.Pon,[40,41,42],True,1),Meld(MeldType.Pon,[124,125,126],True,2)]
        a=hand_result('123m46s11z',22,melds=melds,conditions=Conditions(player_wind=0,round_wind=0))
        b=hand_result('123m46s11z',22,melds=melds,conditions=Conditions(player_wind=1,round_wind=0))
        self.assertTrue(a.is_win and b.is_win)
        self.assertEqual((a.fu,b.fu),(40,30))

    @covers('R19')
    def test_chiitoi_tsumo_stays_25_fu(self):
        r=hand_result('1122m3344p55s116z',32,conditions=Conditions(tsumo=True,player_wind=1))
        self.assertEqual(r.fu,25)

    @covers('R20')
    def test_no_kiriage_mangan(self):
        self.assertEqual(calculate_score(3,60,False,False,0).pay_ron,7700)
        self.assertEqual(calculate_score(4,30,True,False,0).pay_ron,11600)

    @covers('R21', 'R22')
    def test_single_pattern_yakuman_and_independent_stacking(self):
        # Standalone HandEvaluator uses its own default pattern rules. The
        # environment applies GameRule.default_tenhou(), which is what matters.
        a,obs=rigged_env({0:'111m222p333s1115z'},'5z')
        a.is_first_turn=False  # Do not add the independent Tenhou heavenly yaku.
        a.step({0:find_action(a.get_observation(0),'tsumo')})
        self.assertEqual(a.scores()[0]-25000,48000)  # Dealer single yakuman.
        b,obs=rigged_env({0:'5556667771112z'},'2z')
        b.is_first_turn=False
        hands=b.hands
        white=[t for t in hands[0] if t//4==31]
        hands[0]=[t for t in hands[0] if t not in white]
        b.hands=hands
        melds=b.melds; melds[0]=[Meld(MeldType.Pon,white,True,1)]; b.melds=melds
        # Open white removes Suuankou; only Daisangen and Tsuuiisou remain.
        b.step({0:find_action(b.get_observation(0),'tsumo')})
        self.assertEqual(b.scores()[0]-25000,96000)

    @covers('R25')
    def test_nine_types_not_nine_tiles(self):
        for hand, draw, expected in [('11119999m11155z','5z',False),('19m19p19s1234567z','1m',True)]:
            e,obs=rigged_env({0:hand},draw)
            has_abort=any(Candidate.from_action(a).kind=='kyushu_kyuhai' for a in obs[0].legal_actions())
            self.assertEqual(has_abort,expected)
            if expected:
                e.step({0:find_action(obs[0],'kyushu_kyuhai')})
                self.assertEqual(e.scores(),[25000]*4)
                self.assertTrue(any(x['type']=='ryukyoku' for x in e.mjai_log))

    @covers('R24', 'R26', 'R27')
    def test_exhaustive_draw_one_tenpai_and_dealer_repeat(self):
        e,obs=rigged_env({0:'123456m789p23s11z'},'4z',mode='4p-red-half')
        self.assertTrue(all(calculate_shanten(e.hands[p])>0 for p in (1,2,3)))
        finish_exhaustive(e,obs)
        draw=next(x for x in e.mjai_log if x['type']=='ryukyoku')
        self.assertEqual(draw['deltas'],[3000,-1000,-1000,-1000])
        starts=[x for x in e.mjai_log if x['type']=='start_kyoku']
        self.assertGreaterEqual(len(starts),2)
        self.assertEqual((starts[-1]['oya'],starts[-1]['honba']),(0,1))

    @covers('R29')
    def test_south_four_no_target_score_extends_to_west(self):
        e,obs=rigged_env(draw='4z',mode='4p-red-half',oya=3,round_wind=1)
        initial=[h[:-1] if p==3 else h for p,h in enumerate(e.hands)]
        self.assertTrue(all(calculate_shanten(h)>0 for h in initial))
        finish_exhaustive(e,obs)
        self.assertFalse(e.done())
        start=[x for x in e.mjai_log if x['type']=='start_kyoku'][-1]
        self.assertEqual((start['bakaze'],start['kyoku'],start['oya']),('W',1,0))

    @covers('R30')
    def test_equal_points_use_initial_seat_order(self):
        e,_=rigged_env(oya=3)
        self.assertEqual(e.ranks(),[1,2,3,4])

    @covers('R31')
    def test_terminal_points_keep_hundred_point_remainder(self):
        expected=[40100,30000,20000,9900]
        e,obs=rigged_env(draw='4z',mode='4p-red-half',oya=3,round_wind=1,scores=expected)
        self.assertTrue(all(calculate_shanten(h[:-1] if p==3 else h)>0 for p,h in enumerate(e.hands)))
        finish_exhaustive(e,obs)
        self.assertTrue(e.done())
        self.assertEqual(e.scores(),expected)

    @covers('R28')
    def test_negative_score_busts_but_zero_does_not(self):
        for points,done in [(0,False),(-100,True)]:
            e,obs=rigged_env(draw='4z',mode='4p-red-half',scores=[points,34000-points,33000,33000])
            initial=[h[:-1] if p==0 else h for p,h in enumerate(e.hands)]
            self.assertTrue(all(calculate_shanten(h)>0 for h in initial))
            finish_exhaustive(e,obs)
            self.assertEqual(e.done(),done)


class FullMatchTests(unittest.TestCase):
    def test_illegal_batch_is_rejected_without_mutating_state(self):
        a=MatchAdapter(42)
        before=a.fingerprint()
        for bad in [{},{0:-1},{0:999},{0:True},{0:0,1:0}]:
            with self.assertRaises(ValueError): a.step(bad)
            self.assertEqual(a.fingerprint(),before)

    @covers('R32')
    def test_agent_view_has_no_opponent_hand_or_future_wall(self):
        a=MatchAdapter(42)
        view=a.views()[0]
        keys={f.name for f in dataclasses.fields(view)}
        self.assertNotIn('wall',keys)
        self.assertNotIn('hands',keys)
        self.assertNotIn('ura_indicators',keys)
        self.assertEqual(view.hand,tuple(a.env.hands[0]))
        obs=a.observations[0]
        for raw in obs.events:
            event=json.loads(raw) if isinstance(raw,str) else raw
            if event['type']=='start_kyoku':
                self.assertTrue(all(set(event['tehais'][p])=={'?'} for p in (1,2,3)))

    def test_complete_hanchan_and_exact_replay(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path=Path(temp)/'match.json'
            record=run_match(42,output=path)
            result=record['result']
            self.assertTrue(record['completed'])
            self.assertGreater(result['rounds'],1)
            self.assertGreater(result['event_counts'].get('hora',0),0)
            self.assertGreater(result['event_counts'].get('reach_accepted',0),0)
            self.assertEqual(result,replay_match(path))
            data=json.loads(path.read_text()); data['result']['scores'][0]+=100
            path.write_text(json.dumps(data))
            with self.assertRaises(AssertionError): replay_match(path)

    def test_random_full_matches_cover_calls_and_conserve_every_step(self):
        counts={}
        for seed in (42,43,44,45):
            agents={p:BaselineAgent('random',seed*4+p) for p in range(4)}
            result=run_match(seed,agents)['result']
            for k,v in result['event_counts'].items(): counts[k]=counts.get(k,0)+v
        self.assertGreater(counts.get('chi',0),0)
        self.assertGreater(counts.get('pon',0),0)
        self.assertGreater(counts.get('dora',0),0)

    def test_step_limit_is_failure_not_partial_success(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path=Path(temp)/'interrupted.json'
            with self.assertRaises(RuntimeError): run_match(42,output=path,max_steps=1)
            record=json.loads(path.read_text())
            self.assertFalse(record['completed'])
            self.assertIn('error',record)
            with self.assertRaises(ValueError): replay_match(path)

    def test_checkpoint_agents_only_choose_legal_discards(self):
        import torch
        torch.set_num_threads(2)
        for arch in ('mlp','transformer'):
            agent=NeuralDiscardAgent(arch,ROOT/'transformer_results'/f'{arch}_seed42.pth')
            adapter=MatchAdapter(42)
            view=adapter.views()[0]
            i=agent.choose(view)
            self.assertIn(view.candidates[i].kind,('discard','riichi','tsumo'))
            # Force a single legal discard, even if other held types score higher.
            chosen=next(c for c in view.candidates if c.kind=='discard')
            limited=dataclasses.replace(view,candidates=(chosen,))
            self.assertEqual(agent.choose(limited),0)


if __name__=='__main__':
    unittest.main()
