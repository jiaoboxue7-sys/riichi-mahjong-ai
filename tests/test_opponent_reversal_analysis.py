import copy
import unittest

from analyze_v5_opponent_reversal import parse_trace,paired


def fixture(events,score=30000,wins=1,rounds=1):
    return dict(seed=1,completed=True,result=dict(completed=True,rounds=rounds,
        ranks=[1,2,3,4],scores=[score,25000,25000,20000],wins=[wins,0,0,0],deal_in_rounds=[0]*4),
        mjai_events=events)


def start(scores=None):
    return dict(type='start_kyoku',scores=scores or [25000]*4,bakaze='E',kyoku=1,honba=0,oya=0)


class EventLedgerTests(unittest.TestCase):
    def test_normal_win_and_smallest_complete_match(self):
        record=fixture([start(),dict(type='hora',actor=0,target=1,deltas=[5000,-5000,0,0])])
        row,cases=parse_trace(record,0)
        self.assertEqual(row['win_receipts'],5000)
        self.assertEqual(row['closed_other_win_receipts'],5000)
        self.assertEqual(row['wins'],1)
        self.assertEqual(cases,[])

    def test_draw_delta_including_riichi_stake_is_not_double_counted(self):
        record=fixture([start(),dict(type='reach_accepted',actor=0),
            dict(type='ryukyoku',deltas=[-1000,0,0,0])],score=24000,wins=0)
        row,_=parse_trace(record,0)
        self.assertEqual(row['riichi_stakes'],-1000)
        self.assertEqual(row['draw_delta'],0)
        self.assertEqual(row['draw_log_correction'],1000)

    def test_invalid_incomplete_or_inconsistent_trace(self):
        record=fixture([start(),dict(type='hora',actor=0,target=1,deltas=[5000,-5000,0,0])])
        invalid=copy.deepcopy(record);invalid['completed']=False
        with self.assertRaises(ValueError):parse_trace(invalid,0)
        invalid=copy.deepcopy(record);invalid['result']['wins'][0]=0
        with self.assertRaises(ValueError):parse_trace(invalid,0)
        with self.assertRaises(ValueError):paired([],[],[1,2])


if __name__=='__main__':unittest.main()
