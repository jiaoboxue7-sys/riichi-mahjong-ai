"""Adapters for frozen external opponents used by the expanded training pool."""
import atexit
import json
from pathlib import Path
import subprocess

from env_adapter import ROOT
from match_agents import BaselineAgent
from mortal_bridge import redact
from riichienv.convert import tid_to_mjai
import torch


class PhoenixDiscard(BaselineAgent):
    def __init__(self):
        super().__init__()
        import h5py
        self.layers = []
        with h5py.File(ROOT / 'external_models/phoenix_discard/discard_model.h5') as f:
            for layer in json.loads(f.attrs['model_config'])['config']:
                cfg = layer['config']
                group = f['model_weights'][cfg['name']][cfg['name']]
                self.layers.append((torch.from_numpy(group['kernel:0'][:]),
                                    torch.from_numpy(group['bias:0'][:]), cfg['activation']))

    def choose_discard(self, view, indices):
        def tiles(values, size):
            values = [t // 4 + 1 for t in values]
            if len(values) > size:
                values = values[-size:]
            return values + [0] * (size - len(values))
        hand = sorted(view.hand)
        if view.drawn_tile in hand:
            hand.remove(view.drawn_tile)
            hand.append(view.drawn_tile)
        features = tiles(view.dora_indicators, 5) + [(view.player_id-view.oya)%4]
        features += list(view.riichi_declared) + tiles(hand, 14)
        for river in view.discards:
            features.extend(tiles(river, 29))
        for melds in view.melds:
            for pos in range(4):
                features.extend(tiles(melds[pos] if pos < len(melds) else [], 4))
        x = torch.tensor(features, dtype=torch.float32) / 34
        for kernel, bias, act in self.layers:
            x = x @ kernel + bias
            if act == 'relu':
                x = x.relu()
        return max(indices, key=lambda i: x[hand.index(view.candidates[i].tile)].item())


class NodeOpponent:
    def __init__(self, name):
        self.name = name
        self.proc = subprocess.Popen(['node', str(ROOT / 'external_opponents.js')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf8')
        atexit.register(self.proc.terminate)

    def reset(self):
        self.cursor = 0

    def choose(self, view, log):
        pid = view.player_id
        events = [redact(e, pid) for e in log[self.cursor:]
                  if e['type'] in ('start_game','start_kyoku','tsumo','dahai','chi','pon',
                    'ankan','daiminkan','kakan','dora','reach','reach_accepted')]
        if self.cursor == 0 and (not events or events[0]['type'] != 'start_game'):
            events.insert(0, dict(type='start_game', id=pid))
        self.cursor = len(log)
        actions = []
        for c in view.candidates:
            kind = dict(discard='dahai', riichi='reach', ron='hora', tsumo='hora',
                        **{'pass':'none'}).get(c.kind, c.kind)
            a = dict(type=kind, actor=pid, consumed=[tid_to_mjai(t) for t in c.consume_tiles])
            if c.tile is not None:
                a['pai'] = tid_to_mjai(c.tile)
            if kind in ('chi','pon','daiminkan'):
                a['target'] = next(e['actor'] for e in reversed(log) if e['type']=='dahai')
            actions.append(a)
        request = dict(name=self.name, id=pid, events=events, actions=actions)
        self.proc.stdin.write(json.dumps(request)+'\n')
        self.proc.stdin.flush()
        response = json.loads(self.proc.stdout.readline())
        if 'error' in response:
            raise RuntimeError(response['error'])
        i = response['index']
        if not 0 <= i < len(actions):
            raise RuntimeError(f'Unsupported {self.name} response {response}: {actions}')
        return i
