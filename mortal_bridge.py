"""Experimental MJAI bridge. Never sends hidden opponent hands or future draws."""
from collections import Counter
import json
from pathlib import Path
import sys

from riichienv.convert import tid_to_mjai

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'external_models' / 'mortal'))
import bot as mortal_bot


def redact(event, player):
    event = dict(event)
    kind = event['type']
    if kind == 'start_game':
        return {'type': kind, 'id': player, 'names': ['0', '1', '2', '3']}
    if kind == 'start_kyoku':
        event['tehais'] = [hand if i == player else ['?'] * len(hand)
                           for i, hand in enumerate(event['tehais'])]
    if kind == 'tsumo' and event.get('actor') != player:
        event['pai'] = '?'
    if kind == 'hora':
        # Results are public, but concealed hands and ura are unnecessary for later play.
        event.pop('ura_markers', None)
    return event


def select_action(response, view):
    kind = response.get('type')
    mapping = {'dahai': 'discard', 'reach': 'riichi', 'hora': 'tsumo' if response.get('target') == view.player_id else 'ron',
               'none': 'pass', 'ryukyoku': 'kyushu_kyuhai'}
    kind = mapping.get(kind, kind)
    matches = [(i, c) for i, c in enumerate(view.candidates) if c.kind == kind]
    if response.get('pai') is not None and kind in ('discard', 'chi', 'pon', 'daiminkan', 'kakan', 'ankan'):
        matches = [(i, c) for i, c in matches if c.tile is not None and tid_to_mjai(c.tile) == response['pai']]
    if 'consumed' in response and kind in ('chi', 'pon', 'daiminkan', 'ankan', 'kakan'):
        wanted = Counter(response['consumed'])
        matches = [(i, c) for i, c in matches if Counter(tid_to_mjai(t) for t in c.consume_tiles) == wanted]
    if not matches:
        raise RuntimeError(f'Mortal action does not match legal candidates: {response}; {view.candidates}')
    return matches[0][0]


class MortalBridge:
    def __init__(self, player):
        self.player = player
        self.bot = mortal_bot.Bot()
        self.cursor = 0
        if mortal_bot.model.ot_settings.get('online'):
            raise RuntimeError('Online Mortal inference is forbidden in this benchmark')

    def choose(self, view, events):
        if view.player_id != self.player or self.cursor > len(events):
            raise ValueError('Mortal game or player mismatch')
        pending = [redact(e, self.player) for e in events[self.cursor:]]
        self.cursor = len(events)
        if not pending:
            raise RuntimeError('No new event for Mortal decision')
        response = json.loads(self.bot.react(json.dumps(pending)))
        return select_action(response, view)
