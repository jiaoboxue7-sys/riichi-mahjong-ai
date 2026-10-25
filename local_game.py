"""Local browser table. Run: python local_game.py (no web dependencies)."""
import argparse
import copy
import json
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from env_adapter import MatchAdapter, RED_TILES
from match_agents import BaselineAgent
from win_details import capture_win, attach_win_details
from local_models import model_catalog, load_agent

ROOT = Path(__file__).resolve().parent
LABELS = dict(discard='打', chi='吃', pon='碰', daiminkan='大明杠', ankan='暗杠',
              kakan='加杠', riichi='立直', ron='荣和', tsumo='自摸',
              **{'pass': '跳过'}, kyushu_kyuhai='九种九牌', kita='拔北')


def tile_name(tile):
    if tile is None:
        return ''
    kind = tile // 4
    if kind == 18:
        return '幺鸡'
    if kind >= 27:
        return ['东', '南', '西', '北', '白', '发', '中'][kind - 27]
    return ('赤' if tile in RED_TILES else '') + str(kind % 9 + 1) + '万筒索'[kind // 9]


class LocalGame:
    def __init__(self):
        self.adapter = None
        self.revision = 0
        self.history = []
        self.pending = None
        self.frozen = None

    def start(self, mode='human', policy='defensive', seed=42, seat=0, checkpoint=None):
        if mode not in ('human', 'watch') or policy not in ('defensive', 'baseline'):
            raise ValueError('未知模式或 AI')
        if type(seat) is not int or seat not in range(4):
            raise ValueError('座位应为 0–3')
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError('种子应为 0–2147483647')
        model_info = None
        if policy != 'baseline':
            checkpoint = checkpoint or 'defensive_results/best.pth'
            model_info = next((m for m in model_catalog(ROOT)['models'] if m['id'] == checkpoint), None)
            if model_info is None:
                raise ValueError('模型存档不存在或不支持，请刷新模型列表')
            # Reload on every new match so overwritten last.pth never stays cached.
            agent = load_agent(ROOT, model_info)
        else:
            agent = BaselineAgent()
        adapter = MatchAdapter(seed)
        self.agent, self.model_info = agent, model_info
        self.adapter, self.mode, self.seat = adapter, mode, seat
        self.seed, self.policy = seed, policy
        self.history, self.pending, self.frozen = [], None, None
        self.revision += 1
        return self.state()

    def advance(self, revision, action=None):
        if self.adapter is None:
            raise ValueError('请先开始对局')
        if type(revision) is not int or revision != self.revision:
            raise ValueError('牌桌已更新，请刷新后操作')
        if self.pending is not None:
            raise ValueError('请先确认本局结算')
        if self.adapter.env.done():
            return self.state()
        views = self.adapter.views()
        human_turn = self.mode == 'human' and self.seat in views
        if human_turn:
            if action is None:
                return self.state()
            if type(action) is not int or not 0 <= action < len(views[self.seat].candidates):
                raise ValueError('无效动作')
        elif action is not None:
            raise ValueError('当前不是你的操作时机')
        choices = {pid: action if human_turn and pid == self.seat else self.agent.choose(view)
                   for pid, view in views.items()}
        snapshot = self.state()
        captured = {pid: capture_win(self.adapter.env, pid, views[pid].candidates[index])
                    for pid, index in choices.items() if views[pid].candidates[index].kind in ('ron', 'tsumo')}
        log_start = len(self.adapter.env.mjai_log)
        self.adapter.step(choices)
        events = self.adapter.env.mjai_log
        if any(x['type'] == 'end_kyoku' for x in events[log_start:]):
            # The engine may already have dealt the next hand. Freeze the old
            # table until acknowledgement, never exposing that next deal early.
            end = next(i for i in range(log_start, len(events)) if events[i]['type'] == 'end_kyoku')
            begin = max(i for i in range(end) if events[i]['type'] == 'start_kyoku')
            summary = round_summary(events[begin:end+1], list(self.adapter.env.scores()), len(self.history)+1)
            attach_win_details(summary, captured)
            self.history.append(summary)
            self.pending, self.frozen = summary, snapshot
        self.revision += 1
        return self.state()

    def acknowledge(self, revision):
        if type(revision) is not int or revision != self.revision or self.pending is None:
            raise ValueError('结算已更新，请刷新后操作')
        self.pending, self.frozen = None, None
        self.revision += 1
        return self.state()

    def state(self):
        if self.adapter is None:
            return {'started': False, 'revision': self.revision}
        if self.pending is not None:
            state = copy.deepcopy(self.frozen)
            state.update(revision=self.revision, settlement=self.pending,
                         history=self.history, waiting=False, actions=[],
                         done=self.adapter.env.done(), steps=self.adapter.steps)
            for p in state['players']:
                p['score'] = self.pending['after'][p['id']]
                p['active'] = False
            state['ranks'] = list(self.adapter.env.ranks()) if state['done'] else None
            return state
        e = self.adapter.env
        done = e.done()
        views = {} if done else self.adapter.views()
        human = self.mode == 'human' and self.seat in views
        actions = []
        if human:
            for i, c in enumerate(views[self.seat].candidates):
                consumed = ' '.join(tile_name(t) for t in c.consume_tiles)
                label = LABELS[c.kind] + (' ' + tile_name(c.tile) if c.tile is not None else '')
                if consumed:
                    label += '（用 ' + consumed + '）'
                actions.append(dict(index=i, label=label, kind=c.kind, tile=c.tile))
        players = []
        for pid in range(4):
            # Human mode never sends opponents' concealed hands to the browser.
            reveal = self.mode == 'watch' or pid == self.seat
            drawn = views[pid].drawn_tile if pid in views and reveal else None
            hand = sorted(e.hands[pid]) if reveal else [None] * len(e.hands[pid])
            if drawn is not None:
                hand.remove(drawn)
                hand.append(drawn)
            players.append(dict(id=pid, hand=hand, drawn=drawn,
                                river=list(e.discards[pid]),
                                melds=[dict(tiles=list(m.tiles), opened=m.opened) for m in e.melds[pid]],
                                score=e.scores()[pid], riichi=e.riichi_declared[pid],
                                wind='东南西北'[(pid-e.oya) % 4], active=pid in views))
        events = []
        for event in e.mjai_log:
            t = event['type']
            who = f"{event.get('actor', 0)+1}号位"
            if t == 'start_kyoku':
                events.append(f"{'东南西北'[['E','S','W','N'].index(event['bakaze'])]}{event['kyoku']}局 · {event['honba']}本场")
            elif t == 'dahai':
                events.append(f"{who} 打 {event.get('pai', '')}")
            elif t in ('reach', 'chi', 'pon', 'daiminkan', 'ankan', 'kakan'):
                events.append(who + ' ' + dict(reach='立直', chi='吃', pon='碰', daiminkan='大明杠', ankan='暗杠', kakan='加杠')[t])
            elif t == 'hora':
                events.append(who + (' 自摸' if event['actor'] == event['target'] else f" 荣和 {event['target']+1}号位") + ' · 点数变化 ' + str(event.get('deltas', [])))
            elif t == 'ryukyoku':
                events.append('流局 · 点数变化 ' + str(event.get('deltas', [])))
        start = next((x for x in reversed(e.mjai_log) if x['type'] == 'start_kyoku'), {})
        return dict(started=True, revision=self.revision, mode=self.mode, seat=self.seat,
                    seed=self.seed, policy=self.policy, model=self.model_info, done=done, waiting=human,
                    round=f"{'东南西北'[e.round_wind]}{start.get('kyoku', 1)}局",
                    honba=e.honba, sticks=e.riichi_sticks, dora=list(e.dora_indicators),
                    players=players, actions=actions, events=events[-60:], steps=self.adapter.steps,
                    ranks=list(e.ranks()) if done else None,
                    settlement=None, history=self.history)


def round_summary(events, after, number):
    """Actual engine accounting, including reach deposits and final pot award."""
    start = events[0]
    results = [x for x in events if x['type'] in ('hora', 'ryukyoku')]
    deposits = [sum(x['type'] == 'reach_accepted' and x['actor'] == pid for x in events)*1000
                for pid in range(4)]
    before = [start['scores'][pid]-deposits[pid] for pid in range(4)]
    delta = [after[pid]-before[pid] for pid in range(4)]
    event_delta = [sum(x.get('deltas', [0]*4)[pid] for x in results) for pid in range(4)]
    wins = [dict(actor=x['actor'], target=x['target'],
                 kind='tsumo' if x['actor'] == x['target'] else 'ron',
                 deltas=x.get('deltas', [0]*4)) for x in results if x['type'] == 'hora']
    round_name = '东南西北'[['E', 'S', 'W', 'N'].index(start['bakaze'])] + str(start['kyoku']) + '局'
    return dict(number=number, round=round_name, honba=start['honba'], wins=wins,
                reason=next((x.get('reason', '') for x in results if x['type'] == 'ryukyoku'), ''),
                before=before, after=after, delta=delta, deposits=deposits,
                net=[after[pid]-start['scores'][pid] for pid in range(4)],
                pot_before=start['kyotaku']*1000+sum(deposits),
                pot_paid=sum(delta),
                final_award=[delta[pid]-event_delta[pid] for pid in range(4)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    game, lock, token = LocalGame(), threading.Lock(), secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, body, content_type='application/json; charset=utf-8'):
            data = body.encode('utf-8') if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/':
                html = (ROOT / 'local_table.html').read_text(encoding='utf-8').replace('__TOKEN__', token)
                self.respond(200, html, 'text/html; charset=utf-8')
            elif self.path == '/api/state':
                with lock:
                    self.respond(200, game.state())
            elif self.path == '/api/models':
                self.respond(200, model_catalog(ROOT))
            elif self.path in ('/local_table.js', '/local_table.css'):
                content_type = 'text/javascript; charset=utf-8' if self.path.endswith('.js') else 'text/css; charset=utf-8'
                self.respond(200, (ROOT / self.path[1:]).read_text(encoding='utf-8'), content_type)
            else:
                self.respond(404, {'error': '未找到页面'})

        def do_POST(self):
            if self.headers.get('X-Table-Token') != token:
                return self.respond(403, {'error': '请从本地牌桌页面操作'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError('请求长度无效')
                data = json.loads(self.rfile.read(length))
                with lock:
                    if self.path == '/api/start':
                        result = game.start(**data)
                    elif self.path == '/api/step':
                        result = game.advance(**data)
                    elif self.path == '/api/continue':
                        result = game.acknowledge(**data)
                    else:
                        return self.respond(404, {'error': '未知操作'})
                self.respond(200, result)
            except (ValueError, TypeError) as exc:
                self.respond(400, {'error': str(exc)})
            except Exception as exc:
                self.respond(500, {'error': f'{type(exc).__name__}: {exc}'})

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'本地麻将牌桌：{url}\n按 Ctrl+C 关闭。')
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
