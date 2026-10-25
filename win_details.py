"""Settlement-only scoring explanations; never supplied to policy inputs."""
from collections import Counter

from env_adapter import RED_TILES
from riichienv import Conditions, HandEvaluator, calculate_score

# IDs are the installed RiichiEnv 0.4.10 yaku IDs. Values are closed/open han.
YAKU = {
    1: ('门前清自摸和', 1, 0, '门前清状态下自摸和牌'),
    2: ('立直', 1, 0, '门前清听牌后宣告立直'),
    3: ('抢杠', 1, 1, '荣和对手用于加杠的牌；国士暗杠例外按引擎规则'),
    4: ('岭上开花', 1, 1, '开杠后的岭上牌自摸和牌'),
    5: ('海底摸月', 1, 1, '最后一张通常摸牌自摸和牌'),
    6: ('河底捞鱼', 1, 1, '荣和最后一次弃牌'),
    7: ('役牌·白', 1, 1, '白板刻子或杠子'),
    8: ('役牌·发', 1, 1, '发财刻子或杠子'),
    9: ('役牌·中', 1, 1, '红中刻子或杠子'),
    10: ('自风牌', 1, 1, '自己的座风刻子或杠子'),
    11: ('场风牌', 1, 1, '本局场风刻子或杠子'),
    12: ('断幺九', 1, 1, '全部由二至八的数牌组成'),
    13: ('一杯口', 1, 0, '门前清，有两组相同顺子'),
    14: ('平和', 1, 0, '门前清、全顺子、非役牌雀头、两面等待'),
    15: ('混全带幺九', 2, 1, '每组面子和雀头都含幺九牌或字牌，且有顺子和字牌'),
    16: ('一气通贯', 2, 1, '同一花色的123、456、789顺子'),
    17: ('三色同顺', 2, 1, '三种花色各有相同数字的顺子'),
    18: ('两立直', 2, 0, '无鸣牌打断的第一巡宣告立直'),
    19: ('三色同刻', 2, 2, '三种花色各有相同数字的刻子或杠子'),
    20: ('三杠子', 2, 2, '有三组杠子'),
    21: ('对对和', 2, 2, '四组刻子或杠子，加一组雀头'),
    22: ('三暗刻', 2, 2, '有三组暗刻或暗杠'),
    23: ('小三元', 2, 2, '两组三元牌刻子或杠子，另一种作雀头'),
    24: ('混老头', 2, 2, '只用一、九和字牌'),
    25: ('七对子', 2, 0, '七种不同的对子；固定25符'),
    26: ('纯全带幺九', 3, 2, '每组面子和雀头都含一或九，没有字牌，且有顺子'),
    27: ('混一色', 3, 2, '一种数牌花色加字牌'),
    28: ('二杯口', 3, 0, '门前清，两组一杯口'),
    29: ('清一色', 6, 5, '只用一种数牌花色，没有字牌'),
    30: ('一发', 1, 0, '立直后一巡内、未被鸣牌或开杠打断而和牌'),
}
YAKUMAN = {35: '天和', 36: '地和', 37: '大三元', 38: '四暗刻', 39: '字一色',
           40: '绿一色', 41: '清老头', 42: '国士无双', 43: '小四喜', 44: '四杠子',
           45: '九莲宝灯', 47: '纯正九莲宝灯', 48: '四暗刻单骑', 49: '国士无双十三面', 50: '大四喜'}


def next_dora(q):
    if q < 27:
        return q//9*9+(q%9+1)%9
    return 27+(q-27+1)%4 if q < 31 else 31+(q-31+1)%3


def marker_id(text):
    if text in ('E', 'S', 'W', 'N', 'P', 'F', 'C'):
        return (27+('E', 'S', 'W', 'N', 'P', 'F', 'C').index(text))*4+1
    q = 'mps'.index(text[1])*9+int(text[0])-1
    return q*4+(0 if text.endswith('r') else 1)


def capture_win(env, pid, action):
    """Capture real pre-win tiles/flags before automatic next-round dealing."""
    events = env.mjai_log
    begin = max(i for i, x in enumerate(events) if x['type'] == 'start_kyoku')
    events = events[begin:]
    accepted = next((i for i, x in enumerate(events) if x['type'] == 'reach_accepted' and x['actor'] == pid), None)
    called = {'chi', 'pon', 'daiminkan', 'ankan', 'kakan'}
    ippatsu = accepted is not None and not any(
        x['type'] in called or (x['type'] == 'dahai' and x['actor'] == pid)
        for x in events[accepted+1:])
    reach = next((i for i, x in enumerate(events) if x['type'] == 'reach' and x['actor'] == pid), None)
    double = reach is not None and not any(x['type'] in called or
        (x['type'] == 'dahai' and x['actor'] == pid) for x in events[:reach])
    tsumo = action.kind == 'tsumo'
    # A pending rob-kan is logged as kakan before responses, without a draw.
    last_action = next((x['type'] for x in reversed(events) if x['type'] not in ('dora', 'reach_accepted')), '')
    chankan = not tsumo and last_action in ('kakan', 'ankan')
    last_tile = len(env.wall) == 14 and not env.is_rinshan_flag
    cond = Conditions(tsumo=tsumo, riichi=env.riichi_declared[pid], double_riichi=double,
                      ippatsu=ippatsu, haitei=tsumo and last_tile, houtei=not tsumo and last_tile,
                      rinshan=tsumo and env.is_rinshan_flag, chankan=chankan,
                      tsumo_first_turn=tsumo and env.is_first_turn and not any(env.melds),
                      player_wind=(pid-env.oya)%4, round_wind=env.round_wind)
    hand = list(env.hands[pid])
    win_tile = action.tile if action.tile is not None else env.drawn_tile
    ura = [marker_id(t) for t in env._get_ura_markers()] if cond.riichi else []
    dora = list(env.dora_indicators)
    melds = list(env.melds[pid])
    result = HandEvaluator(hand, melds).calc(win_tile, dora, cond, ura)
    if not result.is_win:
        raise ValueError('合法和牌动作无法重现计分结果')
    complete = hand.copy()
    if win_tile not in complete:
        complete.append(win_tile)
    concealed = complete.copy()
    concealed.remove(win_tile)
    all_tiles = complete + [t for m in melds for t in m.tiles]
    counts = Counter(t//4 for t in all_tiles)
    bonuses = dict(dora=sum(counts[next_dora(t//4)] for t in dora),
                   ura=sum(counts[next_dora(t//4)] for t in ura),
                   red=sum(t in RED_TILES for t in all_tiles))
    opened = any(m.opened for m in melds)
    rows = []
    ids = set(result.yaku)
    if result.yakuman:
        # Project tenhou_rule explicitly disables the four double-yakuman flags.
        rows = [dict(id=i, name=YAKUMAN[i], han=13, yakuman=True,
                     description='役满牌型；按本项目规则，每个役满计一倍') for i in sorted(ids) if i in YAKUMAN]
        han = sum(r['han'] for r in rows)
    else:
        for i in sorted(ids):
            if i in YAKU:
                label, closed_han, open_han, description = YAKU[i]
                rows.append(dict(id=i, name=label, han=open_han if opened else closed_han,
                                 yakuman=False, description=description))
        for key, label in [('dora', '宝牌'), ('red', '赤宝牌'), ('ura', '里宝牌')]:
            if bonuses[key]:
                rows.append(dict(id=key, name=label, han=bonuses[key], yakuman=False,
                                 description=f"{bonuses[key]}张，每张加1番；宝牌只加番，不能独立成役"))
        han = result.han
        if sum(r['han'] for r in rows) != han:
            raise ValueError(f'役种番数合计与引擎不符：{rows} / {han}')
    score = calculate_score(han, result.fu, pid == env.oya, tsumo, 0)
    return dict(concealed=sorted(concealed), winning_tile=win_tile,
                melds=[dict(tiles=list(m.tiles), opened=m.opened) for m in melds],
                dora_indicators=dora, dora_tiles=[next_dora(t//4)*4+1 for t in dora],
                ura_indicators=ura, ura_tiles=[next_dora(t//4)*4+1 for t in ura],
                riichi=cond.riichi, dealer=pid == env.oya, seat_wind='东南西北'[(pid-env.oya)%4],
                round_wind='东南西北'[env.round_wind], yaku=rows, han=han, fu=result.fu,
                yakuman=result.yakuman, bonuses=bonuses,
                base_total=score.total, ron=score.pay_ron,
                tsumo_dealer=score.pay_tsumo_oya, tsumo_child=score.pay_tsumo_ko)


def attach_win_details(summary, captured):
    """Attach only actual winners after response priority and multi-ron resolution."""
    for i, win in enumerate(summary['wins']):
        details = captured[win['actor']]
        win['details'] = details
        payments = -sum(x for x in win['deltas'] if x < 0)
        honba = summary['honba'] if i == 0 else 0
        expected = details['base_total'] + honba*300
        details.update(honba=honba, honba_points=honba*300, payments=payments,
                       pot_received=sum(win['deltas']),
                       verified=payments == expected,
                       actual_payers=[dict(player=p, amount=-x) for p, x in enumerate(win['deltas']) if x < 0])
        if payments != expected:
            raise ValueError(f'和牌计分明细与实际支付不符：预计{expected}，实际{payments}')
