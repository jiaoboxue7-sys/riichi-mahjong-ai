"""Post-hoc diagnostic audit of every decision where V7 MIBS overrides System-1.

Replays MIBS on shared seeds against 3x Mortal, logs every flip's full Q-value
decomposition (mean_v, cvar_v, risk_pen, log_prior), belief predictions, and
offline ground-truth omniscient checks (actual opponent tenpai, immediate legal
ron on Sys1 choice vs MIBS choice, shanten change, and resulting round outcome).
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from env_adapter import MatchAdapter, player_view
from mortal_bridge import MortalBridge
from riichienv import Conditions, HandEvaluator, calculate_shanten
from riichienv.convert import tid_to_mjai
from v7_mibs import MIBSConfig, V7MIBSAgent


def _check_immediate_ron(env, pid, cand):
    """Offline post-hoc check: if pid executes `cand` in true `env`, does it
    immediately deal into any opponent's legal ron? Returns (bool, total_loss, winners)."""
    if cand.kind not in ('discard', 'riichi') or cand.tile is None:
        return False, 0, []
    tt = cand.tile // 4
    doras = list(env.dora_indicators)
    oya = int(env.oya)
    rwind = int(env.round_wind)
    winners = []
    total_loss = 0
    for opp in range(4):
        if opp == pid:
            continue
        hand = list(env.hands[opp])
        melds = list(env.melds[opp])
        if len(hand) != 13 - 3 * len(melds):
            continue
        ev = HandEvaluator(hand, melds)
        if not ev.is_tenpai():
            continue
        waits = ev.get_waits()
        if tt not in waits:
            continue
        river_types = {t // 4 for t in env.discards[opp]}
        if any(w in river_types for w in waits):
            continue
        cond = Conditions(
            tsumo=False,
            riichi=bool(env.riichi_declared[opp]),
            player_wind=(opp - oya) % 4,
            round_wind=rwind,
        )
        res = ev.calc(win_tile=cand.tile, dora_indicators=doras, conditions=cond)
        if res.is_win and res.ron_agari > 0:
            winners.append((opp, int(res.ron_agari)))
            total_loss += int(res.ron_agari)
    return bool(winners), total_loss, winners


def _format_cand(cand):
    t = None if cand.tile is None else tid_to_mjai(cand.tile)
    cons = [tid_to_mjai(x) for x in cand.consume_tiles]
    if cons:
        return f"{cand.kind}({t}|{'+'.join(cons)})"
    return f"{cand.kind}({t})" if t is not None else cand.kind


def _shanten_after(view, cand):
    if cand.kind == 'discard' and cand.tile is not None and cand.tile in view.hand:
        h = list(view.hand)
        h.remove(cand.tile)
        return int(calculate_shanten(h))
    return None


def _is_genbutsu_all_riichi(view, cand):
    if cand.kind != 'discard' or cand.tile is None:
        return None
    riichi_opps = [p for p in range(4) if p != view.player_id and view.riichi_declared[p]]
    if not riichi_opps:
        return None
    tt = cand.tile // 4
    return all(tt in {t // 4 for t in view.discards[p]} for p in riichi_opps)


class AuditingMIBSAgent(V7MIBSAgent):
    """Subclass that records exact Q-component breakdown on every search call."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_trace = None

    def choose(self, view, mjai_log):
        self.last_trace = None
        pid = view.player_id
        info = self.sys1.evaluate_view(view, mjai_log=mjai_log)
        # Re-use parent's exact logic by capturing components via a lightweight hook
        # Actually, let's call super().choose() and also recompute exact breakdown ONLY on flips
        # Wait: to guarantee identical RNG state, capture breakdown directly inside a faithful copy
        # of the aggregation block? Better: mirror super().choose() identically with trace capture!
        t_total_start = time.perf_counter()
        self.stats.total_decisions += 1
        self.stats.system1_ms += 0.0  # already timed in evaluate_view above

        if len(view.candidates) <= 1:
            self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
            return info.chosen_index
        self.stats.multi_option_decisions += 1

        if not self._should_trigger(view, info):
            self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
            return info.chosen_index

        self.stats.triggered += 1
        ts = time.perf_counter()

        base_env = self._build_base_env(mjai_log, pid)
        base_view = player_view(base_env.get_observation(pid))
        root_cands = self._select_root_candidates(view, info)

        from v7_belief_sampler import sample_belief_particles
        from v7_mibs import _fast_rollout_action, _match_candidate_in_legal, _scores_to_rank_utility

        particles = sample_belief_particles(
            base_view, info.owner_prob, info.tenpai_prob, info.wait_prob,
            num_particles=self.cfg.num_particles, rng=self.rng, project_tenpai=self.cfg.project_tenpai,
        )
        base_doras = list(base_env.dora_indicators)
        particle_walls = []
        for part in particles:
            wl = list(part.wall_pool)
            self.rng.shuffle(wl)
            particle_walls.append(wl + base_doras)

        round_idx = min(7, int(view.round_wind) * 4 + (int(view.kyoku_number) - 1))
        rem_frac = max(0.05, (7 - round_idx) / 7.0)
        K, M = len(particles), len(root_cands)
        values = np.zeros((M, K), dtype=np.float64)
        valid_mask = np.zeros((M, K), dtype=bool)
        done_mask = np.zeros((M, K), dtype=bool)
        pending_leaves = []

        for m_idx, (slot, cand_idx) in enumerate(root_cands):
            target_cand = view.candidates[cand_idx]
            for k_idx, part in enumerate(particles):
                penv = base_env.clone()
                penv.hands = [list(h) for h in part.hands]
                penv.wall = list(particle_walls[k_idx])
                obs = {pl: ob for pl, ob in penv.get_observations().items() if ob.legal_actions()}
                self.stats.action_match_attempts += 1
                if pid not in obs:
                    self.stats.action_match_failures += 1
                    continue
                matched_root = _match_candidate_in_legal(target_cand, obs[pid].legal_actions())
                if matched_root is None:
                    self.stats.action_match_failures += 1
                    continue
                root_acts = {pl: (matched_root if pl == pid else _fast_rollout_action(ob)) for pl, ob in obs.items()}
                obs = penv.step(root_acts)
                self.stats.sim_steps += 1
                valid_mask[m_idx, k_idx] = True

                plies = 0
                while not penv.done() and plies < self.cfg.rollout_plies:
                    acts = {pl: _fast_rollout_action(ob) for pl, ob in obs.items() if ob.legal_actions()}
                    if not acts:
                        break
                    obs = penv.step(acts)
                    self.stats.sim_steps += 1
                    plies += 1

                if penv.done():
                    done_mask[m_idx, k_idx] = True
                    values[m_idx, k_idx] = _scores_to_rank_utility(penv.scores(), pid, rem_frac)
                elif pid in obs and obs[pid].legal_actions():
                    pending_leaves.append((m_idx, k_idx, player_view(obs[pid]), list(penv.mjai_log)))
                else:
                    extra = 0
                    while not penv.done() and pid not in obs and extra < 3:
                        acts = {pl: _fast_rollout_action(ob) for pl, ob in obs.items() if ob.legal_actions()}
                        if not acts:
                            break
                        obs = penv.step(acts)
                        self.stats.sim_steps += 1
                        extra += 1
                    if not penv.done() and pid in obs and obs[pid].legal_actions():
                        pending_leaves.append((m_idx, k_idx, player_view(obs[pid]), list(penv.mjai_log)))
                    else:
                        done_mask[m_idx, k_idx] = penv.done()
                        values[m_idx, k_idx] = _scores_to_rank_utility(penv.scores(), pid, rem_frac)

        if pending_leaves:
            self.stats.leaf_evals += len(pending_leaves)
            leaf_vals = self._batch_leaf_values([x[2] for x in pending_leaves], [x[3] for x in pending_leaves])
            for (m_idx, k_idx, _, _), val in zip(pending_leaves, leaf_vals):
                values[m_idx, k_idx] = float(val)

        raw_weights = np.array([p.weight for p in particles], dtype=np.float64)
        best_score = -1e18
        best_cand_idx = info.chosen_index
        any_valid = False
        cand_rows = {}
        for m_idx, (slot, cand_idx) in enumerate(root_cands):
            vm = valid_mask[m_idx]
            if not vm.any():
                continue
            any_valid = True
            v_row = values[m_idx, vm]
            w_row = raw_weights[vm]
            w_row = w_row / w_row.sum() if w_row.sum() > 0 else np.full(len(v_row), 1.0 / len(v_row))
            mean_v = float(np.sum(w_row * v_row))
            tail_k = max(1, int(np.ceil(self.cfg.cvar_alpha * len(v_row))))
            cvar_v = float(np.mean(np.sort(v_row)[:tail_k]))
            risk_pen = self._immediate_belief_risk_penalty(view.candidates[cand_idx], info)
            log_prior = float(np.log(max(float(info.policy_probs[slot]), 1e-6)))
            total_q = (
                (1.0 - self.cfg.cvar_lambda) * mean_v
                + self.cfg.cvar_lambda * cvar_v
                + self.cfg.risk_weight * risk_pen
                + self.cfg.prior_weight * log_prior
            )
            cand_rows[cand_idx] = {
                'cand': _format_cand(view.candidates[cand_idx]),
                'prior_prob': round(float(info.policy_probs[slot]), 4),
                'mean_v': round(mean_v, 4),
                'cvar_v': round(cvar_v, 4),
                'risk_pen': round(risk_pen, 4),
                'log_prior_term': round(self.cfg.prior_weight * log_prior, 4),
                'risk_term': round(self.cfg.risk_weight * risk_pen, 4),
                'rollout_term': round((1.0 - self.cfg.cvar_lambda) * mean_v + self.cfg.cvar_lambda * cvar_v, 4),
                'total_q': round(total_q, 4),
                'done_frac': round(float(done_mask[m_idx, vm].mean()), 2),
                'min_v': round(float(v_row.min()), 4),
                'max_v': round(float(v_row.max()), 4),
            }
            if total_q > best_score:
                best_score = total_q
                best_cand_idx = cand_idx

        if not any_valid:
            best_cand_idx = info.chosen_index

        if best_cand_idx != info.chosen_index:
            self.stats.flips += 1
            self.last_trace = {
                'margin': round(float(info.margin), 4),
                'max_tenpai_prob': round(float(np.max(info.tenpai_prob)), 4),
                'tenpai_probs': [round(float(x), 3) for x in info.tenpai_prob],
                'sys1_idx': int(info.chosen_index),
                'mibs_idx': int(best_cand_idx),
                'sys1_row': cand_rows.get(info.chosen_index),
                'mibs_row': cand_rows.get(best_cand_idx),
            }
        self.stats.search_ms += (time.perf_counter() - ts) * 1000.0
        self.stats.decision_latencies_ms.append((time.perf_counter() - t_total_start) * 1000.0)
        return best_cand_idx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('v7_runs/pilot_500g/best.pt'))
    p.add_argument('--output', type=Path, default=Path('v7_runs/mibs_flip_audit_4seeds.json'))
    p.add_argument('--seeds', type=int, default=4)
    p.add_argument('--seed-base', type=int, default=720000000)
    p.add_argument('--particles', type=int, default=8)
    p.add_argument('--rollout-plies', type=int, default=12)
    p.add_argument('--tau-margin', type=float, default=1.0)
    args = p.parse_args()

    torch.set_num_threads(1)
    cfg = MIBSConfig(
        mode='mibs',
        search_version='v1',
        tau_margin=args.tau_margin,
        tau_margin_threat=2.50,
        risk_weight=0.40,
        num_particles=args.particles,
        rollout_plies=args.rollout_plies,
    )
    agent = AuditingMIBSAgent(args.checkpoint, config=cfg)
    seeds = [args.seed_base + i * 104729 for i in range(args.seeds)]

    flips = []
    for seed in seeds:
        for seat in range(4):
            game = MatchAdapter(seed)
            mortal = {pid: MortalBridge(pid) for pid in range(4) if pid != seat}
            round_flips = []
            while not game.env.done():
                views = game.views()
                before_log = len(game.env.mjai_log)
                choices = {}
                for pid, v in views.items():
                    if pid == seat:
                        ch = agent.choose(v, game.env.mjai_log)
                        choices[pid] = ch
                        if agent.last_trace is not None:
                            tr = dict(agent.last_trace)
                            s1_cand = v.candidates[tr['sys1_idx']]
                            mb_cand = v.candidates[tr['mibs_idx']]
                            s1_ron, s1_loss, _ = _check_immediate_ron(game.env, seat, s1_cand)
                            mb_ron, mb_loss, _ = _check_immediate_ron(game.env, seat, mb_cand)
                            # True opponent tenpai count
                            true_tp = []
                            for rel in range(1, 4):
                                opp = (seat + rel) % 4
                                h, m = list(game.env.hands[opp]), list(game.env.melds[opp])
                                is_tp = (len(h) == 13 - 3 * len(m)) and HandEvaluator(h, m).is_tenpai()
                                true_tp.append(bool(is_tp))
                            tr.update({
                                'seed': seed,
                                'seat': seat,
                                'step': game.steps,
                                'round': f"{'ESWN'[v.round_wind]}{v.kyoku_number}",
                                'scores': list(v.scores),
                                'riichi_opps': [p for p in range(4) if p != seat and v.riichi_declared[p]],
                                'own_riichi': bool(v.riichi_declared[seat]),
                                'true_opp_tenpai': true_tp,
                                'sys1_kind': s1_cand.kind,
                                'mibs_kind': mb_cand.kind,
                                'sys1_shanten_after': _shanten_after(v, s1_cand),
                                'mibs_shanten_after': _shanten_after(v, mb_cand),
                                'sys1_genbutsu': _is_genbutsu_all_riichi(v, s1_cand),
                                'mibs_genbutsu': _is_genbutsu_all_riichi(v, mb_cand),
                                'sys1_imm_ron': s1_ron,
                                'sys1_imm_loss': s1_loss,
                                'mibs_imm_ron': mb_ron,
                                'mibs_imm_loss': mb_loss,
                            })
                            round_flips.append(tr)
                    else:
                        choices[pid] = mortal[pid].choose(v, game.env.mjai_log)
                game.step(choices)
                # Attach round outcome to flips made in this round when round ends
                for ev in game.env.mjai_log[before_log:]:
                    if ev['type'] == 'hora':
                        for fl in round_flips:
                            fl.setdefault('round_events_after', []).append({
                                'type': 'hora', 'actor': ev['actor'], 'target': ev['target'],
                                'self_delta': ev['deltas'][seat],
                            })
                    elif ev['type'] == 'end_kyoku':
                        flips.extend(round_flips)
                        round_flips = []
            if round_flips:
                flips.extend(round_flips)

    # Summarize flip taxonomy!
    cats = Counter()
    summary = {
        'total_flips': len(flips),
        'triggered': agent.stats.triggered,
        'sys1_imm_ron_count': sum(f['sys1_imm_ron'] for f in flips),
        'mibs_imm_ron_count': sum(f['mibs_imm_ron'] for f in flips),
        'mibs_imm_ron_total_loss': sum(f['mibs_imm_loss'] for f in flips),
        'sys1_imm_ron_total_loss': sum(f['sys1_imm_loss'] for f in flips),
        'flip_kind_pairs': Counter(f"{f['sys1_kind']}->{f['mibs_kind']}" for f in flips).most_common(),
        'driver_breakdown': {
            'driven_by_rollout_term': 0,
            'driven_by_risk_term': 0,
            'both_favor_mibs': 0,
        },
        'defense_to_offense_under_riichi': 0,
        'offense_to_defense_under_riichi': 0,
        'shanten_improved_by_mibs': 0,
        'shanten_worsened_by_mibs': 0,
        'round_self_dealt_in_after_flip': 0,
        'round_self_won_after_flip': 0,
    }
    for f in flips:
        s1r, mbr = f['sys1_row'], f['mibs_row']
        if s1r and mbr:
            d_roll = mbr['rollout_term'] - s1r['rollout_term']
            d_risk = mbr['risk_term'] - s1r['risk_term']
            if d_roll > 0 and d_risk > 0:
                summary['driver_breakdown']['both_favor_mibs'] += 1
            elif d_roll >= d_risk:
                summary['driver_breakdown']['driven_by_rollout_term'] += 1
            else:
                summary['driver_breakdown']['driven_by_risk_term'] += 1
        if f['sys1_genbutsu'] is True and f['mibs_genbutsu'] is False:
            summary['defense_to_offense_under_riichi'] += 1
        elif f['sys1_genbutsu'] is False and f['mibs_genbutsu'] is True:
            summary['offense_to_defense_under_riichi'] += 1
        if f['sys1_shanten_after'] is not None and f['mibs_shanten_after'] is not None:
            if f['mibs_shanten_after'] < f['sys1_shanten_after']:
                summary['shanten_improved_by_mibs'] += 1
            elif f['mibs_shanten_after'] > f['sys1_shanten_after']:
                summary['shanten_worsened_by_mibs'] += 1
        after = f.get('round_events_after', [])
        if any(e['target'] == f['seat'] and e['actor'] != f['seat'] for e in after):
            summary['round_self_dealt_in_after_flip'] += 1
        if any(e['actor'] == f['seat'] for e in after):
            summary['round_self_won_after_flip'] += 1

    out = {'summary': summary, 'flips': flips}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf8')
    print('=== FLIP AUDIT SUMMARY ===')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('\n=== ALL FLIPS ===')
    for idx, f in enumerate(flips, 1):
        s1r, mbr = f['sys1_row'], f['mibs_row']
        print(
            f"#{idx:02d} [{f['seed']} s{f['seat']} {f['round']}] m={f['margin']:.2f} "
            f"tp_pred={f['max_tenpai_prob']:.2f} true_tp={any(f['true_opp_tenpai'])} riichi={f['riichi_opps']} | "
            f"Sys1={s1r['cand']} (p={s1r['prior_prob']}, roll={s1r['rollout_term']:+.3f}, risk={s1r['risk_term']:+.3f}, sh={f['sys1_shanten_after']}, gen={f['sys1_genbutsu']}, ron={f['sys1_imm_ron']}) "
            f"-> MIBS={mbr['cand']} (p={mbr['prior_prob']}, roll={mbr['rollout_term']:+.3f}, risk={mbr['risk_term']:+.3f}, sh={f['mibs_shanten_after']}, gen={f['mibs_genbutsu']}, ron={f['mibs_imm_ron']}/{f['mibs_imm_loss']})"
        )


if __name__ == '__main__':
    main()
