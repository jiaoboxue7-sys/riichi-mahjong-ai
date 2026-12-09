"""Offline E7 situational behavior analysis and same-checkpoint margin-input ablation.

Modes:
  --mode e7_vs_e5    Replay audited games from diagnostics/e7_vs_e5_512_v1/formal
                     for all 9 runs (E7A/E7B/E7C x r1..r3). Computes:
                       1) Situational beta(s), gate weights, flip rates vs fixed
                          beta=2 and vs prior+beta2, paired legal-ron audits,
                          correlations, and four-seat wall-block bootstrap CIs.
                       2) Same-checkpoint feature-group sensitivity & E7C margin
                          interventions (zero, median, mean, shuffled, inverted)
                          with beta shift, flip rates, and paired legal-ron.
  --mode e7c_vs_e7b  Aggregate the 3-repeat matched E7C vs E7B tournament in
                     diagnostics/e7c_vs_e7b_512_v1 and run head-to-head
                     situational replay analysis on shared states.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

import evaluate_e7 as e7
from e_gate_features import gate_features
from e_policy import CLIP, centered, features, fuse
from env_adapter import Candidate, MatchAdapter
from v6_public_context import encode_public, public_values
from v6_public_policy import collate_public

e = e7.e
ROOT = e.ROOT
OUT = ROOT / 'diagnostics' / 'e7_behavior_margin_v1'
E7_VS_E5 = ROOT / 'diagnostics' / 'e7_vs_e5_512_v1' / 'formal'
E7C_VS_E7B = ROOT / 'diagnostics' / 'e7c_vs_e7b_512_v1'

SITUATIONS = (
    'all',
    'kobalab_manue', 'phoenix_mortal', 'two_mortal', 'cautious_calling',
    'east', 'south', 'south4', 'west+',
    'south_leading', 'south_chasing',
    'threat', 'quiet',
    'close', 'far',
    'rank_1', 'rank_2', 'rank_3', 'rank_4',
    'early_mid', 'late',
    'tenpai', 'not_tenpai',
    'margin_low', 'margin_mid', 'margin_high',
)

INTERVENTIONS = ('margin_zero', 'margin_median', 'margin_mean', 'margin_shuffled', 'margin_inverted')


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def quantiles(values, qs=(0.1, 0.5, 0.9)):
    if not values:
        return None
    return np.quantile(np.asarray(values, dtype=np.float64), qs).tolist()


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return None
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return pearson(rx, ry)


def legal_ron(game, seat, action_index):
    action = game.observations[seat].legal_actions()[action_index]
    replies = game.env.clone().step({seat: action})
    return any(
        Candidate.from_action(a).kind == 'ron'
        for other, obs in replies.items()
        if other != seat
        for a in obs.legal_actions()
    )


def select_audited_blocks(games, blocks_per_table=None):
    """Select complete 4-seat wall blocks among audited games, balanced by table."""
    groups = defaultdict(dict)
    for row in games:
        if row.get('decision_audit'):
            key = (row['table'], row['seed'])
            require(row['seat'] not in groups[key], f'Duplicate seat for {key}')
            groups[key][row['seat']] = row
    by_table = defaultdict(list)
    for (table, seed), seats in groups.items():
        if set(seats) == set(range(4)):
            by_table[table].append((seed, seats))
    require(len(by_table) == 4, f'Expected 4 tables, got {list(by_table)}')
    selected = []
    for table in sorted(by_table):
        blocks = sorted(by_table[table])
        if blocks_per_table is not None:
            require(len(blocks) >= blocks_per_table, f'Too few blocks in {table}: {len(blocks)}')
            blocks = blocks[:blocks_per_table]
        for _, seats in blocks:
            selected.extend(seats[s] for s in range(4))
    return selected


def batches(states, size=64):
    for start in range(0, len(states), size):
        yield start, collate_public(states[start:start + size])


def replay_extract_states(trace, seat):
    """Replay a saved trace, verify exact mjai log, and return decision states for `seat`."""
    game = MatchAdapter(trace['seed'])
    steps, states, positions, meta, kinds_list = [], [], [], [], []
    for step, saved in enumerate(trace['actions']):
        views = game.views()
        choices = {
            pid: next(i for i, c in enumerate(v.candidates) if c.key() == saved[str(pid)])
            for pid, v in views.items()
        }
        if seat in views:
            view = views[seat]
            state = encode_public(view)
            if len(state.indices) > 1:
                _, raw = public_values(view)
                scores_arr = list(view.scores)
                rank = sorted(range(4), key=lambda p: (-scores_arr[p], p)).index(seat) + 1
                leader = min(range(4), key=lambda p: (-scores_arr[p], p))
                phase = int(view.round_wind * 4 + (view.kyoku_number - 1))
                gap = min(abs(scores_arr[seat] - scores_arr[p]) for p in range(4) if p != seat)
                threat = any(view.riichi_declared[p] for p in range(4) if p != seat)
                states.append(state)
                positions.append(step)
                kinds_list.append([view.candidates[idx].kind for idx in state.indices])
                meta.append(dict(
                    step=step,
                    phase=phase,
                    round_wind=int(view.round_wind),
                    live_wall=int(raw[1]),
                    gap=int(gap),
                    rank=int(rank),
                    is_leader=bool(leader == seat),
                    threat=bool(threat),
                    recorded_env_idx=int(choices[seat]),
                ))
        steps.append(choices)
        game.step(choices)
    require(game.env.mjai_log == trace['mjai_events'], f'Replay mismatch for seed={trace["seed"]}')
    return steps, states, positions, meta, kinds_list


def evaluate_ron_queries(trace, seat, steps, queries):
    """queries: dict[step -> set[env_action_index]]. Returns dict[(step, env_idx) -> bool]."""
    if not queries:
        return {}
    game = MatchAdapter(trace['seed'])
    results = {}
    for step, choices in enumerate(steps):
        if step in queries:
            require(set(choices) == {seat}, f'Unexpected simultaneous action at step {step}')
            for env_idx in sorted(queries[step]):
                results[(step, env_idx)] = legal_ron(game, seat, env_idx)
        game.step(choices)
    require(game.env.mjai_log == trace['mjai_events'], 'Clone affected replay')
    return results


def situation_tags(m, table, tenpai, margin_raw):
    tags = ['all', table]
    if m['phase'] < 4:
        tags.append('east')
    elif m['phase'] < 8:
        tags.append('south')
        if m['phase'] == 7:
            tags.append('south4')
    else:
        tags.append('west+')
    if m['round_wind'] == 1:
        tags.append('south_leading' if m['is_leader'] else 'south_chasing')
    tags.append('threat' if m['threat'] else 'quiet')
    tags.append('close' if m['gap'] <= 4000 else 'far')
    tags.append(f'rank_{m["rank"]}')
    tags.append('late' if m['live_wall'] <= 18 else 'early_mid')
    tags.append('tenpai' if tenpai else 'not_tenpai')
    if margin_raw < 0.5:
        tags.append('margin_low')
    elif margin_raw < 1.5:
        tags.append('margin_mid')
    else:
        tags.append('margin_high')
    return tags


def strength_weight_audit(model, variant):
    """L2 and per-dim RMS weight norms of strength[0] broken down by input group."""
    w = model.strength[0].weight.detach().cpu().numpy()  # (32, in_features)
    width = model.base.width
    slices = {
        'state': (0, 46),
        'backbone_context': (46, 46 + width),
        'hand_features': (46 + width, 46 + width + 6),
        'predictor_scores': (46 + width + 6, 46 + width + 15),
    }
    if variant == 'C':
        slices['margin'] = (46 + width + 15, 46 + width + 16)
    total_sq = float((w ** 2).sum())
    groups = {}
    for name, (lo, hi) in slices.items():
        sub = w[:, lo:hi]
        sq = float((sub ** 2).sum())
        dims = hi - lo
        groups[name] = dict(
            dims=dims,
            l2_norm=float(np.sqrt(sq)),
            rms_per_dim=float(np.sqrt(sq / max(dims, 1))),
            energy_share=float(sq / total_sq) if total_sq > 0 else 0.0,
        )
    # Also inspect individual hand_features dims and final layer norm
    hand_names = ('shanten', 'tenpai', 'ukeire', 'dora', 'reds', 'safe_fraction')
    lo_h = 46 + width
    hand_detail = {
        hname: float(np.sqrt((w[:, lo_h + idx] ** 2).sum()))
        for idx, hname in enumerate(hand_names)
    }
    return dict(
        in_features=int(w.shape[1]),
        total_l2_norm=float(np.sqrt(total_sq)),
        out_weight_l2=float(model.strength[-1].weight.detach().norm().item()),
        out_bias=float(model.strength[-1].bias.detach().item()),
        groups=groups,
        hand_feature_l2=hand_detail,
    )


@torch.inference_mode()
def analyze_single_run(variant, repeat, device, blocks_per_table=None):
    name = f'E7{variant}_r{repeat}'
    folder = E7_VS_E5 / name
    report = e.load(folder / 'report.json')
    selected = select_audited_blocks(report['games'], blocks_per_table=blocks_per_table)
    models, hashes = e7.load_models(repeat, variant)
    model = models['candidate'].to(device).eval()
    width = model.base.width

    # Pass 1: replay all selected games, collect compact tensors & metadata
    game_records = []
    all_ctx_s = []
    all_logits = []
    all_zw = []
    all_mask = []
    all_beta = []
    all_margin_raw = []
    all_margin_feat = []
    all_shanten = []
    all_tenpai = []
    all_safe = []
    all_weights = []
    all_prior = []
    all_meta = []  # per state dict

    # Per-game replay info kept for Pass 2 legal-ron verification
    replay_cache = []

    for row in selected:
        trace = e.load(folder / row['trace'])
        seat = row['players']['candidate']['seat']
        table = row['table']
        steps, states, positions, meta, kinds_list = replay_extract_states(trace, seat)
        g_start = len(all_meta)

        for offset, b in batches(states):
            tiles_t, state_t, actions_t, mask_t = [t.to(device) for t in b]
            logits, x = features(model.base, (tiles_t, state_t, actions_t, mask_t))
            scores = model.predictors(x, actions_t, mask_t)
            ctx = gate_features(state_t, tiles_t, x, scores, mask_t)
            w = model.mix(state_t, ctx, False, False)
            prior = model.prior(state_t)
            prior_b2 = fuse(logits, scores, mask_t, prior, model.scale, model.beta)
            fixed_b2 = fuse(logits, scores, mask_t, w, model.scale, model.beta)

            top2 = prior_b2.topk(2, dim=1).values
            margin_raw = (top2[:, 0] - top2[:, 1]).clamp_min(0.0)
            margin_feat = torch.log1p(margin_raw)

            if variant == 'C':
                ctx_s = torch.cat((ctx, margin_feat.unsqueeze(1)), dim=1)
            else:
                ctx_s = ctx
            beta = 4.0 * model.strength(ctx_s).sigmoid()
            z = (centered(scores, mask_t) / model.scale).clamp(-CLIP, CLIP)
            zw = (z * w[:, None]).sum(-1)
            mixed = (logits + beta * zw).masked_fill(~mask_t, -torch.inf)

            act_dyn = mixed.argmax(1).cpu().tolist()
            act_fix = fixed_b2.argmax(1).cpu().tolist()
            act_pri = prior_b2.argmax(1).cpu().tolist()

            hand_f = ctx[:, 46 + width:46 + width + 6].cpu().numpy()
            mixed_cpu = mixed.cpu().numpy()
            fixed_cpu = fixed_b2.cpu().numpy()
            prior_cpu = prior_b2.cpu().numpy()
            beta_cpu = beta.squeeze(1).cpu().numpy()
            mraw_cpu = margin_raw.cpu().numpy()
            mfeat_cpu = margin_feat.cpu().numpy()
            w_cpu = w.cpu().numpy()
            pri_cpu = prior.cpu().numpy()

            # Store for group/margin ablation
            all_ctx_s.append(ctx_s.cpu())
            # Pad logits/zw/mask to fixed max actions? Easier: keep per-batch list!
            all_logits.append(logits.cpu())
            all_zw.append(zw.cpu())
            all_mask.append(mask_t.cpu())

            for i in range(len(act_dyn)):
                idx_in_game = offset + i
                m = meta[idx_in_game]
                st = states[idx_in_game]
                kinds = kinds_list[idx_in_game]
                ad, af, ap = act_dyn[i], act_fix[i], act_pri[i]
                require(
                    st.indices[ad] == m['recorded_env_idx'],
                    f'Action mismatch {name} {row["trace"]} step={m["step"]}',
                )
                tenpai = bool(hand_f[i, 1] > 0.5)
                rec = dict(
                    game_idx=len(game_records),
                    seed=int(row['seed']),
                    seat=int(seat),
                    table=table,
                    step=m['step'],
                    phase=m['phase'],
                    round_wind=m['round_wind'],
                    live_wall=m['live_wall'],
                    gap=m['gap'],
                    rank=m['rank'],
                    is_leader=m['is_leader'],
                    threat=m['threat'],
                    shanten=float(hand_f[i, 0] * 8.0),
                    tenpai=tenpai,
                    safe_fraction=float(hand_f[i, 5]),
                    beta=float(beta_cpu[i]),
                    margin_raw=float(mraw_cpu[i]),
                    margin_feat=float(mfeat_cpu[i]),
                    weights=w_cpu[i].tolist(),
                    weight_l1_from_prior=float(np.abs(w_cpu[i] - pri_cpu[i]).sum()),
                    ad=ad, af=af, ap=ap,
                    env_ad=int(st.indices[ad]),
                    env_af=int(st.indices[af]),
                    env_ap=int(st.indices[ap]),
                    kind_ad=kinds[ad],
                    kind_af=kinds[af],
                    kind_ap=kinds[ap],
                    # Flip stats vs fixed_b2
                    flip_fix=bool(ad != af),
                    fix_deficit=float(fixed_cpu[i, af] - fixed_cpu[i, ad]) if ad != af else 0.0,
                    fix_lead=float(mixed_cpu[i, ad] - mixed_cpu[i, af]) if ad != af else 0.0,
                    # Flip stats vs prior_b2
                    flip_pri=bool(ad != ap),
                    pri_deficit=float(prior_cpu[i, ap] - prior_cpu[i, ad]) if ad != ap else 0.0,
                    pri_lead=float(mixed_cpu[i, ad] - mixed_cpu[i, ap]) if ad != ap else 0.0,
                    # Store indices & kinds for margin ablation if variant == 'C'
                    indices=list(st.indices) if variant == 'C' else None,
                    kinds=kinds if variant == 'C' else None,
                )
                all_meta.append(rec)
                all_beta.append(float(beta_cpu[i]))
                all_margin_raw.append(float(mraw_cpu[i]))
                all_margin_feat.append(float(mfeat_cpu[i]))
                all_shanten.append(float(hand_f[i, 0] * 8.0))
                all_tenpai.append(float(tenpai))
                all_safe.append(float(hand_f[i, 5]))
                all_weights.append(w_cpu[i])
                all_prior.append(pri_cpu[i])

        g_end = len(all_meta)
        game_records.append(dict(
            trace=row['trace'], seed=int(row['seed']), seat=int(seat), table=table,
            start=g_start, end=g_end,
        ))
        replay_cache.append((trace, seat, steps, g_start, g_end))

    N = len(all_meta)
    ctx_all = torch.cat(all_ctx_s, dim=0)  # (N, in_features)
    beta_all = np.asarray(all_beta, dtype=np.float64)
    mfeat_all = np.asarray(all_margin_feat, dtype=np.float64)

    # Helper to compute ablated beta & action indices from modified ctx_all
    def eval_modified_ctx(ctx_mod):
        betas_out = []
        acts_out = []
        cursor = 0
        for logits_b, zw_b, mask_b in zip(all_logits, all_zw, all_mask):
            bsz = len(logits_b)
            cm = ctx_mod[cursor:cursor + bsz].to(device)
            b_new = 4.0 * model.strength(cm).sigmoid()
            mixed_new = (logits_b.to(device) + b_new * zw_b.to(device)).masked_fill(~mask_b.to(device), -torch.inf)
            betas_out.append(b_new.squeeze(1).cpu().numpy())
            acts_out.extend(mixed_new.argmax(1).cpu().tolist())
            cursor += bsz
        return np.concatenate(betas_out, axis=0).astype(np.float64), acts_out

    # Feature-group mean-replacement ablation (all variants!)
    slices = {
        'state': (0, 46),
        'backbone_context': (46, 46 + width),
        'hand_features': (46 + width, 46 + width + 6),
        'predictor_scores': (46 + width + 6, 46 + width + 15),
    }
    if variant == 'C':
        slices['margin'] = (46 + width + 15, 46 + width + 16)
    ctx_mean = ctx_all.mean(dim=0, keepdim=True)
    group_ablation = {}
    for gname, (lo, hi) in slices.items():
        cm = ctx_all.clone()
        cm[:, lo:hi] = ctx_mean[:, lo:hi]
        b_new, acts_new = eval_modified_ctx(cm)
        diff = b_new - beta_all
        flips = sum(1 for i, a in enumerate(acts_new) if a != all_meta[i]['ad'])
        group_ablation[gname] = dict(
            dims=hi - lo,
            beta_delta_mean=float(diff.mean()),
            beta_mae=float(np.abs(diff).mean()),
            beta_rms=float(np.sqrt((diff ** 2).mean())),
            beta_max_abs=float(np.abs(diff).max()),
            beta_corr=pearson(beta_all, b_new),
            flips=flips,
            flip_rate=float(flips / N),
        )

    # E7C margin-specific interventions
    margin_interventions = {}
    intervention_acts = {}
    if variant == 'C':
        m_col = ctx_all[:, -1]
        m_med = float(np.median(mfeat_all))
        m_mean = float(np.mean(mfeat_all))
        p10, p90 = np.quantile(mfeat_all, [0.1, 0.9])
        rng = np.random.default_rng(20261209 + repeat)
        perm = torch.from_numpy(rng.permutation(N))

        mod_vectors = {
            'margin_zero': torch.zeros_like(m_col),
            'margin_median': torch.full_like(m_col, m_med),
            'margin_mean': torch.full_like(m_col, m_mean),
            'margin_shuffled': m_col[perm],
            'margin_inverted': torch.clamp(float(p90 + p10) - m_col, min=0.0),
        }
        for iname, vec in mod_vectors.items():
            cm = ctx_all.clone()
            cm[:, -1] = vec
            b_new, acts_new = eval_modified_ctx(cm)
            intervention_acts[iname] = (b_new, acts_new)

    # Pass 2: paired legal-ron queries for all flipped discard pairs (vs fixed_b2, vs prior_b2, and E7C margin interventions)
    for g_idx, (trace, seat, steps, g_start, g_end) in enumerate(replay_cache):
        queries = defaultdict(set)
        for idx in range(g_start, g_end):
            rec = all_meta[idx]
            step = rec['step']
            # vs fixed_b2
            if rec['flip_fix'] and rec['kind_ad'] == 'discard' and rec['kind_af'] == 'discard':
                queries[step].add(rec['env_ad'])
                queries[step].add(rec['env_af'])
            # vs prior_b2
            if rec['flip_pri'] and rec['kind_ad'] == 'discard' and rec['kind_ap'] == 'discard':
                queries[step].add(rec['env_ad'])
                queries[step].add(rec['env_ap'])
            # E7C margin interventions (only zero, median, shuffled for legal-ron)
            if variant == 'C':
                for iname in ('margin_zero', 'margin_median', 'margin_shuffled'):
                    _, acts_new = intervention_acts[iname]
                    a_new = acts_new[idx]
                    if a_new != rec['ad'] and rec['kind_ad'] == 'discard' and rec['kinds'][a_new] == 'discard':
                        queries[step].add(rec['env_ad'])
                        queries[step].add(int(rec['indices'][a_new]))
        ron_map = evaluate_ron_queries(trace, seat, steps, queries)
        for idx in range(g_start, g_end):
            rec = all_meta[idx]
            step = rec['step']
            if rec['flip_fix'] and rec['kind_ad'] == 'discard' and rec['kind_af'] == 'discard':
                rec['ron_fix_dyn'] = ron_map[(step, rec['env_ad'])]
                rec['ron_fix_ref'] = ron_map[(step, rec['env_af'])]
            if rec['flip_pri'] and rec['kind_ad'] == 'discard' and rec['kind_ap'] == 'discard':
                rec['ron_pri_dyn'] = ron_map[(step, rec['env_ad'])]
                rec['ron_pri_ref'] = ron_map[(step, rec['env_ap'])]
            if variant == 'C':
                rec['ron_int'] = {}
                for iname in ('margin_zero', 'margin_median', 'margin_shuffled'):
                    _, acts_new = intervention_acts[iname]
                    a_new = acts_new[idx]
                    if a_new != rec['ad'] and rec['kind_ad'] == 'discard' and rec['kinds'][a_new] == 'discard':
                        rec['ron_int'][iname] = (
                            ron_map[(step, rec['env_ad'])],
                            ron_map[(step, int(rec['indices'][a_new]))],
                        )

    # Aggregate situational summaries
    buckets = defaultdict(list)
    for idx, rec in enumerate(all_meta):
        tags = situation_tags(rec, rec['table'], rec['tenpai'], rec['margin_raw'])
        rec['tags'] = tags
        for tag in tags:
            buckets[tag].append(idx)

    def summarize_bucket(indices):
        if not indices:
            return dict(n=0)
        b_vals = [all_meta[i]['beta'] for i in indices]
        w_vals = np.asarray([all_meta[i]['weights'] for i in indices], dtype=np.float64)
        l1_vals = [all_meta[i]['weight_l1_from_prior'] for i in indices]
        m_vals = [all_meta[i]['margin_raw'] for i in indices]

        fix_flips = [all_meta[i] for i in indices if all_meta[i]['flip_fix']]
        pri_flips = [all_meta[i] for i in indices if all_meta[i]['flip_pri']]

        def flip_block(flips, ron_dyn_k, ron_ref_k, def_k, lead_k, ref_kind_k):
            paired = [r for r in flips if ron_dyn_k in r]
            trans = Counter(f'{r[ref_kind_k]}->{r["kind_ad"]}' for r in flips)
            return dict(
                flips=len(flips),
                flip_rate=float(len(flips) / len(indices)),
                flip_margin_q=quantiles([r['margin_raw'] for r in flips]),
                deficit_q=quantiles([r[def_k] for r in flips]),
                relative_shift_q=quantiles([r[def_k] + r[lead_k] for r in flips]),
                paired_discard_ron=len(paired),
                avoided_ron=sum(1 for r in paired if r[ron_ref_k] and not r[ron_dyn_k]),
                added_ron=sum(1 for r in paired if r[ron_dyn_k] and not r[ron_ref_k]),
                transitions=dict(trans),
            )

        b_arr = np.asarray(b_vals, dtype=np.float64)
        return dict(
            n=len(indices),
            beta_mean=float(b_arr.mean()),
            beta_std=float(b_arr.std()),
            beta_q=quantiles(b_vals),
            frac_beta_lt_1_5=float((b_arr < 1.5).mean()),
            frac_beta_gt_2_5=float((b_arr > 2.5).mean()),
            weights_mean=w_vals.mean(axis=0).tolist(),
            weight_l1_from_prior_mean=float(np.mean(l1_vals)),
            margin_raw_q=quantiles(m_vals),
            vs_fixed_b2=flip_block(fix_flips, 'ron_fix_dyn', 'ron_fix_ref', 'fix_deficit', 'fix_lead', 'kind_af'),
            vs_prior_b2=flip_block(pri_flips, 'ron_pri_dyn', 'ron_pri_ref', 'pri_deficit', 'pri_lead', 'kind_ap'),
        )

    situational = {tag: summarize_bucket(buckets.get(tag, [])) for tag in SITUATIONS}

    # Summarize E7C margin interventions overall & by key situations
    if variant == 'C':
        key_tags = ('all', 'margin_low', 'margin_mid', 'margin_high', 'threat', 'quiet',
                    'south_leading', 'south_chasing', 'close', 'far', 'south4')
        for iname in INTERVENTIONS:
            b_new, acts_new = intervention_acts[iname]
            diff = b_new - beta_all
            by_tag = {}
            for tag in key_tags:
                idxs = buckets.get(tag, [])
                if not idxs:
                    by_tag[tag] = dict(n=0)
                    continue
                d_sub = diff[idxs]
                flips_i = [i for i in idxs if acts_new[i] != all_meta[i]['ad']]
                trans = Counter(f'{all_meta[i]["kind_ad"]}->{all_meta[i]["kinds"][acts_new[i]]}' for i in flips_i)
                entry = dict(
                    n=len(idxs),
                    beta_delta_mean=float(d_sub.mean()),
                    beta_mae=float(np.abs(d_sub).mean()),
                    beta_max_abs=float(np.abs(d_sub).max()),
                    beta_corr=pearson(beta_all[idxs], b_new[idxs]),
                    flips=len(flips_i),
                    flip_rate=float(len(flips_i) / len(idxs)),
                    transitions=dict(trans),
                )
                if iname in ('margin_zero', 'margin_median', 'margin_shuffled'):
                    paired_ron = [all_meta[i]['ron_int'][iname] for i in flips_i if iname in all_meta[i]['ron_int']]
                    # full_ron = pair[0], ablated_ron = pair[1]
                    # avoided_by_margin: ablated deals in, full does not
                    # added_by_margin: full deals in, ablated does not
                    entry['paired_discard_ron'] = len(paired_ron)
                    entry['avoided_by_margin'] = sum(1 for fr, ar in paired_ron if ar and not fr)
                    entry['added_by_margin'] = sum(1 for fr, ar in paired_ron if fr and not ar)
                by_tag[tag] = entry
            margin_interventions[iname] = dict(
                overall=by_tag['all'],
                by_situation=by_tag,
            )

    # Correlations
    corrs = dict(
        beta_vs_margin_feat_pearson=pearson(beta_all, mfeat_all),
        beta_vs_margin_feat_spearman=spearman(beta_all, mfeat_all),
        beta_vs_threat=pearson(beta_all, [float(r['threat']) for r in all_meta]),
        beta_vs_live_wall=pearson(beta_all, [float(r['live_wall']) for r in all_meta]),
        beta_vs_phase=pearson(beta_all, [float(r['phase']) for r in all_meta]),
        beta_vs_rank=pearson(beta_all, [float(r['rank']) for r in all_meta]),
        beta_vs_gap=pearson(beta_all, [float(r['gap']) for r in all_meta]),
        beta_vs_shanten=pearson(beta_all, all_shanten),
        beta_vs_tenpai=pearson(beta_all, all_tenpai),
        beta_vs_safe_fraction=pearson(beta_all, all_safe),
    )

    # Per-wall-block sufficient statistics for stratified four-seat bootstrap across repeats!
    # Keyed by (table, seed) -> tag -> [n, beta_sum, fix_flips, pri_flips]
    block_stats = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0, 0]))
    boot_tags = (
        'all', 'south_leading', 'south_chasing', 'threat', 'quiet',
        'margin_low', 'margin_high', 'late', 'early_mid', 'tenpai', 'not_tenpai',
        'close', 'far', 'east', 'south', 'south4',
    )
    for rec in all_meta:
        bkey = f'{rec["table"]}|{rec["seed"]}'
        for tag in rec['tags']:
            if tag in boot_tags:
                s = block_stats[bkey][tag]
                s[0] += 1
                s[1] += rec['beta']
                s[2] += int(rec['flip_fix'])
                s[3] += int(rec['flip_pri'])

    result = dict(
        name=name,
        variant=variant,
        repeat=repeat,
        models=hashes,
        games_analyzed=len(selected),
        states_analyzed=N,
        margin_feat_summary=dict(
            mean=float(mfeat_all.mean()),
            median=float(np.median(mfeat_all)),
            std=float(mfeat_all.std()),
            q=quantiles(mfeat_all.tolist()),
        ),
        strength_weights=strength_weight_audit(model, variant),
        group_ablation=group_ablation,
        margin_interventions=margin_interventions if variant == 'C' else None,
        correlations=corrs,
        situational=situational,
        block_stats={bk: dict(v) for bk, v in block_stats.items()},
    )
    return result


def bootstrap_arm_contrasts(run_results, seed=20261209, n_boot=20000):
    """Stratified four-seat wall-block bootstrap across repeats & tables."""
    rng = np.random.default_rng(seed)
    contrasts = (
        ('south_chasing', 'south_leading'),
        ('threat', 'quiet'),
        ('margin_low', 'margin_high'),
        ('late', 'early_mid'),
        ('tenpai', 'not_tenpai'),
        ('close', 'far'),
        ('south', 'east'),
    )
    tags = sorted({t for pair in contrasts for t in pair} | {'all'})
    tag_idx = {t: i for i, t in enumerate(tags)}
    # totals shape: (n_boot + 1, len(tags), 4) -> [n, beta_sum, fix_flips, pri_flips]
    totals = np.zeros((n_boot + 1, len(tags), 4), dtype=np.float64)

    for res in run_results:
        by_table = defaultdict(list)
        for bkey, tmap in res['block_stats'].items():
            table = bkey.split('|', 1)[0]
            arr = np.zeros((len(tags), 4), dtype=np.float64)
            for t, vals in tmap.items():
                if t in tag_idx:
                    arr[tag_idx[t]] = vals
            by_table[table].append(arr)
        for table, blist in sorted(by_table.items()):
            blocks = np.stack(blist, axis=0)  # (B, T, 4)
            B = len(blocks)
            totals[0] += blocks.sum(axis=0)
            idx = rng.integers(B, size=(n_boot, B))
            # Accumulate in chunks to keep memory modest
            for start in range(0, n_boot, 2000):
                end = min(n_boot, start + 2000)
                totals[1 + start:1 + end] += blocks[idx[start:end]].sum(axis=1)

    n = np.maximum(totals[:, :, 0], 1e-12)
    beta_mean = totals[:, :, 1] / n
    fix_rate = totals[:, :, 2] / n
    pri_rate = totals[:, :, 3] / n

    out = {}
    for a, b in contrasts:
        ia, ib = tag_idx[a], tag_idx[b]
        entry = {}
        for metric_name, mat in (
            ('beta_mean', beta_mean),
            ('adaptive_flip_rate', fix_rate),
            ('total_flip_rate', pri_rate),
        ):
            diff = mat[:, ia] - mat[:, ib]
            entry[metric_name] = dict(
                val_a=float(mat[0, ia]),
                val_b=float(mat[0, ib]),
                delta=float(diff[0]),
                ci95=np.quantile(diff[1:], [0.025, 0.975]).tolist(),
            )
        out[f'{a}_minus_{b}'] = entry
    return out


def pool_arm_summary(run_results):
    """Pool counts & weighted means across the 3 repeats of one E7 arm."""
    pooled_sit = {}
    for tag in SITUATIONS:
        active = [r['situational'][tag] for r in run_results if r['situational'][tag].get('n', 0) > 0]
        n = sum(d['n'] for d in active)
        if n == 0:
            pooled_sit[tag] = dict(n=0)
            continue
        b_mean = sum(d['beta_mean'] * d['n'] for d in active) / n
        w_mean = (sum(np.asarray(d['weights_mean']) * d['n'] for d in active) / n).tolist()
        fix_flips = sum(d['vs_fixed_b2']['flips'] for d in active)
        pri_flips = sum(d['vs_prior_b2']['flips'] for d in active)
        fix_pair = sum(d['vs_fixed_b2']['paired_discard_ron'] for d in active)
        fix_av = sum(d['vs_fixed_b2']['avoided_ron'] for d in active)
        fix_ad = sum(d['vs_fixed_b2']['added_ron'] for d in active)
        pri_pair = sum(d['vs_prior_b2']['paired_discard_ron'] for d in active)
        pri_av = sum(d['vs_prior_b2']['avoided_ron'] for d in active)
        pri_ad = sum(d['vs_prior_b2']['added_ron'] for d in active)
        pooled_sit[tag] = dict(
            n=n,
            beta_mean=float(b_mean),
            beta_mean_by_repeat=[r['situational'][tag].get('beta_mean') for r in run_results],
            beta_std_by_repeat=[r['situational'][tag].get('beta_std') for r in run_results],
            weights_mean=w_mean,
            vs_fixed_b2=dict(
                flips=fix_flips, flip_rate=float(fix_flips / n),
                paired_discard_ron=fix_pair, avoided_ron=fix_av, added_ron=fix_ad,
            ),
            vs_prior_b2=dict(
                flips=pri_flips, flip_rate=float(pri_flips / n),
                paired_discard_ron=pri_pair, avoided_ron=pri_av, added_ron=pri_ad,
            ),
        )

    # Pool group ablation (mean across repeats)
    groups = list(run_results[0]['group_ablation'].keys())
    pooled_group = {}
    for g in groups:
        pooled_group[g] = dict(
            dims=run_results[0]['group_ablation'][g]['dims'],
            beta_mae_mean=float(np.mean([r['group_ablation'][g]['beta_mae'] for r in run_results])),
            beta_mae_by_repeat=[r['group_ablation'][g]['beta_mae'] for r in run_results],
            flip_rate_mean=float(np.mean([r['group_ablation'][g]['flip_rate'] for r in run_results])),
            flip_rate_by_repeat=[r['group_ablation'][g]['flip_rate'] for r in run_results],
        )

    pooled_margin = None
    if run_results[0]['margin_interventions'] is not None:
        pooled_margin = {}
        for iname in INTERVENTIONS:
            n_tot = sum(r['margin_interventions'][iname]['overall']['n'] for r in run_results)
            flips_tot = sum(r['margin_interventions'][iname]['overall']['flips'] for r in run_results)
            entry = dict(
                n=n_tot,
                flips=flips_tot,
                flip_rate=float(flips_tot / n_tot),
                flip_rate_by_repeat=[r['margin_interventions'][iname]['overall']['flip_rate'] for r in run_results],
                beta_mae_mean=float(np.mean([r['margin_interventions'][iname]['overall']['beta_mae'] for r in run_results])),
                beta_mae_by_repeat=[r['margin_interventions'][iname]['overall']['beta_mae'] for r in run_results],
                beta_delta_by_repeat=[r['margin_interventions'][iname]['overall']['beta_delta_mean'] for r in run_results],
            )
            if iname in ('margin_zero', 'margin_median', 'margin_shuffled'):
                entry['paired_discard_ron'] = sum(r['margin_interventions'][iname]['overall']['paired_discard_ron'] for r in run_results)
                entry['avoided_by_margin'] = sum(r['margin_interventions'][iname]['overall']['avoided_by_margin'] for r in run_results)
                entry['added_by_margin'] = sum(r['margin_interventions'][iname]['overall']['added_by_margin'] for r in run_results)
            pooled_margin[iname] = entry

    return dict(
        states_total=sum(r['states_analyzed'] for r in run_results),
        games_total=sum(r['games_analyzed'] for r in run_results),
        margin_feat_median_by_repeat=[r['margin_feat_summary']['median'] for r in run_results],
        correlations_by_repeat={r['name']: r['correlations'] for r in run_results},
        strength_weights_by_repeat={r['name']: r['strength_weights'] for r in run_results},
        group_ablation=pooled_group,
        margin_interventions=pooled_margin,
        situational=pooled_sit,
        bootstrap_contrasts=bootstrap_arm_contrasts(run_results),
    )


def run_e7_vs_e5(blocks_per_table, force):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sub_out = OUT / 'e7_vs_e5'
    sub_out.mkdir(parents=True, exist_ok=True)
    by_arm = {}
    for variant in 'ABC':
        runs = []
        for repeat in (1, 2, 3):
            name = f'E7{variant}_r{repeat}'
            dest = sub_out / f'{name}.json'
            if dest.exists() and not force:
                res = e.load(dest)
                print(f'[cached] {name}: states={res["states_analyzed"]}', flush=True)
            else:
                res = analyze_single_run(variant, repeat, device, blocks_per_table=blocks_per_table)
                e.atomic_json(dest, res)
                print(
                    f'[done] {name}: games={res["games_analyzed"]}, states={res["states_analyzed"]}, '
                    f'beta={res["situational"]["all"]["beta_mean"]:.3f}±{res["situational"]["all"]["beta_std"]:.3f}, '
                    f'fix_flip={res["situational"]["all"]["vs_fixed_b2"]["flip_rate"]:.4f}',
                    flush=True,
                )
            runs.append(res)
        by_arm[f'E7{variant}'] = pool_arm_summary(runs)

    summary = dict(
        script=e.sha(__file__),
        blocks_per_table=blocks_per_table,
        arms=by_arm,
    )
    e.atomic_json(sub_out / 'summary.json', summary)
    print(f'Saved summary: {sub_out / "summary.json"}', flush=True)


def pooled_paired_tournament_summary(folder_root, repeats=(1, 2, 3), n_boot=20000, seed=20261209):
    """Pool repeats of a paired tournament with stratified wall-cluster bootstrap 95% CI.

    - If all repeats share the exact same (table, seed) set (e.g. e7c_vs_e7b_512_v1),
      resamples wall seeds within each opponent-table stratum with all repeats on the
      same wall clustered together.
    - If repeats use mutually disjoint (table, seed) sets (e.g. e7c_margin_median_512_v1),
      resamples wall seeds within each (table, repeat) stratum.
    - Raises ValueError on partial seed overlap.
    """
    rng = np.random.default_rng(seed)
    per_repeat = {}
    all_rows_by_table = defaultdict(list)
    by_repeat_table_seed = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    repeat_key_sets = []

    for r in repeats:
        rep_path = folder_root / f'r{r}' / 'report.json'
        require(rep_path.exists(), f'Missing report: {rep_path}')
        rep = e.load(rep_path)
        per_repeat[f'r{r}'] = rep['summary']
        keys_r = set()
        for g in rep['games']:
            tbl, s = g['table'], int(g['seed'])
            by_repeat_table_seed[r][tbl][s].append(g)
            all_rows_by_table[tbl].append(g)
            keys_r.add((tbl, s))
        for tbl, smap in by_repeat_table_seed[r].items():
            for s, gs in smap.items():
                require(len(gs) == 4 and {x['seat'] for x in gs} == set(range(4)),
                        f'Incomplete block r{r} {tbl} {s}')
        repeat_key_sets.append(keys_r)

    all_equal = all(ks == repeat_key_sets[0] for ks in repeat_key_sets[1:])
    all_disjoint = all(
        repeat_key_sets[i].isdisjoint(repeat_key_sets[j])
        for i in range(len(repeat_key_sets))
        for j in range(i + 1, len(repeat_key_sets))
    )
    if len(repeats) == 1:
        design = 'stratified_by_table_single_repeat'
    elif all_equal:
        design = 'stratified_by_table_shared_wall_clusters'
    elif all_disjoint:
        design = 'stratified_by_table_and_repeat_disjoint_walls'
    else:
        raise ValueError('Partially overlapping wall seeds across repeats; refusing ambiguous bootstrap')

    # Cluster sufficient stats (11 cols):
    # [n_games, d_rank_sum, d_score_sum, d_1st_sum, d_4th_sum,
    #  c_wins, c_rounds, p_wins, p_rounds, c_deal_ins, p_deal_ins]
    def cluster_stats(games_list):
        c_p = [x['players']['candidate'] for x in games_list]
        p_p = [x['players']['parent'] for x in games_list]
        return np.array([
            float(len(games_list)),
            float(sum(c['rank'] - p['rank'] for c, p in zip(c_p, p_p))),
            float(sum(c['score'] - p['score'] for c, p in zip(c_p, p_p))),
            float(sum(int(c['rank'] == 1) - int(p['rank'] == 1) for c, p in zip(c_p, p_p))),
            float(sum(int(c['rank'] == 4) - int(p['rank'] == 4) for c, p in zip(c_p, p_p))),
            float(sum(c['wins'] for c in c_p)),
            float(sum(c['rounds'] for c in c_p)),
            float(sum(p['wins'] for p in p_p)),
            float(sum(p['rounds'] for p in p_p)),
            float(sum(c['deal_ins'] for c in c_p)),
            float(sum(p['deal_ins'] for p in p_p)),
        ], dtype=np.float64)

    tables = sorted(all_rows_by_table)
    # table -> list of stratum arrays (each shape (B, 11))
    table_strata = {}
    clusters_per_table = {}
    if all_equal:
        for tbl in tables:
            seeds_sorted = sorted(by_repeat_table_seed[repeats[0]][tbl])
            rows_c = []
            for s in seeds_sorted:
                combined = [g for r in repeats for g in by_repeat_table_seed[r][tbl][s]]
                rows_c.append(cluster_stats(combined))
            table_strata[tbl] = [np.stack(rows_c, axis=0)]
            clusters_per_table[tbl] = len(rows_c)
    else:
        for tbl in tables:
            strata = []
            for r in repeats:
                smap = by_repeat_table_seed[r][tbl]
                rows_c = [cluster_stats(smap[s]) for s in sorted(smap)]
                strata.append(np.stack(rows_c, axis=0))
            table_strata[tbl] = strata
            clusters_per_table[tbl] = sum(len(a) for a in strata)

    def resample_strata(arr_list):
        acc = np.zeros((n_boot + 1, 11), dtype=np.float64)
        for a in arr_list:
            B = len(a)
            acc[0] += a.sum(axis=0)
            idx = rng.integers(B, size=(n_boot, B))
            for start in range(0, n_boot, 2000):
                end = min(n_boot, start + 2000)
                acc[1 + start:1 + end] += a[idx[start:end]].sum(axis=1)
        return acc

    def totals_to_metrics(tot):
        n_g = np.maximum(tot[:, 0], 1e-12)
        c_rnd = np.maximum(tot[:, 6], 1e-12)
        p_rnd = np.maximum(tot[:, 8], 1e-12)
        series = {
            'mean_rank': tot[:, 1] / n_g,
            'mean_score': tot[:, 2] / n_g,
            'first_rate': tot[:, 3] / n_g,
            'last_rate': tot[:, 4] / n_g,
            'win_rate_per_round': tot[:, 5] / c_rnd - tot[:, 7] / p_rnd,
            'deal_in_rate_per_round': tot[:, 9] / c_rnd - tot[:, 10] / p_rnd,
        }
        return {
            nm: dict(delta=float(arr[0]), ci95=np.quantile(arr[1:], [0.025, 0.975]).tolist())
            for nm, arr in series.items()
        }

    table_totals = {tbl: resample_strata(table_strata[tbl]) for tbl in tables}
    overall_totals = sum(table_totals.values())
    overall_boot = totals_to_metrics(overall_totals)
    by_table_boot = {tbl: totals_to_metrics(tot) for tbl, tot in table_totals.items()}
    return dict(
        repeats=list(repeats),
        total_games=sum(len(v) for v in all_rows_by_table.values()),
        bootstrap_design=design,
        n_boot=n_boot,
        clusters_per_table=clusters_per_table,
        total_clusters=sum(clusters_per_table.values()),
        overall_candidate_minus_parent=overall_boot,
        by_table_candidate_minus_parent=by_table_boot,
        per_repeat=per_repeat,
    )


@torch.inference_mode()
def run_e7c_vs_e7b(blocks_per_table, force):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sub_out = OUT / 'e7c_vs_e7b'
    sub_out.mkdir(parents=True, exist_ok=True)
    tournament = pooled_paired_tournament_summary(E7C_VS_E7B)

    # Head-to-head shared-state comparison on audited games of E7C vs E7B
    h2h_runs = []
    for repeat in (1, 2, 3):
        dest = sub_out / f'h2h_r{repeat}.json'
        if dest.exists() and not force:
            h2h_runs.append(e.load(dest))
            print(f'[cached] h2h_r{repeat}', flush=True)
            continue
        folder = E7C_VS_E7B / f'r{repeat}'
        rep = e.load(folder / 'report.json')
        selected = select_audited_blocks(rep['games'], blocks_per_table=blocks_per_table)
        mc_d, ch = e7.load_models(repeat, 'C')
        mb_d, bh = e7.load_models(repeat, 'B')
        mc = mc_d['candidate'].to(device).eval()
        mb = mb_d['candidate'].to(device).eval()

        records = []
        replay_cache = []
        for row in selected:
            trace = e.load(folder / row['trace'])
            seat = row['players']['candidate']['seat']
            table = row['table']
            steps, states, positions, meta, kinds_list = replay_extract_states(trace, seat)
            g_start = len(records)
            for offset, b in batches(states):
                tiles_t, state_t, actions_t, mask_t = [t.to(device) for t in b]
                mix_c, w_c, sc_c, base_c, beta_c = mc.compute(tiles_t, state_t, actions_t, mask_t)
                mix_b, w_b, sc_b, base_b, beta_b = mb.compute(tiles_t, state_t, actions_t, mask_t)
                # Margin from E7C's fixed-beta prior
                prior_b2 = fuse(base_c, sc_c, mask_t, mc.prior(state_t), mc.scale, mc.beta)
                top2 = prior_b2.topk(2, dim=1).values
                margin_raw = (top2[:, 0] - top2[:, 1]).clamp_min(0.0).cpu().numpy()
                # Hand tenpai
                ctx_c = gate_features(state_t, tiles_t, features(mc.base, (tiles_t, state_t, actions_t, mask_t))[1], sc_c, mask_t)
                tenpai_arr = (ctx_c[:, 46 + mc.base.width + 1] > 0.5).cpu().numpy()

                ac_l = mix_c.argmax(1).cpu().tolist()
                ab_l = mix_b.argmax(1).cpu().tolist()
                bc_l = beta_c.squeeze(1).cpu().numpy()
                bb_l = beta_b.squeeze(1).cpu().numpy()
                for i in range(len(ac_l)):
                    idx_g = offset + i
                    m = meta[idx_g]
                    st = states[idx_g]
                    kinds = kinds_list[idx_g]
                    ac, ab = ac_l[i], ab_l[i]
                    require(st.indices[ac] == m['recorded_env_idx'], f'H2H action mismatch r{repeat}')
                    tags = situation_tags(m, table, bool(tenpai_arr[i]), float(margin_raw[i]))
                    records.append(dict(
                        step=m['step'], tags=tags,
                        beta_c=float(bc_l[i]), beta_b=float(bb_l[i]),
                        margin_raw=float(margin_raw[i]),
                        changed=bool(ac != ab),
                        kind_c=kinds[ac], kind_b=kinds[ab],
                        env_c=int(st.indices[ac]), env_b=int(st.indices[ab]),
                    ))
            replay_cache.append((trace, seat, steps, g_start, len(records)))

        for trace, seat, steps, g_start, g_end in replay_cache:
            queries = defaultdict(set)
            for idx in range(g_start, g_end):
                r = records[idx]
                if r['changed'] and r['kind_c'] == 'discard' and r['kind_b'] == 'discard':
                    queries[r['step']].add(r['env_c'])
                    queries[r['step']].add(r['env_b'])
            ron_map = evaluate_ron_queries(trace, seat, steps, queries)
            for idx in range(g_start, g_end):
                r = records[idx]
                if r['changed'] and r['kind_c'] == 'discard' and r['kind_b'] == 'discard':
                    r['ron_c'] = ron_map[(r['step'], r['env_c'])]
                    r['ron_b'] = ron_map[(r['step'], r['env_b'])]

        by_sit = {}
        for tag in SITUATIONS:
            sub = [r for r in records if tag in r['tags']]
            if not sub:
                by_sit[tag] = dict(n=0)
                continue
            flips = [r for r in sub if r['changed']]
            paired = [r for r in flips if 'ron_c' in r]
            bc = np.asarray([r['beta_c'] for r in sub])
            bb = np.asarray([r['beta_b'] for r in sub])
            by_sit[tag] = dict(
                n=len(sub),
                beta_c_mean=float(bc.mean()), beta_c_std=float(bc.std()),
                beta_b_mean=float(bb.mean()), beta_b_std=float(bb.std()),
                beta_diff_mean=float((bc - bb).mean()),
                flips=len(flips), flip_rate=float(len(flips) / len(sub)),
                paired_discard_ron=len(paired),
                avoided_by_e7c=sum(1 for r in paired if r['ron_b'] and not r['ron_c']),
                added_by_e7c=sum(1 for r in paired if r['ron_c'] and not r['ron_b']),
                transitions=dict(Counter(f'{r["kind_b"]}->{r["kind_c"]}' for r in flips)),
            )
        res = dict(
            repeat=repeat,
            models=dict(E7C=ch['candidate'], E7B=bh['candidate']),
            games_analyzed=len(selected),
            states_analyzed=len(records),
            situational=by_sit,
        )
        e.atomic_json(dest, res)
        h2h_runs.append(res)
        print(f'[done] h2h_r{repeat}: states={len(records)}, flip_rate={by_sit["all"]["flip_rate"]:.4f}', flush=True)

    # Pool H2H situational
    pooled_h2h = {}
    for tag in SITUATIONS:
        active = [r['situational'][tag] for r in h2h_runs if r['situational'][tag].get('n', 0) > 0]
        n = sum(d['n'] for d in active)
        if not n:
            pooled_h2h[tag] = dict(n=0)
            continue
        flips = sum(d['flips'] for d in active)
        paired = sum(d['paired_discard_ron'] for d in active)
        av = sum(d['avoided_by_e7c'] for d in active)
        ad = sum(d['added_by_e7c'] for d in active)
        pooled_h2h[tag] = dict(
            n=n,
            beta_c_mean=float(sum(d['beta_c_mean'] * d['n'] for d in active) / n),
            beta_b_mean=float(sum(d['beta_b_mean'] * d['n'] for d in active) / n),
            flips=flips, flip_rate=float(flips / n),
            paired_discard_ron=paired, avoided_by_e7c=av, added_by_e7c=ad,
        )

    out_summary = dict(
        script=e.sha(__file__),
        tournament=tournament,
        head_to_head_pooled=pooled_h2h,
        head_to_head_by_repeat={f'r{r["repeat"]}': r for r in h2h_runs},
    )
    e.atomic_json(sub_out / 'summary.json', out_summary)
    print(f'Saved E7C vs E7B summary: {sub_out / "summary.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('e7_vs_e5', 'e7c_vs_e7b', 'all'), default='e7_vs_e5')
    parser.add_argument('--blocks-per-table', type=int, default=4,
                        help='4-seat audited wall blocks per table per run (max 4 = 64 games/run)')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode in ('e7_vs_e5', 'all'):
        run_e7_vs_e5(args.blocks_per_table, args.force)
    if args.mode in ('e7c_vs_e7b', 'all'):
        run_e7c_vs_e7b(args.blocks_per_table, args.force)


if __name__ == '__main__':
    main()
