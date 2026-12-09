"""Recompute Table II intervals from paired games and draw the 300 dpi Fig. 4."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BOOTSTRAPS = 20_000
REPEATS = (1, 2, 3)
ARMS = ('E7A', 'E7B', 'E7C')
LABELS = ('E7A − E5', 'E7B − E5', 'E7C − E5', 'E7C − E7B',
          'Intact − med.')
METRICS = ('mean_rank', 'mean_score', 'deal_in_rate_per_round')
OFFLINE = Path('e7_behavior_margin_v1/e7_vs_e5')
HEAD = Path('e7_behavior_margin_v1/e7c_vs_e7b/summary.json')
ONLINE = Path('e7c_margin_median_512_v1')
FORMAL = Path('e7_vs_e5_512_v1/formal')


def read(root, file):
    return json.loads((root / file).read_bytes())


def wall_blocks(report):
    games = report['games']
    walls = defaultdict(dict)
    for game in games:
        key = game['table'], game['seed']
        assert game['seat'] not in walls[key]
        walls[key][game['seat']] = game['players']
    assert len(games) == 512 and len(walls) == 128
    assert set(report['manifest']['seeds']) == {seed for _, seed in walls}
    assert set(Counter(table for table, _ in walls).values()) == {32}
    assert all(set(seats) == set(range(4)) for seats in walls.values())
    assert all(player['replay_verified'] for game in games
               for player in game['players'].values())
    return walls


def sufficient_statistics(players):
    c, p = players['candidate'], players['parent']
    return np.array([1, c['rank'] - p['rank'], c['score'] - p['score'],
                     c['rounds'], p['rounds'], c['deal_ins'], p['deal_ins']])


def paired_summary(reports, shared):
    blocks = [wall_blocks(report) for report in reports]
    if shared:
        assert all(set(block) == set(blocks[0]) for block in blocks)
    else:
        assert all(set(a).isdisjoint(b) for a, b in combinations(blocks, 2))
        seed_sets = [set(report['manifest']['seeds']) for report in reports]
        assert all(a.isdisjoint(b) for a, b in combinations(seed_sets, 2))
    strata = defaultdict(dict)
    for repeat, block in enumerate(blocks):
        for (table, seed), seats in block.items():
            stratum = (table,) if shared else (table, repeat)
            totals = sum(sufficient_statistics(seat) for seat in seats.values())
            strata[stratum][seed] = strata[stratum].get(seed, 0) + totals
    rng = np.random.default_rng(20261209)
    aggregate = np.zeros((BOOTSTRAPS + 1, 7), dtype=np.int64)
    for key in sorted(strata):
        matrix = np.stack([strata[key][seed] for seed in sorted(strata[key])])
        aggregate[0] += matrix.sum(axis=0)
        n = len(matrix)
        idx = rng.integers(n, size=(BOOTSTRAPS, n))
        for start in range(0, BOOTSTRAPS, 2000):
            stop = min(start + 2000, BOOTSTRAPS)
            aggregate[1 + start:1 + stop] += matrix[idx[start:stop]].sum(axis=1)
    n, rank, score, cr, pr, cd, pd = aggregate.T
    series = (rank / n, score / n, cd / cr - pd / pr)
    return dict(n=int(n[0]), clusters=sum(map(len, strata.values())), shared=shared,
                metrics={metric: {'delta': float(values[0]),
                                  'ci95': np.quantile(values[1:], [.025, .975]).tolist()}
                         for metric, values in zip(METRICS, series)})


def results(root):
    status = (root / 'e7_followup_queue_status.txt').read_text(encoding='utf-8-sig')
    assert 'all e7 followup tasks completed successfully' in status
    formal = {arm: [read(root, FORMAL / f'{arm}_r{r}/report.json') for r in REPEATS]
              for arm in ARMS}
    for idx in range(len(REPEATS)):
        assert len({reports[idx]['manifest']['models']['parent']
                    for reports in formal.values()}) == 1
    rows = [paired_summary(formal[arm], shared=False) for arm in ARMS]
    head_reports = [read(root, f'e7c_vs_e7b_512_v1/r{r}/report.json') for r in REPEATS]
    online_reports = [read(root, ONLINE / f'r{r}/report.json') for r in REPEATS]
    shared_summary = read(root, HEAD)['tournament']
    online_summary = read(root, ONLINE / 'summary.json')
    expected_designs = ('stratified_by_table_shared_wall_clusters',
                        'stratified_by_table_and_repeat_disjoint_walls')
    for idx, (reports, summary) in enumerate(zip(
            (head_reports, online_reports), (shared_summary, online_summary))):
        row = paired_summary(reports, shared=(idx == 0))
        assert summary['bootstrap_design'] == expected_designs[idx]
        assert summary['n_boot'] == BOOTSTRAPS
        assert row['n'] == summary['total_games']
        assert row['clusters'] == summary['total_clusters']
        for metric, values in row['metrics'].items():
            expected = summary['overall_candidate_minus_parent'][metric]
            np.testing.assert_allclose([values['delta'], *values['ci95']],
                                       [expected['delta'], *expected['ci95']],
                                       rtol=0, atol=1e-12)
        for r, rep in zip(REPEATS, reports):
            assert summary['per_repeat'][f'r{r}'] == rep['summary']
        rows.append(row)
    offline = read(root, OFFLINE / 'summary.json')['arms']
    for r, head, online in zip(REPEATS, head_reports, online_reports):
        h = head['manifest']['models']
        o = online['manifest']['models']
        assert h['candidate_E7C'] == formal['E7C'][r - 1]['manifest']['models']['candidate']
        assert h['parent_E7B'] == formal['E7B'][r - 1]['manifest']['models']['candidate']
        assert o['candidate_E7C_intact'] == o['parent_E7C_margin_ablated'] == h['candidate_E7C']
        assert o['ablation_mode'] == 'median'
        assert o['margin_value'] == offline['E7C']['margin_feat_median_by_repeat'][r - 1]
    return rows, offline


def draw(rows, offline, output):
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 12.0,
        'axes.titlesize': 13.0,
        'axes.labelsize': 12.0,
        'xtick.labelsize': 10.8,
        'ytick.labelsize': 11.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': False,
        'axes.edgecolor': '#a0acb4',
        'axes.linewidth': 1.0,
        'xtick.color': '#111111',
        'ytick.color': '#111111',
        'text.color': '#111111',
        'axes.labelcolor': '#111111',
    })
    # Exact palette sampled from Figs. 1-3:
    # Fig. 1 slate (#4c606c) and deep teal (#106078); Fig. 3 slate (#3c6074) and warm ochre (#bc9c64)
    slate_err, teal_err = '#4c606c', '#106078'
    threat_col, shanten_col = '#3c6074', '#bc9c64'
    grid_col, zero_col = '#d8dce4', '#58606c'

    # Rendered at 7.1 x 3.05 in (300 dpi) -> embedded at 3.45 x 1.48 in in IEEE single column
    fig, (rank_ax, corr_ax) = plt.subplots(
        1, 2, figsize=(7.1, 3.05), gridspec_kw={'width_ratios': [1.10, 1.0]}
    )
    fig.subplots_adjust(top=0.87, bottom=0.32, left=0.185, right=0.985, wspace=0.26)

    # Panel (a): exact Fig. 1 forest-plot grammar (solid zero line, capped bars, no left spine)
    rank_ax.set_title('(a) Tournament contrasts', loc='center', fontweight='normal', pad=8)
    rank_ax.axvline(0, color=zero_col, lw=1.0, zorder=1)
    rank_ax.grid(axis='x', color=grid_col, lw=0.8, zorder=0)
    for y, row in enumerate(rows):
        metric = row['metrics']['mean_rank']
        delta = metric['delta']
        lo, hi = metric['ci95']
        is_within = (y == len(rows) - 1)
        col = teal_err if is_within else slate_err
        marker = 'D' if is_within else 'o'
        ms = 5.4 if is_within else 5.8
        rank_ax.errorbar(
            delta, y, xerr=[[delta - lo], [hi - delta]],
            fmt=marker, color=col, ecolor=col,
            elinewidth=2.1, capsize=3.4, capthick=1.6, markersize=ms, zorder=3,
        )
    rank_ax.set_yticks(range(len(rows)), LABELS)
    rank_ax.set_ylim(len(rows) - 0.45, -0.55)
    rank_ax.set_xlim(-0.112, 0.112)
    rank_ax.set_xticks([-0.10, -0.05, 0.0, 0.05, 0.10], ['−0.10', '−0.05', '0', '+0.05', '+0.10'])
    rank_ax.set_xlabel('Mean rank difference', labelpad=7)
    rank_ax.tick_params(axis='both', length=0, pad=5)

    # Panel (b): compact 3-row arm grouping (3 repeats tightly stacked per arm, no point overlap)
    corr_ax.set_title('(b) Strength correlations', loc='center', fontweight='normal', pad=8)
    corr_ax.axvline(0, color=zero_col, lw=1.0, zorder=1)
    corr_ax.grid(axis='x', color=grid_col, lw=0.8, zorder=0)
    offsets = (-0.25, 0.0, 0.25)
    for arm_idx, arm in enumerate(ARMS):
        for r_idx, r in enumerate(REPEATS):
            yc = arm_idx + offsets[r_idx]
            c_dict = offline[arm]['correlations_by_repeat'][f'{arm}_r{r}']
            corr_ax.plot(
                c_dict['beta_vs_threat'], yc - 0.045, 'o', color=threat_col,
                markersize=5.4, markeredgewidth=0.5, markeredgecolor='white',
                label='Riichi threat' if (arm_idx == 0 and r_idx == 0) else None, zorder=3,
            )
            corr_ax.plot(
                c_dict['beta_vs_shanten'], yc + 0.045, 's', color=shanten_col,
                markersize=5.1, markeredgewidth=0.5, markeredgecolor='white',
                label='Shanten' if (arm_idx == 0 and r_idx == 0) else None, zorder=4,
            )
    for div in (0.5, 1.5):
        corr_ax.axhline(div, color='#e4e7ec', lw=0.8, zorder=0)
    corr_ax.set_yticks(range(len(ARMS)), ARMS)
    corr_ax.set_ylim(len(ARMS) - 0.48, -0.52)
    corr_ax.set_xlim(-0.72, 0.72)
    corr_ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6], ['−0.6', '−0.3', '0', '+0.3', '+0.6'])
    corr_ax.set_xlabel('Pearson correlation with β', labelpad=7)
    corr_ax.tick_params(axis='both', length=0, pad=5)
    corr_ax.legend(
        frameon=False, fontsize=11.0, ncol=2, loc='upper center',
        bbox_to_anchor=(0.48, -0.33), borderaxespad=0,
        handletextpad=0.35, columnspacing=1.2,
    )
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('diagnostics', type=Path)
    parser.add_argument('--output', type=Path, default=Path('Fig4_E7.png'))
    args = parser.parse_args()
    rows, offline = results(args.diagnostics)
    draw(rows, offline, args.output)
    print(json.dumps(dict(zip(LABELS, rows)), indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()

