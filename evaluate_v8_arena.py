"""v8 Whole-Game Shared-Wall Pareto & Multi-Opponent Generalization Arena (with Atomic Resume).

Addresses Hard Targets A, B, and C with publication-grade rigor:
  1. Multi-Opponent Generalization Tables (``--table``):
     - ``mortal_3x``      : 1 evaluated seat vs 3 x Mortal v4 Deep-RL agents (supports
                            ``--mortal-weights <path>`` for plug-and-play full-strength Mortal);
     - ``strong_hetero``  : 1 evaluated seat vs 3 distinct AI paradigms:
                            {Mortal v4 (RL), Manue (Statistical EV & Danger-Tree), Kobalab};
     - ``v7_sys1_80_3x``  : 1 evaluated seat vs 3 x ``V7-Sys1-Full5000g`` (80.11% 10.28M-param
                            Phoenix Causal Transformer), directly testing whether V8 breaks
                            the 80.11% supervised imitation ceiling against strong neural peers;
     - ``manue_3x``       : 1 evaluated seat vs 3 x Manue Tenhou AI.
  2. Atomic Per-Seed Checkpointing (``arena_progress.json``):
     - Safe interruption and ``--resume`` across 64 or 128 confirmation seeds (256-512 matches/arm).
  3. Statistical & Systems Reporting:
     - 20,000-draw paired bootstrap 95% CIs clustered by shared wall seed (4 rotated seats/cluster);
     - End-to-end latency quantiles (mean, P50, P90, P95, P99), actual ``sim_steps`` budget ratio,
       stage stopping breakdown ``E[K]``, and ``action_match_failure_rate``.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import torch

import env_adapter  # noqa: F401
from env_adapter import ENGINE_VERSION, MatchAdapter, RULE_FLAGS, public_history
from evaluate_external_mortal import summarize
from evaluate_v7_pareto import paired_seed_bootstrap
from external_opponents import NodeOpponent
from mortal_bridge import MortalBridge
import mortal_bridge
from play_match import match_result
from v7_features import encode_v7
from v7_mibs import MIBSConfig, V7MIBSAgent
from v8_fast_inference import V8FastSystem1Agent
from v8_micro_rollout import LockstepHybridRolloutController
from v8_sequential_mibs import SequentialMIBSConfig, V8SequentialMIBSAgent
from v8_phase5_resume import file_identity, load_progress, match_rng, policy_identity, resume_manifest, write_json_atomic

ROOT = Path(__file__).resolve().parent
DEFAULT_MORTAL_WEIGHTS = ROOT / 'external_models' / 'mortal' / 'mortal.pth'


def configure_mortal_weights(weights_path: Path | None) -> dict:
    """Optionally hot-load custom/full-strength Mortal v4 weights into mortal_bot.model."""
    target = Path(weights_path) if weights_path is not None else DEFAULT_MORTAL_WEIGHTS
    if not target.is_file():
        raise FileNotFoundError(f'Mortal weights not found: {target}')
    signature = file_identity(target)
    raw = torch.load(target, map_location='cpu', weights_only=False)
    cfg = raw['config']
    ver = int(cfg['control']['version'])
    if ver != 4:
        raise ValueError(f'Expected Mortal v4 weights, got version {ver}: {target}')
    if target.resolve() != DEFAULT_MORTAL_WEIGHTS.resolve():
        # MortalBridge and its speculative reach Bot both use this actual cached engine.
        model = mortal_bridge.mortal_bot.model
        res = cfg['resnet']
        brain = model.Brain(version=ver, conv_channels=int(res['conv_channels']),
                            num_blocks=int(res['num_blocks'])).eval()
        dqn = model.DQN(version=ver).eval()
        brain.load_state_dict(raw['mortal'])
        dqn.load_state_dict(raw['current_dqn'])
        model._engine = model.MortalEngine(
            brain, dqn, is_oracle=False, version=ver,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
            enable_amp=False, enable_quick_eval=False, enable_rule_based_agari_guard=True,
            name='mortal',
        )
    return {**signature, 'config': cfg}


class _StatelessV7PeerOpponent:
    """Zero-leakage stateless 80.11% V7-Sys1 opponent sharing a frozen GPU runner."""
    def __init__(self, shared_sys1: V8FastSystem1Agent):
        self._runner = shared_sys1.runner

    def choose(self, view, mjai_log) -> int:
        enc = encode_v7(view, full_public_events=public_history(mjai_log))
        return self._runner.infer_system1(enc).chosen_index


class OpponentTableFactory:
    """Creates the 3 non-evaluated opponents for each rotated match cleanly."""
    def __init__(self, table_kind: str, ref_checkpoint: Path):
        self.table_kind = table_kind
        self._node_pool: dict[tuple[str, int], NodeOpponent] = {}
        self._shared_v7 = (
            V8FastSystem1Agent(ref_checkpoint, precision='fp16')
            if table_kind == 'v7_sys1_80_3x' else None
        )

    def _get_node(self, engine_name: str, pid: int) -> NodeOpponent:
        key = (engine_name, pid)
        if key not in self._node_pool:
            self._node_pool[key] = NodeOpponent(engine_name)
        opp = self._node_pool[key]
        opp.reset()
        return opp

    def make_opponents(self, eval_seat: int) -> dict[int, object]:
        other_seats = [(eval_seat + off) % 4 for off in (1, 2, 3)]
        if self.table_kind == 'mortal_3x':
            return {p: MortalBridge(p) for p in other_seats}
        if self.table_kind == 'manue_3x':
            return {p: self._get_node('manue', p) for p in other_seats}
        if self.table_kind == 'v7_sys1_80_3x':
            return {p: _StatelessV7PeerOpponent(self._shared_v7) for p in other_seats}
        if self.table_kind == 'strong_hetero':
            # Relative +1 = Mortal v4 (Deep-RL), +2 = Manue (Statistical EV/Danger-Tree), +3 = Kobalab
            p1, p2, p3 = other_seats
            return {
                p1: MortalBridge(p1),
                p2: self._get_node('manue', p2),
                p3: self._get_node('kobalab', p3),
            }
        raise ValueError(f'Unknown table_kind: {self.table_kind}')


def build_arena_arm(arm_name: str, checkpoint: Path, micro_ckpt: Path | None,
                    random_rate: float = 0.13):
    has_micro = (micro_ckpt is not None and Path(micro_ckpt).is_file())
    ctrl = LockstepHybridRolloutController(micro_ckpt, k_neural_plies=4, precision='fp16') if has_micro else None

    if arm_name == 'v8_sys1':
        cfg = SequentialMIBSConfig(mode='never')
        return V8SequentialMIBSAgent(checkpoint, cfg, precision='fp16'), asdict(cfg)
    if arm_name == 'v8_seq_voi':
        cfg = SequentialMIBSConfig(mode='mibs', gating_mode='voi', tau_voi=0.0108,
                                   particle_schedule=(4, 12, 32), bound_type='sequential_t', fwer_alpha=0.10)
        return V8SequentialMIBSAgent(checkpoint, cfg, precision='fp16', rollout_controller=ctrl), asdict(cfg)
    if arm_name == 'v8_seq_margin':
        cfg = SequentialMIBSConfig(mode='mibs', gating_mode='margin_threat', tau_margin=0.35,
                                   tau_margin_threat=0.60, particle_schedule=(4, 12, 32),
                                   bound_type='sequential_t', fwer_alpha=0.10)
        return V8SequentialMIBSAgent(checkpoint, cfg, precision='fp16', rollout_controller=ctrl), asdict(cfg)
    if arm_name == 'v8_fixed_k16':
        cfg = SequentialMIBSConfig(mode='mibs', gating_mode='voi', tau_voi=0.0108,
                                   particle_schedule=(16,), bound_type='sequential_t', fwer_alpha=0.10)
        return V8SequentialMIBSAgent(checkpoint, cfg, precision='fp16', rollout_controller=ctrl), asdict(cfg)
    if arm_name == 'v8_random_matched':
        cfg = SequentialMIBSConfig(mode='random', random_rate=random_rate,
                                   particle_schedule=(4, 12, 32), bound_type='sequential_t', fwer_alpha=0.10)
        return V8SequentialMIBSAgent(checkpoint, cfg, precision='fp16', rollout_controller=ctrl), asdict(cfg)
    if arm_name == 'v7_mibs_legacy':
        cfg = MIBSConfig(mode='mibs')
        return V7MIBSAgent(checkpoint, cfg), asdict(cfg)
    raise ValueError(f'Unknown arena arm: {arm_name}')


def run_resumable_arm(
    arm_name: str,
    checkpoint: Path,
    micro_ckpt: Path | None,
    table_factory: OpponentTableFactory,
    seeds: list[int],
    progress_store: dict,
    prog_path: Path,
    *,
    random_rate: float = 0.13,
) -> dict:
    agent, cfg_dict = build_arena_arm(arm_name, checkpoint, micro_ckpt, random_rate=random_rate)
    arm_state = progress_store.setdefault('arms', {}).setdefault(arm_name, {
        'config': cfg_dict,
        'done_seeds': [],
        'games': [],
        'latencies_ms': [],
        'counters': {
            'total_decisions': 0, 'multi_option_decisions': 0, 'triggered': 0, 'flips': 0,
            'noise_gated_flips': 0, 'sim_steps': 0, 'leaf_evals': 0, 'particles_drawn': 0,
            'match_attempts': 0, 'match_failures': 0, 'sys1_ms': 0.0, 'search_ms': 0.0,
        },
    })
    done_set = set(arm_state['done_seeds'])
    t0 = time.perf_counter()

    for s_idx, seed in enumerate(seeds, start=1):
        if seed in done_set:
            continue
        st = agent.stats
        d0, m0, tr0, fl0 = st.total_decisions, st.multi_option_decisions, st.triggered, st.flips
        ng0, ss0, le0 = st.noise_gated_flips, st.sim_steps, st.leaf_evals
        att0, mf0 = st.action_match_attempts, st.action_match_failures
        s1_0, sr_0 = st.system1_ms, st.search_ms
        pd0 = getattr(st, 'total_particles_drawn', 0)
        lat_len0 = len(st.decision_latencies_ms)

        for seat in range(4):
            game = MatchAdapter(seed)
            agent.reset_match(seat)
            agent.rng = match_rng(agent.cfg.seed, seed, seat, 0)
            opps = table_factory.make_opponents(seat)
            while not game.env.done():
                if game.steps >= 20000:
                    raise RuntimeError('Match exceeded 20,000 steps')
                views = game.views()
                log = game.env.mjai_log
                choices = {
                    pid: (agent.choose(view, log) if pid == seat else opps[pid].choose(view, log))
                    for pid, view in views.items()
                }
                game.step(choices)
            res = match_result(game)
            arm_state['games'].append({
                'seed': seed, 'seat': seat, 'rank': res['ranks'][seat],
                'score': res['scores'][seat], 'rounds': res['rounds'],
                'wins': res['wins'][seat], 'deal_ins': res['deal_in_rounds'][seat],
            })

        c = arm_state['counters']
        c['total_decisions'] += (st.total_decisions - d0)
        c['multi_option_decisions'] += (st.multi_option_decisions - m0)
        c['triggered'] += (st.triggered - tr0)
        c['flips'] += (st.flips - fl0)
        c['noise_gated_flips'] += (st.noise_gated_flips - ng0)
        c['sim_steps'] += (st.sim_steps - ss0)
        c['leaf_evals'] += (st.leaf_evals - le0)
        c['particles_drawn'] += (
            getattr(st, 'total_particles_drawn', 0) - pd0
            if hasattr(st, 'total_particles_drawn')
            else (st.triggered - tr0) * getattr(agent.cfg, 'num_particles', 16)
        )
        c['match_attempts'] += (st.action_match_attempts - att0)
        c['match_failures'] += (st.action_match_failures - mf0)
        c['sys1_ms'] += (st.system1_ms - s1_0)
        c['search_ms'] += (st.search_ms - sr_0)
        arm_state['latencies_ms'].extend(round(x, 4) for x in st.decision_latencies_ms[lat_len0:])

        arm_state['done_seeds'].append(seed)
        done_set.add(seed)
        write_json_atomic(prog_path, progress_store)
        cur_sum = summarize(arm_state['games'])
        print(
            f"[{arm_name} seed {s_idx}/{len(seeds)} ({seed})] "
            f"rank={cur_sum['mean_rank']:.3f} score={cur_sum['mean_score']:.0f} "
            f"win={cur_sum['win_rate_per_round']:.1%} dealin={cur_sum['deal_in_rate_per_round']:.1%} "
            f"elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    c = arm_state['counters']
    lats = np.asarray(arm_state['latencies_ms'], dtype=np.float64)
    p50, p90, p95, p99 = (np.percentile(lats, [50, 90, 95, 99]).tolist() if len(lats) else [0.0, 0.0, 0.0, 0.0])
    summary = summarize(arm_state['games'])
    summary.update({
        'arm': arm_name,
        'total_decisions': c['total_decisions'],
        'multi_option_decisions': c['multi_option_decisions'],
        'triggered': c['triggered'],
        'trigger_rate': c['triggered'] / max(1, c['multi_option_decisions']),
        'flips': c['flips'],
        'noise_gated_flips': c['noise_gated_flips'],
        'mean_particles_per_trigger': c['particles_drawn'] / max(1, c['triggered']),
        'sim_steps': c['sim_steps'],
        'sim_steps_per_decision': c['sim_steps'] / max(1, c['total_decisions']),
        'sim_steps_per_trigger': c['sim_steps'] / max(1, c['triggered']),
        'leaf_evals': c['leaf_evals'],
        'action_match_failure_rate': c['match_failures'] / max(1, c['match_attempts']),
        'latency_ms': {
            'mean': float(lats.mean()) if len(lats) else 0.0,
            'p50': float(p50),
            'p90': float(p90),
            'p95': float(p95),
            'p99': float(p99),
        },
        'mean_sys1_ms': c['sys1_ms'] / max(1, c['total_decisions']),
        'mean_search_ms_per_trigger': c['search_ms'] / max(1, c['triggered']),
    })
    return {'config': arm_state['config'], 'summary': summary, 'games': arm_state['games']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('v7_runs/full_5000g_aug6x/best.pt'))
    p.add_argument('--ref-v7-checkpoint', type=Path, default=Path('v7_runs/full_5000g_aug6x/best.pt'),
                   help='Frozen V7 System-1 peer checkpoint when --table v7_sys1_80_3x')
    p.add_argument('--micro-rollout', type=Path, default=Path('v8_runs/micro_rollout_5000g/best.pt'))
    p.add_argument('--mortal-weights', type=Path, default=None,
                   help='Optional path to full-strength Mortal v4 .pth checkpoint')
    p.add_argument('--table', choices=('mortal_3x', 'strong_hetero', 'v7_sys1_80_3x', 'manue_3x'),
                   default='mortal_3x')
    p.add_argument('--arms', type=str, default='v8_sys1,v8_seq_voi,v8_random_matched',
                   help='Comma-separated arms to evaluate on shared walls')
    p.add_argument('--seeds', type=int, default=64)
    p.add_argument('--seed-base', type=int, default=950_000_000)
    p.add_argument('--n-boot', type=int, default=20000)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    mortal_info = configure_mortal_weights(args.mortal_weights)
    table_factory = OpponentTableFactory(args.table, args.ref_v7_checkpoint)
    seeds = [args.seed_base + i * 104_729 for i in range(args.seeds)]
    arm_list = [x.strip() for x in args.arms.split(',') if x.strip()]

    prog_path = args.output / 'arena_progress.json'
    if len(set(arm_list)) != len(arm_list) or not arm_list:
        p.error('--arms must be a nonempty list of distinct arms')
    if args.seeds <= 0 or args.seed_base < 0:
        p.error('--seeds must be positive and --seed-base nonnegative')
    if args.output.joinpath('arena_report.json').exists() and not prog_path.exists():
        p.error('An arena report exists without progress; preserve it and choose a fresh --output')
    code = [file_identity(ROOT / name) for name in (
        'evaluate_v8_arena.py', 'v8_phase5_resume.py', 'external_opponents.js',
        'v8_sequential_mibs.py', 'v8_fast_search.py',
    )]
    manifest = resume_manifest(
        task='arena', checkpoint=policy_identity(args.checkpoint),
        micro_rollout=file_identity(args.micro_rollout) if set(arm_list) != {'v8_sys1'} else None,
        ref_checkpoint=policy_identity(args.ref_v7_checkpoint) if args.table == 'v7_sys1_80_3x' else None,
        mortal=mortal_info, table=args.table, arms=arm_list, seeds=seeds, engine=ENGINE_VERSION,
        rules=RULE_FLAGS, code=code,
    )
    progress_store = load_progress(prog_path, args.resume, manifest)
    if prog_path.is_file():
        print(f'[Arena] Loaded resume state from {prog_path}', flush=True)

    results = {}
    calibrated_rand_rate = 0.13
    for arm in arm_list:
        if arm == 'v8_random_matched' and 'v8_seq_voi' in results:
            # Auto-align random trigger rate to v8_seq_voi's observed trigger rate
            calibrated_rand_rate = float(np.clip(results['v8_seq_voi']['summary']['trigger_rate'], 0.01, 1.0))
        results[arm] = run_resumable_arm(
            arm, args.checkpoint, args.micro_rollout, table_factory,
            seeds, progress_store, prog_path, random_rate=calibrated_rand_rate,
        )

    contrasts = {}
    if len(seeds) >= 2:
        base_arm = 'v8_sys1' if 'v8_sys1' in results else arm_list[0]
        for arm in arm_list:
            if arm != base_arm:
                contrasts[f'{arm}_minus_{base_arm}'] = paired_seed_bootstrap(
                    results[arm]['games'], results[base_arm]['games'], n_boot=args.n_boot
                )
        if 'v8_seq_voi' in results and 'v8_random_matched' in results:
            contrasts['v8_seq_voi_minus_v8_random_matched'] = paired_seed_bootstrap(
                results['v8_seq_voi']['games'], results['v8_random_matched']['games'], n_boot=args.n_boot
            )

    report = {
        'checkpoint': str(args.checkpoint.resolve()),
        'micro_rollout': str(args.micro_rollout.resolve()) if args.micro_rollout.is_file() else None,
        'table': args.table,
        'mortal_provenance': mortal_info,
        'manifest': manifest,
        'engine': ENGINE_VERSION,
        'rules': RULE_FLAGS,
        'seeds': seeds,
        'contrasts': contrasts,
        'arms': results,
    }
    out_path = args.output / 'arena_report.json'
    write_json_atomic(out_path, report, indent=2)
    print('Saved:', out_path, flush=True)


if __name__ == '__main__':
    main()
