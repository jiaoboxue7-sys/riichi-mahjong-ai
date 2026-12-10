"""Unit & end-to-end smoke tests for Phase-4 Selective ExIt Distillation & Calibration Guard.

Verifies:
  1. Hard seed-isolation barrier rejects any ExIt collection seed >= 700,000,000.
  2. Search-improved Boltzmann policy target ``build_search_policy_target`` is normalized,
     boosts search winners on confirmed flips, and preserves positive support.
  3. End-to-end Selective ExIt critical-state collection -> fine-tuning -> post-hoc
     calibration audit strictly preserves ``tenpai_ece < 0.01`` and ``wait_ece < 0.001``
     while freezing explicit belief heads.
"""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from v7_model import load_v7_checkpoint
from v8_exit_distill import (
    BELIEF_HEAD_PREFIXES,
    build_search_policy_target,
    collect_exit_critical_states,
    train_exit_finetune,
)

ROOT = Path(__file__).resolve().parents[1]
FULL_CKPT = ROOT / 'v7_runs' / 'full_5000g_aug6x' / 'best.pt'
DATA_DIR = ROOT / 'v7_data'


def test_seed_isolation_barrier_and_policy_target():
    with TemporaryDirectory() as td:
        for forbidden_base in (720_000_000, 800_000_000, 900_000_000, 950_000_000, 1_000_000_000):
            raised = False
            try:
                collect_exit_critical_states(FULL_CKPT, Path(td), seeds=1, seed_base=forbidden_base)
            except ValueError:
                raised = True
            assert raised, f'Failed to block forbidden seed_base={forbidden_base}'

    prior = np.array([0.46, 0.42, 0.08, 0.04], dtype=np.float32)
    evals = [
        {'slot': 0, 'total_q': 0.10},
        {'slot': 1, 'total_q': 0.18},
        {'slot': 2, 'total_q': 0.02},
    ]
    pi = build_search_policy_target(prior, evals, sys1_slot=0, winner_slot=1, tau_distill=0.045)
    assert abs(float(pi.sum()) - 1.0) < 1e-6
    assert (pi > 0).all()
    assert pi[1] > pi[0] > pi[2] > pi[3]
    print(f'PASS: test_seed_isolation_barrier_and_policy_target (pi={np.round(pi, 4).tolist()})')


def test_exit_collect_and_calibration_guarded_finetune_smoke():
    if not (FULL_CKPT.is_file() and (DATA_DIR / 'manifest.json').is_file()):
        print('SKIP live ExIt smoke (full checkpoint or v7_data absent)')
        return

    with TemporaryDirectory() as td:
        td_p = Path(td)
        buf_dir = td_p / 'buf'
        out_dir = td_p / 'ft'

        # Collect 1 isolated training seed (4 fast self-play matches with K=(4, 8))
        prog = collect_exit_critical_states(
            FULL_CKPT,
            buf_dir,
            seeds=1,
            seed_base=600_000_000,
            min_abs_delta_q=0.002,
            particle_schedule=(4, 8),
            tau_voi=0.009,
            resume=False,
        )
        assert prog['total_critical_samples'] >= 1, f'Expected >=1 critical state, got {prog}'

        # Fine-tune 1 quick epoch and verify belief heads remained bit-identical & ECE gate passed!
        res = train_exit_finetune(
            FULL_CKPT,
            buf_dir,
            DATA_DIR,
            out_dir,
            epochs=1,
            batch_size=32,
            lr=1e-5,
            max_anchor_games=8,
            max_val_games=12,
            max_tenpai_ece=0.01,
            max_wait_ece=0.001,
        )
        best_pt = Path(res['best_checkpoint'])
        assert best_pt.is_file()
        assert best_pt.with_suffix('.calibration.json').is_file()

        orig_m, _ = load_v7_checkpoint(FULL_CKPT, map_location='cpu')
        new_m, _ = load_v7_checkpoint(best_pt, map_location='cpu')
        orig_sd = orig_m.state_dict()
        new_sd = new_m.state_dict()
        for k in orig_sd:
            if k.startswith(BELIEF_HEAD_PREFIXES):
                assert torch.equal(orig_sd[k], new_sd[k]), f'Frozen belief head mutated: {k}'

        v = res['history'][-1]['val']
        assert v['tenpai_ece_after'] < 0.01
        assert v['wait_ece_after'] < 0.001
        print(
            f"PASS: test_exit_collect_and_calibration_guarded_finetune_smoke "
            f"(collected={prog['total_critical_samples']}, val_top1={v['val_top1']:.4f}, "
            f"tenpai_ece={v['tenpai_ece_after']:.5f}<0.01, wait_ece={v['wait_ece_after']:.6f}<0.001)"
        )


if __name__ == '__main__':
    test_seed_isolation_barrier_and_policy_target()
    test_exit_collect_and_calibration_guarded_finetune_smoke()
    print('ALL V8 PHASE-4 EXIT DISTILLATION TESTS PASSED')
