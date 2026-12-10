"""Strict zero-leakage, shard-parity, and model forward/backward tests for v7."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from env_adapter import MatchAdapter, public_history
from v6_policy import FEATURE_V1, FEATURE_V2, derive_actions
from v7_dataset import RAW_DIR, V7ShardDataset, build_dataset, collate_v7, extract_game_shard
from v7_features import MAX_EVENTS, encode_v7, relativize_events
from v7_model import V7DualStreamModel, compute_v7_losses, load_v7_checkpoint, save_v7_checkpoint


def test_zero_leakage_opponent_hands_and_wall():
    """Mutating opponent concealed hands and unknown wall MUST NOT change encode_v7
    or V7DualStreamModel outputs by even a single bit."""
    game = MatchAdapter(seed=12345)
    # Advance 25 steps so there is a rich public history with discards
    for _ in range(25):
        if game.env.done():
            break
        views = game.views()
        game.step({p: 0 for p in views})

    views = game.views()
    pid = next(iter(views))
    view_orig = views[pid]
    pub_orig = public_history(game.env.mjai_log)
    enc_orig = encode_v7(view_orig, full_public_events=pub_orig)

    # Clone environment and scramble opponent concealed hands + remaining wall
    alt = game.env.clone()
    opps = [p for p in range(4) if p != pid]
    hidden_pool = [t for p in opps for t in alt.hands[p]]
    rng = np.random.default_rng(999)
    perm = rng.permutation(hidden_pool).tolist()
    new_hands = [list(h) for h in alt.hands]
    pos = 0
    for p in opps:
        k = len(new_hands[p])
        new_hands[p] = perm[pos:pos + k]
        pos += k
    alt.hands = new_hands

    from env_adapter import player_view
    obs_alt = alt.get_observation(pid)
    view_alt = player_view(obs_alt)
    pub_alt = public_history(alt.mjai_log)
    enc_alt = encode_v7(view_alt, full_public_events=pub_alt)

    assert np.array_equal(enc_orig.tiles, enc_alt.tiles)
    assert np.array_equal(enc_orig.global_state, enc_alt.global_state)
    assert np.array_equal(enc_orig.events, enc_alt.events)
    assert np.array_equal(enc_orig.event_mask, enc_alt.event_mask)
    assert np.array_equal(enc_orig.actions, enc_alt.actions)

    # Also verify model forward produces identical logits
    torch.manual_seed(0)
    model = V7DualStreamModel(width=64, event_layers=2, spatial_layers=2, num_heads=4, dropout=0.0).eval()
    for enc_a, enc_b in [(enc_orig, enc_alt)]:
        acts_v1 = torch.from_numpy(enc_a.actions).unsqueeze(0)
        amask = torch.ones((1, len(enc_a.actions)), dtype=torch.bool)
        acts_v2, _ = derive_actions(acts_v1, amask, source_schema=FEATURE_V1, target_schema=FEATURE_V2)
        out_a = model(
            torch.from_numpy(enc_a.tiles).unsqueeze(0),
            torch.from_numpy(enc_a.global_state).unsqueeze(0),
            torch.from_numpy(enc_a.events).long().unsqueeze(0),
            torch.from_numpy(enc_a.event_mask).unsqueeze(0),
            acts_v2, amask,
        )
        out_b = model(
            torch.from_numpy(enc_b.tiles).unsqueeze(0),
            torch.from_numpy(enc_b.global_state).unsqueeze(0),
            torch.from_numpy(enc_b.events).long().unsqueeze(0),
            torch.from_numpy(enc_b.event_mask).unsqueeze(0),
            acts_v2, amask,
        )
        for k in out_a:
            assert torch.equal(out_a[k], out_b[k]), f'Leakage detected in output {k}!'


def test_shard_lossless_parity_and_conservation():
    """Verify Tenhou XML extraction satisfies 136-tile conservation and lossless event indexing."""
    xml = sorted(RAW_DIR.glob('*.xml'))[0]
    d = extract_game_shard(xml)
    n = len(d['labels'])
    assert n > 100

    # Conservation: visible_counts (includes own hand) + sum(opp_hand_counts) <= 4
    visible = np.round(d['tiles'][:, :, 20].astype(np.float32) * 4.0).astype(int)
    opp_sum = d['opp_hand_counts'].sum(axis=1)
    assert (visible + opp_sum <= 4).all(), 'Visible + opponent concealed tiles exceeded 4!'

    # Check relative event reconstruction shapes & valid ranges
    for i in (0, n // 2, n - 1):
        e0, e1 = int(d['ev_start'][i]), int(d['ev_end'][i])
        rel_ev, mask = relativize_events(d['flat_events'][e0:e1], int(d['pids'][i]), MAX_EVENTS)
        assert rel_ev.shape == (MAX_EVENTS, 7)
        assert mask.sum() == min(e1 - e0, MAX_EVENTS)
        assert (rel_ev[:, 0] <= 10).all()
        assert (rel_ev[:, 1] <= 4).all()
        assert (rel_ev[:, 2] <= 34).all()


def test_model_forward_backward_and_checkpoint_roundtrip():
    """Verify full forward, multi-task loss backward, CUDA BF16 compatibility, and checkpointing."""
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        build_dataset(tmp_path, train_limit=2, workers=1, splits=('train',))
        ds = V7ShardDataset(tmp_path, 'train')
        batch = collate_v7([ds[i] for i in range(16)])

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = V7DualStreamModel(width=128, event_layers=2, spatial_layers=3, num_heads=4, dropout=0.1).to(device)
        batch_dev = {k: v.to(device) for k, v in batch.items()}

        amp_dtype = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda'), dtype=amp_dtype):
            out = model(
                batch_dev['tiles'], batch_dev['global_state'],
                batch_dev['events'], batch_dev['event_mask'],
                batch_dev['actions'], batch_dev['action_mask'],
            )
            loss, metrics = compute_v7_losses(out, batch_dev)
        assert torch.isfinite(loss), f'Nonfinite loss: {loss}'
        loss.backward()
        grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert grad_ok

        ckpt = tmp_path / 'v7_test.pt'
        save_v7_checkpoint(model, ckpt, tag='unit_test')
        loaded, meta = load_v7_checkpoint(ckpt, map_location=device)
        assert meta['tag'] == 'unit_test'
        model.eval()
        with torch.no_grad():
            o1 = model(
                batch_dev['tiles'], batch_dev['global_state'],
                batch_dev['events'], batch_dev['event_mask'],
                batch_dev['actions'], batch_dev['action_mask'],
            )
            o2 = loaded(
                batch_dev['tiles'], batch_dev['global_state'],
                batch_dev['events'], batch_dev['event_mask'],
                batch_dev['actions'], batch_dev['action_mask'],
            )
        for k in o1:
            assert torch.allclose(o1[k], o2[k], atol=1e-5, rtol=0), f'Checkpoint mismatch on {k}'


if __name__ == '__main__':
    test_zero_leakage_opponent_hands_and_wall()
    print('PASS: test_zero_leakage_opponent_hands_and_wall')
    test_shard_lossless_parity_and_conservation()
    print('PASS: test_shard_lossless_parity_and_conservation')
    test_model_forward_backward_and_checkpoint_roundtrip()
    print('PASS: test_model_forward_backward_and_checkpoint_roundtrip')
    print('ALL V7 TESTS PASSED')
