"""Pre-flight check before a long run: torch build, device, determinism, step time.

Runs a handful of random steps (no data, no checkpoint) to prove that the chosen
device and model shape work, and to print a realistic epoch estimate.
"""
import argparse
import time

import torch

from full_policy import ACTION_SIZE, CHANNELS, GLOBAL_SIZE, FullGamePolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--steps', type=int, default=5)
    p.add_argument('--steps-per-epoch', type=int, default=4586)
    args = p.parse_args()

    print(f'torch {torch.__version__}  cuda_available={torch.cuda.is_available()}')
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise SystemExit('CUDA requested but unavailable')
        props = torch.cuda.get_device_properties(0)
        print(f'device={torch.cuda.get_device_name(0)} vram={props.total_memory / 1e9:.1f} GB')
    else:
        print('device=cpu')

    torch.use_deterministic_algorithms(True)
    tiles = torch.randn(args.batch, 34, CHANNELS, device=device)
    state = torch.randn(args.batch, GLOBAL_SIZE, device=device)
    actions = torch.randn(args.batch, 12, ACTION_SIZE, device=device)
    mask = torch.ones(args.batch, 12, dtype=torch.bool, device=device)

    def build():
        torch.manual_seed(0)
        model = FullGamePolicy(width=args.width, use_local_patterns=True,
                               num_layers=args.layers, num_heads=args.heads).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for _ in range(3):
            opt.zero_grad()
            logits, _ = model(tiles, state, actions, mask)
            logits.sum().backward()
            opt.step()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        return model, opt

    model, opt = build()
    print(f'params={sum(x.numel() for x in model.parameters()):,}')
    fingerprint = torch.cat([x.detach().reshape(-1) for x in model.parameters()])
    model2, _ = build()
    replay = torch.cat([x.detach().reshape(-1) for x in model2.parameters()])
    same = torch.equal(fingerprint, replay)
    print(f'deterministic_replay={"yes" if same else "NO"}')

    start = time.perf_counter()
    for _ in range(args.steps):
        opt.zero_grad()
        logits, _ = model(tiles, state, actions, mask)
        logits.sum().backward()
        opt.step()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    per_step = (time.perf_counter() - start) / args.steps
    epoch_seconds = per_step * args.steps_per_epoch
    print(f'step={per_step * 1e3:.1f} ms  epoch~{epoch_seconds / 60:.1f} min  '
          f'32 epochs~{32 * epoch_seconds / 3600:.2f} h '
          f'(batch={args.batch}, width={args.width}, layers={args.layers})')
    if not same:
        raise SystemExit('determinism check failed: rerun with --deterministic 0 only after '
                         'recording the change in the protocol')


if __name__ == '__main__':
    main()
