"""Reproducible paired MLP/Transformer experiment; never overwrites old weights."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

from mahjong.shanten import Shanten
import torch
from torch import nn

from transformer import MahjongTransformer, mask_illegal_discards


class MahjongMLP(nn.Module):
    """Exactly the existing 34 -> 128 -> 64 -> 34 architecture/state keys."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(34, 128), nn.ReLU(),
                                     nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 34))

    def forward(self, x):
        return self.network(x)


def multi_optimal_loss(logits, targets):
    return -torch.logsumexp(
        torch.log_softmax(logits, dim=-1).masked_fill(~targets.bool(), float("-inf")),
        dim=-1,
    ).mean()


def label_hand(hand, shanten):
    """Same lexicographic rule and discarded-tile visibility as train_multi.py."""
    scores = [[-99, -1] for _ in range(34)]
    for discard, count in enumerate(hand):
        if not count:
            continue
        after = hand.copy()
        after[discard] -= 1
        current = shanten.calculate_shanten(after)
        ukeire = 0
        for tile in range(34):
            remaining = 4 - after[tile] - int(tile == discard)
            if remaining <= 0:
                continue
            after[tile] += 1
            if shanten.calculate_shanten(after) < current:
                ukeire += remaining
            after[tile] -= 1
        scores[discard] = [-current, ukeire]
    best = max(scores)
    return [score == best for score in scores], scores


def make_dataset(sizes, seed):
    rng = random.Random(seed)
    deck = [tile for tile in range(34) for _ in range(4)]
    hands, targets, scores, seen = [], [], [], set()
    shanten = Shanten()
    start = time.perf_counter()
    while len(hands) < sum(sizes):
        hand = [0] * 34
        for tile in rng.sample(deck, 14):
            hand[tile] += 1
        key = tuple(hand)
        if key in seen:
            continue
        seen.add(key)
        target, score = label_hand(hand, shanten)
        hands.append(hand)
        targets.append(target)
        scores.append(score)
        if len(hands) % 100 == 0:
            print(f"Labelled {len(hands)}/{sum(sizes)} hands ({time.perf_counter()-start:.1f}s)", flush=True)
    return {"x": torch.tensor(hands, dtype=torch.float32),
            "y": torch.tensor(targets, dtype=torch.bool),
            "scores": torch.tensor(scores), "sizes": list(sizes), "seed": seed,
            "rule_version": 1}


@torch.no_grad()
def evaluate(model, x, y, scores, batch_size):
    model.eval()
    predictions, loss = [], 0.0
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start+batch_size], y[start:start+batch_size]
        logits = mask_illegal_discards(model(xb), xb)
        loss += multi_optimal_loss(logits, yb).item() * len(xb)
        predictions.append(logits.argmax(dim=-1))
    predictions = torch.cat(predictions)
    rows = torch.arange(len(x))
    correct = y[rows, predictions]
    shanten_ok = scores[rows, predictions, 0] == scores[:, :, 0].max(dim=1).values
    return {"loss": loss / len(x), "optimal_accuracy": correct.float().mean().item(),
            "shanten_accuracy": shanten_ok.float().mean().item(),
            "illegal_count": int((x[rows, predictions] == 0).sum())}, correct


def exact_mcnemar(mlp_ok, transformer_ok):
    mlp_only = int((mlp_ok & ~transformer_ok).sum())
    transformer_only = int((~mlp_ok & transformer_ok).sum())
    n, k = mlp_only + transformer_only, min(mlp_only, transformer_only)
    p = 1.0
    if n:
        terms = [math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)-n*math.log(2)
                 for i in range(k+1)]
        largest = max(terms)
        p = min(1.0, 2 * math.exp(largest) * sum(math.exp(t-largest) for t in terms))
    return {"both_correct": int((mlp_ok & transformer_ok).sum()),
            "mlp_only": mlp_only, "transformer_only": transformer_only,
            "both_wrong": int((~mlp_ok & ~transformer_ok).sum()), "mcnemar_p": p}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--data-seed", type=int, default=20261019)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "transformer_results")
    args = parser.parse_args()
    if min(args.train_size, args.val_size, args.test_size, args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0:
        parser.error("Dataset sizes, epochs, batch size, threads and lr must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    sizes = [args.train_size, args.val_size, args.test_size]
    cache = args.output / f"dataset_v1_{args.data_seed}_{'_'.join(map(str, sizes))}.pt"
    if cache.exists():
        data = torch.load(cache, weights_only=True)
    else:
        data = make_dataset(sizes, args.data_seed)
        torch.save(data, cache)
    x, y, scores = data["x"], data["y"], data["scores"]
    train_end, val_end = args.train_size, args.train_size + args.val_size
    val = (x[train_end:val_end], y[train_end:val_end], scores[train_end:val_end])
    test = (x[val_end:], y[val_end:], scores[val_end:])
    report = {"config": {**vars(args), "output": str(args.output)},
              "torch_version": str(torch.__version__), "device": "cpu",
              "dataset_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
              "selection": "minimum validation multi-optimal loss; test only after selection",
              "random_legal_expected_accuracy": float((test[1].sum(1) / (test[0] > 0).sum(1)).mean()),
              "runs": []}
    for seed in args.seeds:
        run, correct = {"seed": seed}, {}
        for name, factory in [("mlp", MahjongMLP), ("transformer", MahjongTransformer)]:
            torch.manual_seed(seed)
            model = factory()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            order_rng = torch.Generator().manual_seed(seed)
            best_loss, best_state, best_epoch = float("inf"), None, None
            history = []
            start = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                model.train()
                order = torch.randperm(train_end, generator=order_rng)
                train_loss = 0.0
                for indices in order.split(args.batch_size):
                    xb, yb = x[indices], y[indices]
                    logits = mask_illegal_discards(model(xb), xb)
                    loss = multi_optimal_loss(logits, yb)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite training loss")
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item() * len(xb)
                metrics, _ = evaluate(model, *val, args.batch_size)
                history.append({"epoch": epoch, "train_loss": train_loss/train_end, "validation": metrics})
                if metrics["loss"] < best_loss:
                    best_loss, best_epoch = metrics["loss"], epoch
                    best_state = copy.deepcopy(model.state_dict())
                print(f"seed={seed} {name} epoch={epoch:02d} train={train_loss/train_end:.4f} val={metrics['loss']:.4f}", flush=True)
            train_seconds = time.perf_counter() - start
            model.load_state_dict(best_state)
            metrics, correct[name] = evaluate(model, *test, args.batch_size)
            torch.save({"state_dict": best_state, "architecture": name, "seed": seed,
                        "epoch": best_epoch, "dataset_sha256": report["dataset_sha256"]},
                       args.output / f"{name}_seed{seed}.pth")
            run[name] = {"parameters": sum(p.numel() for p in model.parameters()),
                         "best_epoch": best_epoch, "train_seconds": train_seconds,
                         "test": metrics, "history": history}
        run["paired"] = exact_mcnemar(correct["mlp"], correct["transformer"])
        report["runs"].append(run)
        (args.output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"seed": seed, "mlp": run["mlp"]["test"],
                          "transformer": run["transformer"]["test"], "paired": run["paired"]}), flush=True)
    for name in ["mlp", "transformer"]:
        values = torch.tensor([r[name]["test"]["optimal_accuracy"] for r in report["runs"]], dtype=torch.float64)
        report.setdefault("summary", {})[name] = {
            "mean_optimal_accuracy": values.mean().item(),
            "sample_std": values.std().item() if len(values) > 1 else None}
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
