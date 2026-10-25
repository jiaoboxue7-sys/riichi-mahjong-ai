
import random
import torch
import torch.nn as nn
from mahjong.shanten import Shanten

random.seed(2026)
torch.manual_seed(2026)

shanten = Shanten()

class MahjongAI(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(34, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 34)
        )

    def forward(self, x):
        return self.network(x)


def generate_hand():
    deck = [i for i in range(34) for _ in range(4)]
    selected = random.sample(deck, 14)

    hand = [0] * 34

    for tile in selected:
        hand[tile] += 1

    return hand


def calculate_ukeire(hand, discarded):
    current = shanten.calculate_shanten(hand)
    total = 0

    for i in range(34):
        remaining = 4 - hand[i]

        if i == discarded:
            remaining -= 1

        if remaining <= 0:
            continue

        hand[i] += 1
        next_shanten = shanten.calculate_shanten(hand)
        hand[i] -= 1

        if next_shanten < current:
            total += remaining

    return total


def evaluate_discards(hand):
    scores = {}

    for i in range(34):
        if hand[i] == 0:
            continue

        hand[i] -= 1
        s = shanten.calculate_shanten(hand)
        ukeire = calculate_ukeire(hand, i)
        hand[i] += 1

        scores[i] = (-s, ukeire)

    return scores


# 加载训练模型
model = MahjongAI()
model.load_state_dict(
    torch.load(
        "mahjong_model_multi.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

num_tests = 1000

correct_shanten = 0
correct_full = 0
random_correct = 0

for _ in range(num_tests):
    hand = generate_hand()
    rule_scores = evaluate_discards(hand)

    x = torch.tensor(hand, dtype=torch.float32)

    with torch.no_grad():
        logits = model(x)
        logits = logits.masked_fill(x == 0, -1e9)
        predicted = torch.argmax(logits).item()

    best_score = max(rule_scores.values())
    best_shanten = max(v[0] for v in rule_scores.values())

    if rule_scores[predicted][0] == best_shanten:
        correct_shanten += 1

    if rule_scores[predicted] == best_score:
        correct_full += 1

    # 随机基准：随机选择一种合法牌
    random_action = random.choice(list(rule_scores.keys()))

    if rule_scores[random_action] == best_score:
        random_correct += 1

print("=== 测试结果 ===")
print(f"测试手牌数：{num_tests}")

print(
    f"最低向听数准确率："
    f"{correct_shanten / num_tests:.2%}"
)

print(
    f"规则最优准确率："
    f"{correct_full / num_tests:.2%}"
)

print(
    f"随机弃牌基准："
    f"{random_correct / num_tests:.2%}"
)
