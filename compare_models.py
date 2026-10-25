
import random
import math
import torch
import torch.nn as nn

from mahjong.shanten import Shanten

# 固定测试随机种子
random.seed(2026)
torch.manual_seed(2026)

shanten = Shanten()


# 1. 与之前相同的神经网络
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


# 2. 加载模型
def load_model(filename):
    model = MahjongAI()

    model.load_state_dict(
        torch.load(
            filename,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()
    return model


old_model = load_model("mahjong_model.pth")
new_model = load_model("mahjong_model_multi.pth")


# 3. 生成随机手牌
def generate_hand():
    deck = [i for i in range(34) for _ in range(4)]
    selected = random.sample(deck, 14)

    hand = [0] * 34

    for tile in selected:
        hand[tile] += 1

    return hand


# 4. 有效牌数计算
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
        next_s = shanten.calculate_shanten(hand)
        hand[i] -= 1

        if next_s < current:
            total += remaining

    return total


# 5. 找出全部规则最优动作
def get_optimal_actions(hand):
    scores = {}

    for i in range(34):
        if hand[i] == 0:
            continue

        hand[i] -= 1

        s = shanten.calculate_shanten(hand)
        u = calculate_ukeire(hand, i)

        hand[i] += 1

        scores[i] = (-s, u)

    best = max(scores.values())

    return {
        i for i, score in scores.items()
        if score == best
    }


# 6. 模型预测
def predict(model, hand):
    x = torch.tensor(hand, dtype=torch.float32)

    with torch.no_grad():
        logits = model(x)
        logits = logits.masked_fill(x == 0, -1e9)

    return torch.argmax(logits).item()


# 7. 生成一次固定测试集
test_hands = [
    generate_hand()
    for _ in range(1000)
]

both_correct = 0
old_only = 0
new_only = 0
both_wrong = 0

# 8. 两个模型使用完全相同的手牌
for hand in test_hands:
    optimal = get_optimal_actions(hand)

    old_action = predict(old_model, hand)
    new_action = predict(new_model, hand)

    old_ok = old_action in optimal
    new_ok = new_action in optimal

    if old_ok and new_ok:
        both_correct += 1
    elif old_ok:
        old_only += 1
    elif new_ok:
        new_only += 1
    else:
        both_wrong += 1


# 9. 计算准确率
n = len(test_hands)

old_accuracy = (both_correct + old_only) / n
new_accuracy = (both_correct + new_only) / n

print("=== 模型对比结果 ===")
print(f"测试手牌数量: {n}")

print(f"旧模型准确率: {old_accuracy:.2%}")
print(f"新模型准确率: {new_accuracy:.2%}")

print("\n=== 逐手对比 ===")
print(f"两者都正确: {both_correct}")
print(f"只有旧模型正确: {old_only}")
print(f"只有新模型正确: {new_only}")
print(f"两者都错误: {both_wrong}")


# 10. McNemar 精确检验（双侧）
# 仅使用两个模型结果不一致的样本
discordant = old_only + new_only

if discordant > 0:
    # 在零假设下，新旧模型各有50%概率获胜
    k = min(old_only, new_only)

    # 精确二项检验的双侧 p 值
    # 对于小样本或极端比例，避免直接计算大整数
    log_terms = [
        math.lgamma(discordant + 1)
        - math.lgamma(i + 1)
        - math.lgamma(discordant - i + 1)
        - discordant * math.log(2)
        for i in range(k + 1)
    ]

    maximum = max(log_terms)
    tail = math.exp(maximum) * sum(
        math.exp(v - maximum) for v in log_terms
    )

    p_value = min(1.0, 2 * tail)

    print(f"\nMcNemar p-value: {p_value:.6f}")

    if p_value < 0.05:
        print("两个模型的正确率差异具有统计显著性。")
    else:
        print("尚无充分证据认为两个模型正确率不同。")
else:
    print("\n两模型在全部样本上的正确与否完全一致。")
