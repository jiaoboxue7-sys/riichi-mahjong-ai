
import random
import torch
import torch.nn as nn
from mahjong.shanten import Shanten

random.seed(42)
torch.manual_seed(42)

shanten = Shanten()


# 1. 神经网络：与之前保持一致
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


# 2. 随机生成14张手牌
def generate_hand():
    deck = [i for i in range(34) for _ in range(4)]
    selected = random.sample(deck, 14)

    hand = [0] * 34

    for tile in selected:
        hand[tile] += 1

    return hand


# 3. 计算有效牌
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
        new_shanten = shanten.calculate_shanten(hand)
        hand[i] -= 1

        if new_shanten < current:
            total += remaining

    return total


# 4. 返回全部最优弃牌，而不是随机选一个
def best_discards(hand):
    scores = {}

    for i in range(34):
        if hand[i] == 0:
            continue

        hand[i] -= 1

        s = shanten.calculate_shanten(hand)
        ukeire = calculate_ukeire(hand, i)

        hand[i] += 1

        scores[i] = (-s, ukeire)

    best_score = max(scores.values())

    best_actions = [
        i for i, score in scores.items()
        if score == best_score
    ]

    return best_actions


# 5. 生成训练数据
print("正在生成多最优动作训练数据...")

X = []
Y = []

for _ in range(1000):
    hand = generate_hand()
    optimal = best_discards(hand)

    target = [0.0] * 34

    for action in optimal:
        target[action] = 1.0

    X.append(hand)
    Y.append(target)

X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.float32)


# 6. 自定义多最优动作 Loss
def multi_optimal_loss(logits, targets):
    log_probs = torch.log_softmax(logits, dim=1)

    # log(sum(probabilities of optimal actions))
    optimal_log_probs = log_probs.masked_fill(
        targets == 0, float("-inf")
    )

    loss = -torch.logsumexp(
        optimal_log_probs, dim=1
    ).mean()

    return loss


# 7. 创建模型
model = MahjongAI()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

epochs = 20
batch_size = 64

# 8. 训练
for epoch in range(epochs):
    model.train()

    permutation = torch.randperm(len(X))
    total_loss = 0.0

    for start in range(0, len(X), batch_size):
        indices = permutation[start:start + batch_size]

        xb = X[indices]
        yb = Y[indices]

        logits = model(xb)

        # 只能弃手中持有的牌
        logits = logits.masked_fill(
            xb == 0, -1e9
        )

        loss = multi_optimal_loss(logits, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(indices)

    print(
        f"Epoch {epoch+1:02d} | "
        f"Loss: {total_loss/len(X):.4f}"
    )


# 9. 保存新模型
torch.save(
    model.state_dict(),
    "mahjong_model_multi.pth"
)

print("\n模型保存成功！")
