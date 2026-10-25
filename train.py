
import random
import torch
import torch.nn as nn
from mahjong.shanten import Shanten

random.seed(42)
torch.manual_seed(42)

shanten = Shanten()

# 1. 神经网络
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


# 2. 随机生成合法的14张手牌
def generate_hand():
    deck = [i for i in range(34) for _ in range(4)]
    selected = random.sample(deck, 14)

    hand = [0] * 34
    for tile in selected:
        hand[tile] += 1

    return hand


# 3. 计算有效牌数
def calculate_ukeire(hand, discarded):
    current = shanten.calculate_shanten(hand)
    total = 0

    for i in range(34):
        remaining = 4 - hand[i]

        # 被打出的牌已经可见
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


# 4. 使用规则算法生成标签
def best_discard(hand):
    candidates = []
    best_score = None

    for i in range(34):
        if hand[i] == 0:
            continue

        hand[i] -= 1

        s = shanten.calculate_shanten(hand)
        ukeire = calculate_ukeire(hand, i)

        hand[i] += 1

        score = (-s, ukeire)

        if best_score is None or score > best_score:
            best_score = score
            candidates = [i]
        elif score == best_score:
            candidates.append(i)

    return random.choice(candidates)


# 5. 生成训练数据
print("正在生成训练数据...")

X = []
Y = []

for _ in range(1000):
    hand = generate_hand()
    label = best_discard(hand)

    X.append(hand)
    Y.append(label)

X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.long)

# 6. 创建模型和优化器
model = MahjongAI()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# 7. 开始训练
epochs = 20
batch_size = 64

for epoch in range(epochs):
    permutation = torch.randperm(len(X))
    total_loss = 0.0

    model.train()

    for start in range(0, len(X), batch_size):
        indices = permutation[start:start + batch_size]

        xb = X[indices]
        yb = Y[indices]

        logits = model(xb)

        # 非法弃牌不能被模型选择
        logits = logits.masked_fill(xb == 0, -1e9)

        loss = criterion(logits, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(indices)

    print(
        f"Epoch {epoch + 1:02d} | "
        f"Loss: {total_loss / len(X):.4f}"
    )

# 8. 保存训练后的模型
torch.save(model.state_dict(), "mahjong_model.pth")
print("\n模型已保存：mahjong_model.pth")
