
import torch
import torch.nn as nn
from mahjong.shanten import Shanten
from mahjong.tile import TilesConverter

# 与训练时使用相同的神经网络结构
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


names = (
    [f"{i}万" for i in range(1, 10)]
    + [f"{i}筒" for i in range(1, 10)]
    + [f"{i}索" for i in range(1, 10)]
    + ["东", "南", "西", "北", "白", "发", "中"]
)

# 1. 加载训练后的模型
model = MahjongAI()
model.load_state_dict(
    torch.load(
        "mahjong_model.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

# 2. 准备测试手牌
hand = TilesConverter.string_to_34_array(
    man="123456",
    pin="789",
    sou="234",
    honors="12"
)

x = torch.tensor(hand, dtype=torch.float32)

# 3. 计算预测概率
with torch.no_grad():
    logits = model(x)
    logits = logits.masked_fill(x == 0, -1e9)
    probabilities = torch.softmax(logits, dim=0)

# 4. 获取最高概率弃牌
best = torch.argmax(probabilities).item()

print("=== AI 弃牌预测 ===")

for i in range(34):
    if hand[i] > 0:
        print(
            f"{names[i]:3s}: "
            f"{probabilities[i].item() * 100:.2f}%"
        )

print("\nAI 推荐弃牌:", names[best])

# 5. 验证弃牌后的向听数
shanten = Shanten()

test_hand = hand.copy()
test_hand[best] -= 1

result = shanten.calculate_shanten(test_hand)

print("弃牌后向听数:", result)

if result == 0:
    print("模型保持了听牌状态。")
else:
    print("模型未能保持听牌状态。")
