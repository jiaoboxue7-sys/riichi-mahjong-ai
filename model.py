
import torch
import torch.nn as nn
from mahjong.tile import TilesConverter

# 1. 定义神经网络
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


# 2. 创建模型
model = MahjongAI()
model.eval()

# 3. 输入14张手牌
hand = TilesConverter.string_to_34_array(
    man="123456",
    pin="789",
    sou="234",
    honors="12"
)

# 4. 转换为Tensor
x = torch.tensor(hand, dtype=torch.float32)

# 5. 运行神经网络
with torch.no_grad():
    scores = model(x)

# 6. 只允许选择手里存在的牌
legal_mask = x > 0
scores = scores.masked_fill(
    ~legal_mask, float("-inf")
)

# 7. 输出模型评分
names = (
    [f"{i}万" for i in range(1, 10)]
    + [f"{i}筒" for i in range(1, 10)]
    + [f"{i}索" for i in range(1, 10)]
    + ["东", "南", "西", "北", "白", "发", "中"]
)

print("=== 神经网络弃牌评分 ===")

for i in range(34):
    if legal_mask[i]:
        print(f"{names[i]}: {scores[i].item():.4f}")

# 8. 选择评分最高的合法弃牌
best = torch.argmax(scores).item()

print("\nAI推荐弃牌:", names[best])
print("注意：网络尚未训练，评分只是随机初始化的输出。")
