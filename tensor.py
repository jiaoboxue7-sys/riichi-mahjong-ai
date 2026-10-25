
import torch
from mahjong.tile import TilesConverter

hand = TilesConverter.string_to_34_array(
    man="123456",
    pin="789",
    sou="234",
    honors="12"
)

# 转换为 PyTorch Tensor
x = torch.tensor(hand, dtype=torch.float32)

print("手牌 Tensor:")
print(x)

print("\nTensor 形状:")
print(x.shape)

print("\n数据类型:")
print(x.dtype)

print("\n手牌总数:")
print(x.sum().item())
