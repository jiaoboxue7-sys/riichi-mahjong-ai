
from mahjong.shanten import Shanten
from mahjong.tile import TilesConverter

# 14张手牌
tiles = TilesConverter.string_to_34_array(
    man="123456",
    pin="789",
    sou="234",
    honors="12"  # 1=东，2=南
)

# 初始化向听数计算器
shanten = Shanten()

# 计算当前手牌向听数
result = shanten.calculate_shanten(tiles)

print("当前向听数:", result)

# 尝试每一种合法弃牌
print("\n各弃牌后的向听数:")

for i in range(34):
    if tiles[i] == 0:
        continue

    tiles[i] -= 1
    new_shanten = shanten.calculate_shanten(tiles)
    tiles[i] += 1

    print(f"牌编号 {i}: {new_shanten} 向听")
