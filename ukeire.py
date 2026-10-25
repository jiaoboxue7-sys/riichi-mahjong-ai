
from mahjong.shanten import Shanten
from mahjong.tile import TilesConverter

shanten = Shanten()

# 14张手牌
hand = TilesConverter.string_to_34_array(
    man="123456",
    pin="789",
    sou="234",
    honors="12"
)

# 将数组编号转换成麻将牌名称
def tile_name(i):
    if i < 9:
        return f"{i + 1}万"
    if i < 18:
        return f"{i - 8}筒"
    if i < 27:
        return f"{i - 17}索"

    honors = ["东", "南", "西", "北", "白", "发", "中"]
    return honors[i - 27]


# 统计一副13张手牌的有效牌
def calculate_ukeire(tiles):
    current_shanten = shanten.calculate_shanten(tiles)
    useful_tiles = []
    total = 0

    for i in range(34):
        # 每种牌总共4张
        remaining = 4 - tiles[i]

        if remaining <= 0:
            continue

        # 假设摸入一张牌
        tiles[i] += 1

        new_shanten = shanten.calculate_shanten(tiles)

        # 恢复原来的手牌
        tiles[i] -= 1

        # 如果摸入后向听数下降，就是有效牌
        if new_shanten < current_shanten:
            useful_tiles.append((tile_name(i), remaining))
            total += remaining

    return total, useful_tiles


# 比较所有可能的弃牌
results = []

for i in range(34):
    if hand[i] == 0:
        continue

    # 模拟弃牌
    hand[i] -= 1

    s = shanten.calculate_shanten(hand)
    count, useful = calculate_ukeire(hand)

    # 恢复手牌
    hand[i] += 1

    results.append((tile_name(i), s, count, useful))


# 优先向听数少，再比较有效牌数
results.sort(key=lambda x: (x[1], -x[2]))

print("=== 日本麻将 AI：弃牌分析 ===")

for name, s, count, useful in results:
    print(f"弃 {name} | {s}向听 | 有效牌数 {count}")
    print(f"    有效牌: {useful}")

best = results[0]

print("\n=== 推荐结果 ===")
print(f"推荐弃牌：{best[0]}")
print(f"向听数：{best[1]}")
print(f"有效牌数：{best[2]}")
