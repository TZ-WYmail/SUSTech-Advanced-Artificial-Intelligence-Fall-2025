import math

# --------- 工具函数 ---------
def assignment1(x1, y1, x2, y2):
    """欧几里得距离"""
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

# --------- 城市坐标 ---------
city_map = {
    'A': (3, 1), 'B': (5, 4), 'C': (2, 8), 'D': (8, 5),
    'E': (3, 7), 'F': (2, 5), 'G': (9, 1), 'H': (7, 2),
    'I': (10, 9), 'J': (9, 7), 'K': (4, 9), 'L': (6, 3),
    'M': (1, 4), 'N': (7, 8)
}

# --------- 主逻辑 ---------
def calc_path_distance(path: str) -> float:
    """
    计算给定路径的总长度（回路，末尾自动回到起点）
    例如 path = "ABCDGFG" 会计算 A-B-C-D-G-F-G-A
    """
    if len(path) < 2:
        return 0.0

    total = 0.0
    # 依次计算相邻城市
    for i in range(len(path)):
        start, end = path[i], path[(i + 1) % len(path)]
        x1, y1 = city_map[start]
        x2, y2 = city_map[end]
        total += assignment1(x1, y1, x2, y2)
    return total

# --------- 测试 ---------
if __name__ == "__main__":
    route = input("请输入路径（如 ABCDGFG）：").strip().upper()
    dist = calc_path_distance(route)
    print(f"路径 {route} 的总长度：{dist:.3f}")