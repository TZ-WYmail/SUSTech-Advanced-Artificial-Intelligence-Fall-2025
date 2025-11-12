canonical = "AHIECDNMFKLJBG"      # 规范顺序
path      = "AHCDKLJNIFBGEM"      # 待编码路径，可改成 AHIECDNMFKLJBG

def ordinal_repr(canonic: str, tour: str):
    """返回 ordinal 表示的每一行字符串列表"""
    n = len(canonic)
    remain = list(canonic)          # 剩余城市列表（动态删除）
    lines  = []
    lines.append(f"Current tour : {tour}")
    lines.append(f"Canonic tour : {canonic}")
    lines.append("Ordinal representation")
    for i, city in enumerate(tour):
        idx = remain.index(city)
        lines.append(f"{''.join(remain)}  {idx+1}")
        remain.pop(idx)             # 删除已访问城市
    return lines

if __name__ == "__main__":
    for line in ordinal_repr(canonical, path):
        print(line)