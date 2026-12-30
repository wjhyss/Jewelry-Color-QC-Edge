"""
课题06 · 自动判别色卡正反面（光滑面 / 磨砂面）
==============================================

依据（聊天记录 + 人眼确认）
--------------------------
两面印的字不一样：
  A 面：印有 "电仿金找福瑞徕 / 颜色好效率高价格靓" 和两个二维码
  B 面：印有 "福瑞徕首饰电镀 色卡" 标题和 FLORIN 标志

做法
----
1. 用上一脚本裁正好的色卡小图（720×320 灰度）
2. 取两张已知不同面的图当"参考底片"
3. 每张图在 4 种朝向（原样 / 镜像 / 转180 / 镜像转180）里取最像的一种
4. 与哪张参考更像就归为哪一面

为什么允许镜像？
----------------
把卡片翻面 = 左右镜像。我们又强制"NO.5 在左"，所以翻面后文字会变成镜像字。
允许 4 种朝向比较，才不会把"翻面"误判成"不一样的东西"。

产出
----
  reports/色卡正反面.csv    每张photo属于哪一面 + 相似度
  reports/cards/face_A.png   A 面平均图（人眼核对用）
  reports/cards/face_B.png   B 面平均图

用法：
  python scripts/11_classify_card_side.py
"""

from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

CARD_DIR = os.path.join("reports", "cards")
OUT_CSV = os.path.join("reports", "色卡正反面.csv")

# 人工确认过的两张代表图（A 面有宣传语和二维码，B 面有标题和 FLORIN 标志）
REF_A = "DSC03940.png"
REF_B = "DSC03946.png"

SMALL = (180, 80)   # (宽, 高)


def load_card(name: str) -> np.ndarray | None:
    p = os.path.join(CARD_DIR, name)
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    im = cv2.resize(im, SMALL)
    # 用边缘强度代替灰度：两面的差别是"字"，不是"亮"
    # 边缘图对灯光变化不敏感，只看纹理结构
    im = im.astype(np.float32)
    gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return mag


def norm(a: np.ndarray) -> np.ndarray:
    a = a - a.mean()
    s = a.std()
    return a / s if s > 1e-6 else a


def best_similarity(img: np.ndarray, ref: np.ndarray) -> float:
    """4 种朝向里最相似的那个（归一化互相关）。"""
    variants = [
        img,
        img[:, ::-1],
        img[::-1, :],
        img[::-1, ::-1],
    ]
    r = norm(ref)
    return max(float((norm(v) * r).mean()) for v in variants)


def main():
    files = sorted(f for f in os.listdir(CARD_DIR)
                   if f.startswith("DSC") and f.endswith(".png"))
    ref_a = load_card(REF_A)
    ref_b = load_card(REF_B)
    if ref_a is None or ref_b is None:
        raise SystemExit("参考图不存在，先跑 10_card_montage.py")

    rows = []
    for name in files:
        img = load_card(name)
        if img is None:
            continue
        sa = best_similarity(img, ref_a)
        sb = best_similarity(img, ref_b)
        rows.append({
            "filename": name.replace(".png", ".JPG"),
            "sim_A": round(sa, 4),
            "sim_B": round(sb, 4),
            "face": "A" if sa >= sb else "B",
            "margin": round(abs(sa - sb), 4),
        })

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    a = [r for r in rows if r["face"] == "A"]
    b = [r for r in rows if r["face"] == "B"]
    margins = np.array([r["margin"] for r in rows])

    print(f"[结果] A 面 {len(a)} 张 / B 面 {len(b)} 张")
    print(f"[区分度] margin 中位 {np.median(margins):.3f}  "
          f"低于 0.05 的 {int((margins < 0.05).sum())} 张（这些不太确定）")
    print(f"[输出] {OUT_CSV}")

    # 生成两面的平均图，方便人眼复核
    for tag, group in (("A", a), ("B", b)):
        stack = [load_card(r["filename"].replace(".JPG", ".png")) for r in group[:120]]
        stack = [s for s in stack if s is not None]
        if not stack:
            continue
        mean = np.mean(stack, axis=0)
        mean = cv2.resize(mean, (720, 320))
        mean = cv2.normalize(mean, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(os.path.join(CARD_DIR, f"face_{tag}.png"), mean)
        print(f"[平均图] reports/cards/face_{tag}.png")


if __name__ == "__main__":
    main()
