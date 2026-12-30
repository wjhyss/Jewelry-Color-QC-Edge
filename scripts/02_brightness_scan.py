"""
课题06 · 照片整体亮度分析（快速摸底）
====================================

目的：判断这批 360 张里，"色卡亮 / 色卡暗"是不是真的拍了两套光照。
方法：每张图缩到 256 宽，算平均亮度(V)、平均饱和度(S)，输出 CSV。

如果亮度呈两个明显簇 → 说明确实拍了亮/暗两组；
如果只有一个簇 → 说明"亮/暗"是别的含义（比如卡片正反面），需要人工确认。

用法：
  python scripts/02_brightness_scan.py
"""

from __future__ import annotations

import os
import csv

import numpy as np
from PIL import Image

SRC = os.path.join("数据采集A", "数据采集A")
OUT = os.path.join("reports", "亮度扫描.csv")


def main():
    files = sorted(f for f in os.listdir(SRC) if f.upper().endswith((".JPG", ".JPEG")))
    rows = []
    for name in files:
        path = os.path.join(SRC, name)
        with Image.open(path) as im:
            im.draft("RGB", (384, 216))   # JPEG 加速解码
            small = im.convert("RGB").resize((256, 144))
            a = np.asarray(small, dtype=np.float32) / 255.0

        mx = a.max(axis=2)
        mn = a.min(axis=2)
        v = float(mx.mean())                       # 明度
        s = float(((mx - mn) / (mx + 1e-6)).mean()) # 饱和度
        r, g, b = a[:, :, 0].mean(), a[:, :, 1].mean(), a[:, :, 2].mean()
        rows.append({
            "filename": name,
            "brightness": round(v, 4),
            "saturation": round(s, 4),
            "R": round(float(r), 4),
            "G": round(float(g), 4),
            "B": round(float(b), 4),
        })

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    b = np.array([r["brightness"] for r in rows])
    # 简单一维 k=2 聚类：用中位数当切点，迭代几轮
    thr = float(np.median(b))
    for _ in range(20):
        lo = b[b <= thr]
        hi = b[b > thr]
        new_thr = (lo.mean() + hi.mean()) / 2 if len(lo) and len(hi) else thr
        if abs(new_thr - thr) < 1e-5:
            break
        thr = new_thr
    n_lo = int((b <= thr).sum())
    n_hi = int((b > thr).sum())

    print(f"[亮度] 最小 {b.min():.3f} / 中位 {np.median(b):.3f} / 最大 {b.max():.3f}")
    print(f"[两簇切分] 阈值 {thr:.3f} → 暗簇 {n_lo} 张，亮簇 {n_hi} 张")
    print(f"[标准差] {b.std():.4f}")
    print(f"[输出] {OUT}")


if __name__ == "__main__":
    main()
