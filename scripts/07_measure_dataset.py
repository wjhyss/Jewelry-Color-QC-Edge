"""
课题06 · 全量测量（真实数据 A）
==============================

对每张照片做三件事：
  1. 找色卡 → 读出 5 个色块的 RGB
  2. 抠饰品 → 读出饰品的代表色
  3. 算饰品到 5 个色块的 ΔE00 → 得出"最像哪一类"和"差多少"

产出 reports/样品测量.csv。

这一步同时也是**最简基线**：
    不用任何深度学习，纯粹比颜色，能分出多少算多少。
基线的作用是给后面的模型设一个"必须超过的及格线"。

用法：
  python scripts/07_measure_dataset.py
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.card_detect import PATCH_NAMES_L2R  # noqa: E402
from src.cv_pipeline import delta_e00, imread_unicode  # noqa: E402
from src.sample_detect import extract_sample  # noqa: E402
from src.card_detect import detect_card_patches  # noqa: E402

SRC = os.path.join("数据采集A", "数据采集A")
OUT = os.path.join("reports", "样品测量.csv")

# 拍摄时间（从 01_inventory 的盘点表读，保证顺序一致）
INV = os.path.join("reports", "照片盘点.csv")


def rgb_to_lab(rgb) -> np.ndarray:
    """RGB(0~255) → 标准 Lab（用 colour-science，和 ΔE 计算保持一致）。"""
    import colour
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    return colour.XYZ_to_Lab(colour.sRGB_to_XYZ(arr))


def main():
    files = sorted(f for f in os.listdir(SRC) if f.upper().endswith((".JPG", ".JPEG")))
    order = {}
    if os.path.exists(INV):
        for i, r in enumerate(csv.DictReader(open(INV, encoding="utf-8-sig"))):
            order[r["filename"]] = (r["shot_time"], i)

    rows = []
    for k, name in enumerate(files, 1):
        rgb = imread_unicode(os.path.join(SRC, name), "rgb")
        if rgb is None:
            continue
        patches = detect_card_patches(rgb)
        sample = extract_sample(rgb)
        if patches is None or not sample["ok"]:
            print(f"[跳过] {name}")
            continue

        lab_sample = rgb_to_lab(sample["rgb"])
        des = []
        for p in patches:
            lab_p = rgb_to_lab(p.rgb)
            des.append(delta_e00(lab_sample, lab_p))
        nearest = PATCH_NAMES_L2R[int(np.argmin(des))]

        rec = {
            "filename": name,
            "shot_time": order.get(name, ("", ""))[0],
            "order": order.get(name, ("", k))[1],
            "sample_R": sample["rgb"][0],
            "sample_G": sample["rgb"][1],
            "sample_B": sample["rgb"][2],
            "sample_L": round(float(lab_sample[0]), 2),
            "sample_a": round(float(lab_sample[1]), 2),
            "sample_b": round(float(lab_sample[2]), 2),
            "area_pct": round(sample["area_ratio"] * 100, 3),
            "bbox": f"{sample['bbox'][0]},{sample['bbox'][1]},{sample['bbox'][2]},{sample['bbox'][3]}",
            "min_delta_e": round(float(min(des)), 3),
            "nearest_patch": nearest,
        }
        for name_p, d in zip(PATCH_NAMES_L2R, des):
            rec[f"dE_{name_p}"] = round(float(d), 3)

        rows.append(rec)
        if k % 60 == 0:
            print(f"  ... {k}/{len(files)}")

    rows.sort(key=lambda r: r["order"])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    des = np.array([r["min_delta_e"] for r in rows])
    print(f"\n[完成] {len(rows)} 张")
    print(f"[最像某色卡的 ΔE] 平均 {des.mean():.2f} / 中位 {np.median(des):.2f} "
          f"/ P95 {np.percentile(des, 95):.2f} / 最大 {des.max():.2f}")

    from collections import Counter
    c = Counter(r["nearest_patch"] for r in rows)
    print("[最像哪类]")
    for k, v in c.most_common():
        print(f"    {k:10s} {v:4d} 张")
    print(f"[输出] {OUT}")


if __name__ == "__main__":
    main()
