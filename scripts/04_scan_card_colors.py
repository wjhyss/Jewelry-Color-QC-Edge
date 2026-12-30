"""
课题06 · 批量读色卡，建立"批次基准"
====================================

对 360 张照片逐个读出色卡 5 个色块的实际 RGB，然后：
  1. 存一份明细表 reports/色卡读数.csv
  2. 取所有照片的中位数当"本批次基准" → checkpoints/card_reference.json
  3. 统计每张照片相对基准偏了多少 → 这个数字说明"灯光漂移有多大"

为什么要建基准？
----------------
我们没有分光光度计，测不出色块"绝对真实"的颜色。
但我们不需要绝对真实——只要让所有照片都归一到**同一个基准**上，
照片之间的颜色就能互相比较了。
这就像全班考试不给标准答案，但把所有卷子按同一把尺子重新打分。

用法：
  python scripts/04_scan_card_colors.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.card_detect import PATCH_NAMES_L2R, detect_card_patches  # noqa: E402
from src.cv_pipeline import imread_unicode  # noqa: E402

SRC = os.path.join("数据采集A", "数据采集A")
OUT_CSV = os.path.join("reports", "色卡读数.csv")
OUT_REF = os.path.join("checkpoints", "card_reference.json")


def main():
    files = sorted(f for f in os.listdir(SRC) if f.upper().endswith((".JPG", ".JPEG")))
    print(f"[扫描] {len(files)} 张照片")

    rows = []
    failed = []
    for i, name in enumerate(files, 1):
        rgb = imread_unicode(os.path.join(SRC, name), "rgb")
        if rgb is None:
            failed.append(name)
            continue
        patches = detect_card_patches(rgb)
        if patches is None:
            failed.append(name)
            continue

        rec = {"filename": name}
        for p in patches:
            rec[p.name] = p.rgb
        # 记录卡片朝向，方便后面判断照片有没有被转 90°
        ys = [p.cy for p in patches]
        xs = [p.cx for p in patches]
        rec["card_vertical"] = int((max(ys) - min(ys)) > (max(xs) - min(xs)))
        rows.append(rec)

        if i % 60 == 0:
            print(f"  ... {i}/{len(files)}")

    if not rows:
        raise SystemExit("一张都没读成功，检查路径")

    # 明细表
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()})

    # 中位数基准
    ref = {}
    for name in PATCH_NAMES_L2R:
        vals = np.array([r[name] for r in rows], dtype=np.float32)
        ref[name] = [float(x) for x in np.median(vals, axis=0)]

    # 每张照片相对基准的偏差（用色块 5 点的平均绝对偏差衡量）
    deviations = []
    for r in rows:
        dev = np.mean([
            np.mean(np.abs(np.array(r[name], dtype=np.float32) - np.array(ref[name], dtype=np.float32)))
            for name in PATCH_NAMES_L2R
        ])
        deviations.append(float(dev))
    deviations = np.array(deviations)

    os.makedirs(os.path.dirname(OUT_REF), exist_ok=True)
    payload = {
        "source": "数据采集A 360 张照片的中位数",
        "num_photos": len(rows),
        "reference_rgb": ref,
        "drift_mae_mean": round(float(deviations.mean()), 3),
        "drift_mae_p95": round(float(np.percentile(deviations, 95)), 3),
        "drift_mae_max": round(float(deviations.max()), 3),
    }
    with open(OUT_REF, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n[批次基准 RGB]")
    for name in PATCH_NAMES_L2R:
        print(f"  {name:12s} {tuple(round(x, 1) for x in ref[name])}")
    print(f"\n[灯光漂移] 平均 {deviations.mean():.2f} / P95 {np.percentile(deviations, 95):.2f} "
          f"/ 最大 {deviations.max():.2f}  (RGB 0~255 尺度)")
    print(f"[失败] {len(failed)} 张 {failed[:5]}")
    print(f"[输出] {OUT_CSV}")
    print(f"[基准] {OUT_REF}")


if __name__ == "__main__":
    main()
