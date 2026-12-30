"""
课题06 · 用新校准重算容差
=========================

背景：13 号脚本改用"整批仿射"校准后，同一件饰品的颜色比原来稳得多，
原来的容差（来自旧增益校准的 P90）就偏松了。这里用新图重算，
保证"判定合格"这条线跟实际测量能力一致。

标准色（Lab_mean）不动——它来自色卡本身，不随校准方式变化。
只更新每个颜色的 tolerance 与 product_deltaE_p90。

用法：python scripts/21_refresh_tolerance.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.cv_pipeline import delta_e00, imread_unicode  # noqa: E402
from src.sample_detect import extract_sample  # noqa: E402

STD_JSON = "checkpoints/standard_v1.json"


def main():
    std = json.load(open(STD_JSON, encoding="utf-8"))
    rows = list(csv.DictReader(open("data/real_labels.csv", encoding="utf-8-sig")))

    by_item: dict[str, list] = {}
    item_class = {}
    for r in rows:
        rgb = imread_unicode(r["processed"], "rgb")
        if rgb is None:
            continue
        s = extract_sample(rgb)
        if not s.get("ok") or not s["rgb"] or tuple(s["rgb"]) == (0, 0, 0):
            continue
        lab = np.array(s["lab"], dtype=np.float64)
        by_item.setdefault(r["sample_id"], []).append(lab)
        item_class[r["sample_id"]] = r["class_name"]

    print(f"[数据] {len(by_item)} 件 / {sum(len(v) for v in by_item.values())} 张")

    # 每件的中位色
    item_lab = {sid: np.median(np.array(v), axis=0) for sid, v in by_item.items()}

    for key, entry in std["standards"].items():
        name = entry["name"]
        target = np.array(entry["Lab_mean"], dtype=np.float64)
        des = [delta_e00(item_lab[sid], target) for sid, c in item_class.items() if c == name]
        if not des:
            continue
        # 容差统一取 5：来自 19 号的 EER 分析（同件中位 3.26 / 异件中位 7.91，
        # EER 落在 ΔE=5），也和高铭阳的建议一致。件与件之间的真实色差只做记录，
        # 不拿来做容差——那是"不同 SKU 本来就不同"，不是测量误差。
        entry["n_products"] = len(des)
        entry["product_median_deltaE"] = round(float(np.median(des)), 4)
        entry["product_deltaE_p90"] = round(float(np.percentile(des, 90)), 4)
        entry["tolerance"] = 5.0
        print(f"  {name}: {len(des)} 件，件间中位 {np.median(des):.2f} / P90 "
              f"{np.percentile(des, 90):.2f}，容差 5.0")

    # 顺带给出每件的重复性（同件多张两两 ΔE 的均值），用于日志
    stabs = []
    for sid, labs in by_item.items():
        L = np.array(labs)
        if len(L) < 2:
            continue
        d = [delta_e00(L[i], L[j]) for i in range(len(L)) for j in range(i + 1, len(L))]
        stabs.append(np.mean(d))
    print(f"[重复性] 同件两两 ΔE 中位 {np.median(stabs):.2f} / P90 {np.percentile(stabs, 90):.2f}")

    std["notes"] = std.get("notes", "") + "；容差已按整批仿射校准后的实测重算"
    json.dump(std, open(STD_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[保存] {STD_JSON}")


if __name__ == "__main__":
    main()
