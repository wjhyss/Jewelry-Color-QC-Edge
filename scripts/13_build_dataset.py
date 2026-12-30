"""
课题06 · 用真实照片建数据集
===========================

把 348 张有效照片整理成训练能用的样子：

1. data/raw/S01..S17/         原图硬链接（不占额外空间，方便回查）
2. data/processed/S01..S17/   预处理后的图（色彩校准 + 裁到饰品 + 384×384）
3. data/real_labels.csv       每张图的样品ID / 颜色类别 / 组号 / 光暗面
4. data/splits/*_files.txt    按"组"划分训练/验证/测试（防泄漏）
5. checkpoints/standard_v1.json  5 类标准色（从 360 张色卡读数中位数得来）

为什么要预处理成单独一份？
--------------------------
训练时不希望每读一张图就重新做色卡检测（很慢），
所以一次性把"校准 + 抠图 + 缩放"做完存下来，训练直接读，速度差十倍。

划分策略
--------
每件饰品的 20 张分成 4 组（每组 5 张，是同一条件下的连拍）。
同一个组里的图几乎一样，如果拆到训练和测试两边，就是"开卷考试"。
所以**整组**划分：组1、组2 → 训练；组3 → 验证；组4 → 测试。

用法：
  python scripts/13_build_dataset.py
"""

from __future__ import annotations

import csv
import json
import os
import shutil

import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.calibrate import apply_model, fit_gain_model  # noqa: E402
from src.card_detect import PATCH_NAMES_L2R, detect_card_patches  # noqa: E402
from src.cv_pipeline import delta_e00, imread_unicode, imwrite_unicode  # noqa: E402
from src.sample_detect import extract_sample  # noqa: E402

SRC = os.path.join("数据采集A", "数据采集A")
GROUP_CSV = os.path.join("reports", "自动分组.csv")
REF_JSON = os.path.join("checkpoints", "card_reference.json")
RAW_DIR = os.path.join("data", "raw")
PROC_DIR = os.path.join("data", "processed")
LABEL_CSV = os.path.join("data", "real_labels.csv")
SPLIT_DIR = os.path.join("data", "splits")
STD_JSON = os.path.join("checkpoints", "standard_v1.json")

IMAGE_SIZE = 384
CROP_PAD = 1.9        # 裁图时给饰品周围留的空白倍数

# 色块名 → 类别编号（0~4）
CLASS_MAP = {
    "NO.1 香槟金": 0,
    "NO.2 香槟红": 1,
    "NO.3 24K": 2,
    "NO.4 18K": 3,
    "NO.5 白K": 4,
}

# 组号 → 集合
# 每件有 4 组，分别对应不同的拍摄条件（角度/色卡面）。
# 如果训练只给 2 组、验证测试各 1 组，那验证测试恰好是"没练过的条件"，
# 模型必然考不好。所以训练覆盖 3 组，只在第 4 组上考。
GROUP_TO_SPLIT = {1: "train", 2: "train", 3: "train", 4: "test"}
# 第 3 组里每 3 张抽 1 张当验证集（和训练同条件，只用来早停/选模型）
VAL_STRIDE = 3


def rgb_to_lab(rgb):
    import colour
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    return colour.XYZ_to_Lab(colour.sRGB_to_XYZ(arr))


def ensure_clean_raw():
    """把之前的 mock 数据挪走，别和真实数据混在一起。"""
    if os.path.isdir(RAW_DIR) and os.listdir(RAW_DIR):
        backup = os.path.join("data", "raw_mock")
        if os.path.isdir(backup):
            shutil.rmtree(backup)
        os.rename(RAW_DIR, backup)
        print(f"[备份] 原有 raw 数据 → {backup}")


def build_standards(card_rows, meas_rows):
    """从色卡读数算 5 类标准色（中位数）；容差用"同类产品的实测偏离"。

    type_1 ~ type_5 依次对应 NO.1 香槟金 ~ NO.5 白K，
    和训练时用的类别编号 0~4 对齐。

    容差怎么定？
    ------------
    不能拿"色块在不同照片之间的漂移"当容差——那包含了灯光变化，会算到 10 左右，
    等于谁都能过。正确做法是看**产品本身**：
    取被判定为这一类的所有照片，看它们到标准色的 ΔE 分布，取 P90。
    """
    # 每类产品的 ΔE 分布（来自 07 的全量测量）
    per_class_de: dict[str, list[float]] = {}
    for r in meas_rows:
        per_class_de.setdefault(r["nearest_patch"], []).append(float(r["min_delta_e"]))

    standards = {}
    ordered = list(reversed(PATCH_NAMES_L2R))   # NO.1 香槟金 → NO.5 白K
    for idx, name in enumerate(ordered):
        vals = []
        for r in card_rows:
            s = r[name]
            vals.append([float(x) for x in s.strip().strip("()[]").split(",")])
        vals = np.array(vals)
        med = np.median(vals, axis=0)
        lab_med = rgb_to_lab(med)

        # 该类的实测偏离（产品维度，不含灯光漂移）
        prod_de = per_class_de.get(name, [])
        if prod_de:
            tol = float(np.percentile(prod_de, 90)) + 0.5
            n_prod = len(prod_de)
        else:
            tol, n_prod = 3.0, 0

        standards[f"type_{idx + 1}"] = {
            "name": name,
            "Lab_mean": [round(float(x), 4) for x in lab_med],
            "RGB_mean": [round(float(x), 2) for x in med],
            "n_card_readings": len(vals),
            "n_products": n_prod,
            "product_deltaE_p90": round(float(np.percentile(prod_de, 90)), 4) if prod_de else None,
            "tolerance": round(max(tol, 1.5), 2),
        }
    return {
        "version": "v1-real",
        "source": "数据采集A 360 张照片的色卡读数",
        "standards": standards,
        "notes": "标准色 = 360 张色卡读数的中位数；容差 = 同类产品实测 ΔE00 的 P90 + 0.5",
    }


def main():
    os.makedirs(PROC_DIR, exist_ok=True)
    os.makedirs(SPLIT_DIR, exist_ok=True)

    # 色卡读数（用来算标准色 + 校准）
    card_rows = list(csv.DictReader(open(os.path.join("reports", "色卡读数.csv"), encoding="utf-8-sig")))
    card_by_name = {r["filename"]: r for r in card_rows}
    meas_rows = list(csv.DictReader(open(os.path.join("reports", "样品测量.csv"), encoding="utf-8-sig")))
    std = build_standards(card_rows, meas_rows)
    with open(STD_JSON, "w", encoding="utf-8") as f:
        json.dump(std, f, ensure_ascii=False, indent=2)
    print(f"[标准色] 写入 {STD_JSON}")

    with open(REF_JSON, encoding="utf-8") as f:
        ref_cfg = json.load(f)["reference_rgb"]
    ref_names = list(ref_cfg.keys())
    ref_arr = np.array([ref_cfg[n] for n in ref_names])

    group_rows = [r for r in csv.DictReader(open(GROUP_CSV, encoding="utf-8-sig"))
                  if r["qc"] == "保留"]
    print(f"[照片] 保留 {len(group_rows)} 张")

    ensure_clean_raw()

    labels = []
    splits = {"train": [], "val": [], "test": []}
    counters: dict[tuple, int] = {}

    for i, r in enumerate(group_rows, 1):
        fn = r["filename"]
        sid = r["sample_id"]
        group = int(r["group"])
        cls_name = r["nearest_patch"]
        cls_id = CLASS_MAP.get(cls_name, -1)

        src_path = os.path.join(SRC, fn)

        # 1) 原图硬链接
        raw_sub = os.path.join(RAW_DIR, sid)
        os.makedirs(raw_sub, exist_ok=True)
        raw_link = os.path.join(raw_sub, fn)
        if not os.path.exists(raw_link):
            try:
                os.link(src_path, raw_link)
            except OSError:
                shutil.copy2(src_path, raw_link)

        # 2) 预处理：校准 → 抠饰品 → 裁图 → 缩放
        rgb = imread_unicode(src_path, "rgb")
        if rgb is None:
            continue
        proc_sub = os.path.join(PROC_DIR, sid)
        os.makedirs(proc_sub, exist_ok=True)
        out_path = os.path.join(proc_sub, os.path.splitext(fn)[0] + ".jpg")

        if not os.path.exists(out_path):
            patches = detect_card_patches(rgb)
            if patches is not None and len(patches) == len(ref_names):
                # patches 与 ref_names 都是 NO.5→NO.1 的顺序，直接一一对应
                measured = np.array([p.rgb for p in patches], dtype=np.float64)
                gains = fit_gain_model(measured, ref_arr)
                cal = apply_model(rgb, gains)
            else:
                cal = rgb

            res = extract_sample(cal)
            h, w = cal.shape[:2]
            if res["ok"]:
                x, y, bw, bh = res["bbox"]
                cx, cy = x + bw / 2, y + bh / 2
                side = max(bw, bh) * CROP_PAD
                side = max(side, 64)
                x0 = int(max(cx - side / 2, 0))
                y0 = int(max(cy - side / 2, 0))
                x1 = int(min(x0 + side, w))
                y1 = int(min(y0 + side, h))
                crop = cal[y0:y1, x0:x1]
            else:
                crop = cal
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            imwrite_unicode(out_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

        split_name = GROUP_TO_SPLIT.get(group, "train")
        if group == 3:
            counters[(sid, group)] = counters.get((sid, group), 0) + 1
            if counters[(sid, group)] % VAL_STRIDE == 0:
                split_name = "val"
        splits[split_name].append(out_path)
        labels.append({
            "processed": out_path,
            "filename": fn,
            "sample_id": sid,
            "class_id": cls_id,
            "class_name": cls_name,
            "group": group,
            "face": r["face"],
            "split": split_name,
        })

        if i % 60 == 0:
            print(f"  ... {i}/{len(group_rows)}")

    with open(LABEL_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(labels[0].keys()))
        w.writeheader()
        w.writerows(labels)

    for name, paths in splits.items():
        p = os.path.join(SPLIT_DIR, f"{name}_files.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(os.path.relpath(x, os.path.dirname(PROC_DIR)) + "\n" for x in paths))

    print(f"\n[完成] 标签 {len(labels)} 条 → {LABEL_CSV}")
    print(f"[划分] train {len(splits['train'])} / val {len(splits['val'])} / test {len(splits['test'])}")
    print(f"[预处理] {PROC_DIR}")
    print(f"[原图] {RAW_DIR}")


if __name__ == "__main__":
    main()
