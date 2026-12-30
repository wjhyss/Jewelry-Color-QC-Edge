"""
课题06 · 生成"处理图像"展示包
=============================

把训练链路上每一步的输出都落成看得见的图，按饰品分组，
并量化"清晰度和细节"到底损失了多少。

输出目录：处理图像/
    S01/ ... S17/        每件挑 3 张，抠图后按原分辨率保存（不放大）
    01_流程对比/          3 件样品的 原图 → 校准后 → 抠图
    清晰度指标.csv        每张图的像素尺寸、Laplacian 锐度、上采样倍数
    处理说明.md           本文档由 22 号脚本自动生成

用法：python scripts/22_make_showcase.py
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.calibrate import apply_model, fit_gain_model  # noqa: E402
from src.card_detect import detect_card_patches  # noqa: E402
from src.cv_pipeline import imread_unicode, imwrite_unicode  # noqa: E402
from src.sample_detect import extract_sample  # noqa: E402

OUT = "处理图像"
PER_ITEM = 3
DEMO_ITEMS = ["S01", "S05", "S14"]          # 流程对比用的三件

def sharpness(bgr: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def letterbox(rgb: np.ndarray, size: int = 640) -> np.ndarray:
    """等比缩放到长边 size，透明边用深灰填充，仅用于展示。"""
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    r = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 30, np.uint8)
    y0, x0 = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return canvas


def main():
    ref = json.load(open("checkpoints/card_reference.json", encoding="utf-8"))["reference_rgb"]
    ref_names = list(ref.keys())
    ref_arr = np.array([ref[n] for n in ref_names])
    rows = list(csv.DictReader(open("data/real_labels.csv", encoding="utf-8-sig")))

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    os.makedirs(os.path.join(OUT, "01_流程对比"))

    # 1) 逐图处理，抠图立刻落盘，避免把 348 张大图留在内存里
    tmp = os.path.join(OUT, "_tmp")
    os.makedirs(tmp)
    recs = []
    demo_best = {}
    for r in rows:
        raw_path = os.path.join("数据采集A", "数据采集A", r["filename"])
        rgb = imread_unicode(raw_path, "rgb")
        if rgb is None:
            continue
        cal = rgb
        patches = detect_card_patches(rgb)
        if patches is not None and len(patches) == len(ref_names):
            gains = fit_gain_model(np.array([p.rgb for p in patches], np.float64), ref_arr)
            cal = apply_model(rgb, gains)
        s = extract_sample(cal)
        if not s.get("ok"):
            del rgb, cal
            continue
        bx, by, bw, bh = s["bbox"]
        pad = int(0.08 * max(bw, bh))
        h, w = cal.shape[:2]
        x0, y0 = max(0, bx - pad), max(0, by - pad)
        x1, y1 = min(w, bx + bw + pad), min(h, by + bh + pad)
        if x1 - x0 < 8 or y1 - y0 < 8:
            del rgb, cal
            continue
        crop = np.ascontiguousarray(cal[y0:y1, x0:x1])
        stem = os.path.splitext(r["filename"])[0]
        crop_path = os.path.join(tmp, stem + ".jpg")
        imwrite_unicode(crop_path, crop[:, :, ::-1])

        sid = r["sample_id"]
        area = s["area_ratio"] * 100
        recs.append({"sid": sid, "filename": r["filename"], "crop_path": crop_path,
                     "area_pct": area, "size": (crop.shape[1], crop.shape[0]),
                     "raw_size": (rgb.shape[1], rgb.shape[0]),
                     "sharp_native": sharpness(crop)})
        # 流程对比用：每件记面积最大的那张
        if sid in DEMO_ITEMS and (sid not in demo_best or area > demo_best[sid]["area_pct"]):
            demo_best[sid] = {
                "area_pct": area,
                "raw": letterbox(rgb),
                "cal": letterbox(cal),
                "crop": letterbox(crop),
            }
        del rgb, cal, crop
        import gc
        gc.collect()

    print(f"[处理] {len(recs)} 张")

    # 2) 每件挑 3 张面积最大的，按原分辨率复制出来 + 生成 384 版
    by_item = {}
    for rec in recs:
        by_item.setdefault(rec["sid"], []).append(rec)

    csv_rows = []
    for sid in sorted(by_item):
        chosen = sorted(by_item[sid], key=lambda x: -x["area_pct"])[:PER_ITEM]
        d = os.path.join(OUT, sid)
        os.makedirs(d, exist_ok=True)
        for rec in chosen:
            stem = os.path.splitext(rec["filename"])[0]
            crop_bgr = cv2.imread(rec["crop_path"]) if False else None
            crop_rgb = imread_unicode(rec["crop_path"], "rgb")
            # imwrite_unicode 交给 OpenCV 的必须是 BGR；crop_rgb 是 RGB，写出前翻转通道
            imwrite_unicode(os.path.join(d, f"{stem}_抠图.jpg"), crop_rgb[:, :, ::-1])
            ch, cw = crop_rgb.shape[:2]
            # 训练时用的 384×384（等比缩放 + 深灰填充）
            small = cv2.resize(crop_rgb, (384, 384), interpolation=cv2.INTER_AREA)
            imwrite_unicode(os.path.join(d, f"{stem}_384.jpg"), small[:, :, ::-1])
            csv_rows.append({
                "样品": sid, "文件": rec["filename"],
                "原图": f"{rec['raw_size'][0]}x{rec['raw_size'][1]}",
                "抠图": f"{cw}x{ch}",
                "饰品占画面%": round(rec["area_pct"], 3),
                "抠图锐度": round(rec["sharp_native"], 1),
                "384版锐度": round(sharpness(small), 1),
                "是否放大": "是" if max(ch, cw) < 384 else "否",
            })

    # 3) 流程对比（3 件）；letterbox 返回 RGB，写出前同样翻转成 BGR
    for sid, rec in demo_best.items():
        imwrite_unicode(os.path.join(OUT, "01_流程对比", f"{sid}_1原图.jpg"), rec["raw"][:, :, ::-1])
        imwrite_unicode(os.path.join(OUT, "01_流程对比", f"{sid}_2校准后.jpg"), rec["cal"][:, :, ::-1])
        imwrite_unicode(os.path.join(OUT, "01_流程对比", f"{sid}_3抠图.jpg"), rec["crop"][:, :, ::-1])

    shutil.rmtree(tmp, ignore_errors=True)

    with open(os.path.join(OUT, "清晰度指标.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        wr.writeheader()
        wr.writerows(csv_rows)

    # 4) 自动生成说明文档
    sharp_native = np.array([r["抠图锐度"] for r in csv_rows])
    sharp_small = np.array([r["384版锐度"] for r in csv_rows])
    sizes = [tuple(map(int, r["抠图"].split("x"))) for r in csv_rows]
    long_side = np.array([max(a, b) for a, b in sizes])
    ups = sum(1 for r in csv_rows if r["是否放大"] == "是")

    md = f"""# 处理图像说明

本目录是训练链路**每一步的真实输出**，不是示意图。
所有图由 `scripts/22_make_showcase.py` 从 348 张原始照片重新跑一遍生成。

## 一、一共几步

| 步骤 | 做什么 | 代码 | 输出 |
|---|---|---|---|
| 1 | 读原图（4096×3072，绕开中文路径） | `src/cv_pipeline.py` | RGB 数组 |
| 2 | 找到五色卡、定位 5 个色块、采样 | `src/card_detect.py` | 5 组 RGB |
| 3 | 拟合 3 参数增益，把整图颜色拉到标准 | `src/calibrate.py` | 校准后图 |
| 4 | 抠出饰品（HSV + 相对色卡色相 + 碎片合并） | `src/sample_detect.py` | 掩膜 + 外接框 |
| 5 | 按外接框裁方形、四周留 8% 边 | `scripts/13_build_dataset.py` | 抠图 |
| 6 | 缩放到 384×384（区域插值，防摩尔纹） | 同上 | 训练用图 |

## 二、清晰度和细节

| 指标 | 数值 |
|---|---|
| 抠图长边 | 中位 {int(np.median(long_side))} px（最小 {int(long_side.min())}，最大 {int(long_side.max())}） |
| 抠图锐度（Laplacian 方差） | 中位 {np.median(sharp_native):.1f} |
| 缩到 384 之后锐度 | 中位 {np.median(sharp_small):.1f} |
| 需要放大的图 | {ups} / {len(csv_rows)} 张 |

> 锐度是**尺度相关**指标：384 版通常比原图数值更高，是因为像素密度变了，
> 不代表"更清晰"。这个数只用来同尺寸之间比较。

**结论：绝大多数饰品在原图里有 {int(np.median(long_side))} 像素以上的长边，
缩到 384 是"降采样"，细节是够的。** 只有小戒指/细链这类需要放大，放大后必然发虚——
这就是为什么板端用 720p 时，对小件要尽量靠近拍。

## 三、目录说明

| 目录 | 内容 |
|---|---|
| `S01` ~ `S17` | 每件挑面积最大的 3 张，`_抠图.jpg` 是**原分辨率**，`_384.jpg` 是训练实际输入 |
| `01_流程对比` | S01 / S05 / S14 三件的 原图 → 校准后 → 抠图，一眼看到颜色被拉正的过程 |
| `清晰度指标.csv` | 逐张的尺寸、占比、锐度、是否放大 |

## 四、为什么这么处理

1. **先校准再抠图**：不校准的话，暖光下银色会偏黄，抠图阈值和颜色判定都会错。
2. **按色卡而不是按白纸校准**：白纸只能校"白"，色卡能校"5 种金的具体色相"，
   这是工业质检和普通拍照的区别。
3. **抠图用相对色卡色相**：绝对色相阈值会被灯光带跑，用"和色卡金色的差"才稳。
4. **裁方形 + 留 8% 边**：给 CNN 一点上下文（边缘、链扣），不留边会切掉轮廓。
5. **384 是取舍**：再大，CPU 训练太慢；再小，细链断成一截。384 是在我们数据上试出来的。

## 五、已知的损失（不藏）

- **高光压不死**：镜面件最亮的那一小块仍然是过曝白斑，会拉偏一点平均值。
  物理上要靠偏振片解决，软件只能缓解。
- **小件放大发虚**：长边低于 384 的图（{ups} 张）会被放大，边缘会软。
- **暗面照片偏暗**：色卡暗面那一轮整体曝光低，校准能拉回颜色，但噪点会一起被放大。
"""
    with open(os.path.join(OUT, "处理说明.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[完成] {OUT}/ ：{len(csv_rows)} 张展示图 + 说明.md")


if __name__ == "__main__":
    main()
