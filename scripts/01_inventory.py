"""
课题06 · 真实数据盘点（只读，不改动原图）
==========================================

做三件事：
  1. 遍历 数据采集A 下所有 JPG，读文件名 / 分辨率 / EXIF 拍摄时间 / 旋转标记
  2. 按拍摄时间排序，算相邻两张的间隔，找出"换一件样品"的时间断点
  3. 输出 CSV 到 reports/ 供人工核对

为什么要做这一步：
  相机拍的照片文件名（DSC03733）只是流水号，不含样品编号、角度、亮/暗。
  我们唯一的线索是 EXIF 拍摄时间和画面内容，所以先把时间线理清楚。

用法：
  python scripts/01_inventory.py
"""

from __future__ import annotations

import os
import csv
from datetime import datetime

from PIL import Image, ExifTags

SRC = os.path.join("数据采集A", "数据采集A")
OUT_DIR = "reports"
OUT_CSV = os.path.join(OUT_DIR, "照片盘点.csv")


def read_meta(path: str) -> dict:
    """读一张图的宽高、EXIF 拍摄时间、方向标记。"""
    info = {
        "filename": os.path.basename(path),
        "size_mb": round(os.path.getsize(path) / 1024 / 1024, 2),
        "width": None,
        "height": None,
        "orientation": None,
        "shot_time": None,
        "error": "",
    }
    try:
        with Image.open(path) as im:
            info["width"], info["height"] = im.size
            exif = im.getexif()
            if exif:
                # 0x0112 = Orientation，1 正常，6=顺时针转90，8=逆时针转90
                info["orientation"] = exif.get(0x0112)
                # 0x0132 = DateTime，0x9003 = DateTimeOriginal
                dt_raw = exif.get(0x9003) or exif.get(0x0132)
                if dt_raw:
                    info["shot_time"] = str(dt_raw)
    except Exception as e:  # 损坏文件也要记录，不能静默跳过
        info["error"] = str(e)[:80]
    return info


def main():
    if not os.path.isdir(SRC):
        raise SystemExit(f"找不到目录：{SRC}")

    files = sorted(
        (os.path.join(SRC, f) for f in os.listdir(SRC)
         if f.upper().endswith((".JPG", ".JPEG"))),
        key=lambda p: os.path.basename(p),
    )
    print(f"[盘点] 共 {len(files)} 张")

    rows = [read_meta(p) for p in files]

    # 按拍摄时间排序（没有时间的排最后），计算与上一张的间隔秒数
    def sort_key(r):
        return r["shot_time"] or "9999"

    rows.sort(key=sort_key)
    prev = None
    for r in rows:
        gap = None
        if r["shot_time"]:
            try:
                cur = datetime.strptime(r["shot_time"], "%Y:%m:%d %H:%M:%S")
                if prev is not None:
                    gap = int((cur - prev).total_seconds())
                prev = cur
            except ValueError:
                pass
        r["gap_sec"] = gap

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "filename", "shot_time", "gap_sec", "width", "height",
            "orientation", "size_mb", "error",
        ])
        w.writeheader()
        w.writerows(rows)

    # 终端摘要
    sizes = {(r["width"], r["height"]) for r in rows if r["width"]}
    orientations = {}
    for r in rows:
        orientations[r["orientation"]] = orientations.get(r["orientation"], 0) + 1
    gaps = [r["gap_sec"] for r in rows if r["gap_sec"] is not None]
    big_gaps = [g for g in gaps if g >= 60]

    print(f"[分辨率] {sizes}")
    print(f"[方向标记] {orientations}  (1=正常, 6=需顺时针转90, 8=需逆时针转90)")
    print(f"[拍摄时间] {rows[0]['shot_time']} → {rows[-1]['shot_time']}")
    print(f"[时间间隔] 共 {len(gaps)} 个间隔，其中 >=60 秒的有 {len(big_gaps)} 处")
    print(f"[输出] {OUT_CSV}")


if __name__ == "__main__":
    main()
