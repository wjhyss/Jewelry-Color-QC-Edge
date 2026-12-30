"""
课题06 · 色卡识别自测
=====================

抽几张真实照片跑色卡识别，把画好圈的调试图存到 reports/debug/，
人可以打开图片一眼看出"程序有没有找对"。

用法：
  python scripts/03_test_card_detect.py                # 默认抽 6 张
  python scripts/03_test_card_detect.py --all          # 360 张全跑（慢，几分钟）
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.card_detect import detect_card_patches, draw_debug  # noqa: E402
from src.cv_pipeline import imread_unicode, imwrite_unicode  # noqa: E402

SRC = os.path.join("数据采集A", "数据采集A")
OUT_DIR = os.path.join("reports", "debug")


def run_one(path: str, save_always: bool = True) -> bool:
    rgb = imread_unicode(path, mode="rgb")
    if rgb is None:
        print(f"[跳过] 读不到 {path}")
        return False

    patches = detect_card_patches(rgb)
    ok = patches is not None

    # 全量跑的时候只存失败图，省磁盘
    if save_always or not ok:
        name = os.path.splitext(os.path.basename(path))[0]
        vis = draw_debug(rgb, patches)
        h, w = vis.shape[:2]
        if w > 1000:
            vis = cv2.resize(vis, (1000, int(h * 1000 / w)))
        out_path = os.path.join(OUT_DIR, f"{name}_card.png")
        imwrite_unicode(out_path, vis)

    if not ok:
        print(f"[失败] {os.path.basename(path)}: 没找到色卡")
        return False

    print(f"[成功] {os.path.basename(path)}")
    for p in patches:
        print(f"        {p.name:12s} RGB={p.rgb}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="跑全部照片")
    ap.add_argument("--sample", type=int, default=6, help="抽样张数")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(SRC) if f.upper().endswith((".JPG", ".JPEG")))
    if not args.all:
        step = max(len(files) // args.sample, 1)
        files = files[::step][:args.sample]

    ok = 0
    for f in files:
        if run_one(os.path.join(SRC, f), save_always=not args.all):
            ok += 1

    print(f"\n[汇总] {ok}/{len(files)} 张识别成功")
    print(f"[调试图] {OUT_DIR}")


if __name__ == "__main__":
    main()
