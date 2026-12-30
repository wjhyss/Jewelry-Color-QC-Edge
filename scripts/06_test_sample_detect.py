"""
课题06 · 饰品提取自测
=====================

抽几张真实照片跑饰品提取，把结果画成调试图存到 reports/debug/。

看图判断标准：
  - 绿色高亮是否只覆盖饰品
  - 白色背景、黑色色卡、右下角日期水印是否都没被涂

用法：
  python scripts/06_test_sample_detect.py
  python scripts/06_test_sample_detect.py --all     # 全部 360 张，只统计不存图
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cv_pipeline import imread_unicode, imwrite_unicode  # noqa: E402
from src.sample_detect import draw_sample_debug, extract_sample  # noqa: E402

SRC = os.path.join("数据采集A", "数据采集A")
OUT_DIR = os.path.join("reports", "debug")


def run_one(path: str, save: bool = True) -> dict:
    rgb = imread_unicode(path, "rgb")
    if rgb is None:
        return {"ok": False}
    result = extract_sample(rgb)

    if save:
        vis = draw_sample_debug(rgb, result)
        h, w = vis.shape[:2]
        if w > 1000:
            vis = cv2.resize(vis, (1000, int(h * 1000 / w)))
        name = os.path.splitext(os.path.basename(path))[0]
        imwrite_unicode(os.path.join(OUT_DIR, f"{name}_sample.png"), vis)

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sample", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(SRC) if f.upper().endswith((".JPG", ".JPEG")))
    if not args.all:
        step = max(len(files) // args.sample, 1)
        files = files[::step][:args.sample]

    ok = 0
    for f in files:
        r = run_one(os.path.join(SRC, f), save=not args.all)
        if r["ok"]:
            ok += 1
            print(f"[成功] {f:16s} RGB={r['rgb']} Lab=({r['lab'][0]:.1f},{r['lab'][1]:.1f},{r['lab'][2]:.1f}) "
                  f"面积占比={r['area_ratio']*100:.2f}%")
        else:
            print(f"[失败] {f:16s} 没找到饰品 (面积占比={r.get('area_ratio', 0)*100:.3f}%)")

    print(f"\n[汇总] {ok}/{len(files)} 张找到饰品")
    if not args.all:
        print(f"[调试图] {OUT_DIR}")


if __name__ == "__main__":
    main()
