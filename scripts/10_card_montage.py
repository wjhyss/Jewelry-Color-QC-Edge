"""
课题06 · 色卡裁正 + 拼图
========================

把每张照片里的色卡"拉直"成标准矩形，统一方向（NO.5 在左、NO.1 在右），
存成小图。这样两面卡片的文字排版差异就能直接看出来。

用途：
  - 人眼确认光面 / 磨砂面的文字差异
  - 给自动分类准备标准底片

产出：
  reports/cards/*.png      每张的裁正色卡（720×320 灰度）
  reports/cards/拼图.png    抽样拼图

用法：
  python scripts/10_card_montage.py
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.card_detect import _card_axes, _order_quad, detect_card_patches  # noqa: E402
from src.cv_pipeline import imread_unicode  # noqa: E402

SRC = os.path.join("数据采集A", "数据采集A")
OUT_DIR = os.path.join("reports", "cards")
W, H = 720, 320


def rectify_card(rgb: np.ndarray, quad: np.ndarray, patches) -> np.ndarray | None:
    """把色卡透视变换成 W×H，方向统一为 NO.5 在左、NO.1 在右。"""
    q = _order_quad(quad)

    # 长轴方向以"NO.5 → NO.1"为准
    p5 = np.array([patches[0].cx, patches[0].cy])
    p1 = np.array([patches[-1].cx, patches[-1].cy])
    d = p1 - p5
    d = d / (np.linalg.norm(d) + 1e-9)
    n = np.array([-d[1], d[0]])
    # 让法线朝画面"上方"，保证同一面卡片的朝向一致
    if n[1] > 0:
        n = -n

    proj_d = q @ d
    proj_n = q @ n
    left = q[np.argmin(proj_d)]
    right = q[np.argmax(proj_d)]
    # 在左右两组里各挑上、下
    left_pair = q[np.argsort(np.abs(proj_d - proj_d.min()))[:2]]
    right_pair = q[np.argsort(np.abs(proj_d - proj_d.max()))[:2]]
    lt = left_pair[np.argmin(left_pair @ n)]
    lb = left_pair[np.argmax(left_pair @ n)]
    rt = right_pair[np.argmin(right_pair @ n)]
    rb = right_pair[np.argmax(right_pair @ n)]

    src_pts = np.float32([lt, rt, rb, lb])
    dst_pts = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    out = cv2.warpPerspective(rgb, M, (W, H), flags=cv2.INTER_AREA)
    return cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(SRC) if f.upper().endswith((".JPG", ".JPEG")))

    saved = []
    for i, name in enumerate(files, 1):
        rgb = imread_unicode(os.path.join(SRC, name), "rgb")
        if rgb is None:
            continue
        patches = detect_card_patches(rgb)
        if not patches:
            continue
        from src.card_detect import detect_card_quad
        quad = detect_card_quad(rgb)
        if quad is None:
            continue
        img = rectify_card(rgb, quad, patches)
        if img is None:
            continue
        out_path = os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png")
        cv2.imwrite(out_path, img)
        saved.append(name)
        if i % 60 == 0:
            print(f"  ... {i}/{len(files)}")

    # 抽样拼图：12 张
    step = max(len(saved) // 12, 1)
    picks = saved[::step][:12]
    thumbs = []
    for name in picks:
        p = os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png")
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        im = cv2.resize(im, (W, H))
        cv2.putText(im, name[:9], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        thumbs.append(im)

    cols, rows = 3, 4
    sheet = np.zeros((H * rows, W * cols), np.uint8)
    for k, im in enumerate(thumbs):
        r, c = divmod(k, cols)
        sheet[r * H:(r + 1) * H, c * W:(c + 1) * W] = im
    cv2.imwrite(os.path.join(OUT_DIR, "montage.png"), sheet)

    print(f"[完成] {len(saved)} 张裁正")
    print(f"[拼图] {os.path.join(OUT_DIR, 'montage.png')}")


if __name__ == "__main__":
    main()
