"""
课题06 · 饰品区域提取
=====================

目标：从照片里把"金色的饰品"那块像素抠出来，背景白纸和黑色色卡都要排掉。

为什么不能直接对整张图取平均？
------------------------------
因为画面里大部分是白色背景和黑色色卡，
整张图取平均 = 把白色和黑色混进来，得到的颜色根本不是饰品的颜色。
必须先"只留下饰品那块像素"，再取平均，才叫**代表色**。

怎么找？
--------
1. 颜色筛：金色在 HSV 里色相集中（黄~橙），饱和度高。白纸饱和度低，黑色亮度低 → 都被筛掉
2. 排除色卡：色卡上的 5 个色块也是金色，必须先排除掉色卡区域
3. 排除日期水印：右下角那个橙红色的 "2026 11 18" 会冒充金色
4. 连通域：饰品是一整块，取最大的那块

用法
----
    from src.sample_detect import extract_sample
    result = extract_sample(rgb)
    result["mask"], result["rgb"], result["bbox"]
"""

from __future__ import annotations

import cv2
import numpy as np

from .card_detect import detect_card_patches, detect_card_quad


def _exclude_card_mask(shape, quad) -> np.ndarray:
    """把色卡区域（稍微放大一点）做成"禁止区"。"""
    mask = np.zeros(shape[:2], np.uint8)
    if quad is None:
        return mask
    c = quad.mean(axis=0)
    # 以卡片中心为基准放大 1.12 倍，吃掉边缘
    grown = (quad - c) * 1.12 + c
    cv2.fillPoly(mask, [grown.astype(np.int32)], 255)
    return mask


def _exclude_watermark(shape) -> np.ndarray:
    """右下角日期水印区（照片固定位置）。"""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[int(h * 0.80):, int(w * 0.72):] = 255
    return mask


def _hue_of(rgb_triple) -> float:
    """单个 RGB 的 OpenCV 色相（0~180）。"""
    arr = np.uint8([[list(rgb_triple)]])
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    return float(hsv[0, 0, 0])


def _gold_reference_hue(patches) -> float | None:
    """
    用色卡上 4 个金色块（NO.1~NO.4）的色相当"金的标准"。
    这样即使整张照片偏绿/偏黄，金饰的色相也能跟着一起漂，
    比写死一个绝对阈值稳得多。
    """
    if not patches:
        return None
    hues = [_hue_of(p.rgb) for p in patches if "白K" not in p.name]
    if not hues:
        return None
    return float(np.median(hues))


def extract_sample(
    rgb: np.ndarray,
    min_area_ratio: float = 0.0001,
    hue_range: tuple[int, int] = (8, 45),
    sat_min: int = 55,
    val_min: int = 45,
) -> dict:
    """
    返回 dict：
        mask      : 饰品像素掩膜（原图大小，uint8 0/255）
        rgb       : 代表色 (R,G,B)，mask 内像素的中位数
        lab       : 代表色对应的 Lab (OpenCV 尺度换算成标准 0~100/-128~127)
        bbox      : (x, y, w, h)
        area_ratio: 饰品像素占全图比例
        ok        : 是否找到足够大的饰品
    """
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # 1. 金色筛选（色相窗口按色卡自动放宽，先粗筛）
    lower = np.array([hue_range[0], sat_min, val_min], np.uint8)
    upper = np.array([hue_range[1], 255, 255], np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    # 2. 排除色卡 + 日期水印
    patches = detect_card_patches(rgb)
    quad = detect_card_quad(rgb) if patches else None
    forbid = cv2.bitwise_or(_exclude_card_mask(rgb.shape, quad), _exclude_watermark(rgb.shape))
    mask[forbid > 0] = 0

    # 3. 形态学清理（核要小：细金链用大核会被直接腐蚀掉）
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)

    # 4. 取最大连通块
    #    关键：用"色卡金色块的色相"当参照。
    #    包装胶带是黄绿色（比金色更偏绿约 15 个色相单位），偏色照片里两者绝对色相都会漂，
    #    但"相对色卡的差距"是稳的，所以按差值筛。
    gold_hue = _gold_reference_hue(patches)
    base_tol = 10.0 if gold_hue is not None else 34.0

    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_i, best_area = -1, 0
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a <= best_area:
            continue
        med = np.median(rgb[labels == i], axis=0)
        comp_hue = _hue_of(med)
        # 面积很小（细金链）时放宽色相容差：
        # 细链像素少、和背景混色严重，色相会偏；而胶带/背景都是大块，仍然严格筛。
        area_frac = a / float(h * w)
        tol = base_tol + 4.0 if area_frac < 0.003 else base_tol
        if gold_hue is not None and abs(comp_hue - gold_hue) > tol:
            continue
        best_area, best_i = a, i

    area_ratio = best_area / float(h * w)
    if best_i < 0 or area_ratio < min_area_ratio:
        return {"mask": np.zeros((h, w), np.uint8), "rgb": (0, 0, 0),
                "lab": (0.0, 0.0, 0.0), "bbox": (0, 0, 0, 0),
                "area_ratio": float(area_ratio), "ok": False}

    # 4.5 合并碎片：细金链会被切成好几段，只取最大段会量偏。
    #     把"颜色和最大段几乎一样"的其他块也算进来（ΔE < 4）。
    from .cv_pipeline import delta_e00
    best_rgb = np.median(rgb[labels == best_i], axis=0)

    def _to_lab(v):
        lab = cv2.cvtColor(np.uint8([[v]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float64)
        return np.array([lab[0] * 100.0 / 255.0, lab[1] - 128.0, lab[2] - 128.0])

    best_lab = _to_lab(best_rgb)
    merged = (labels == best_i)
    min_piece = 0.00002 * h * w     # 太小的碎片不要（噪点）
    for i in range(1, n):
        if i == best_i:
            continue
        a = stats[i, cv2.CC_STAT_AREA]
        if a < min_piece:
            continue
        med = np.median(rgb[labels == i], axis=0)
        if gold_hue is not None and abs(_hue_of(med) - gold_hue) > base_tol:
            continue
        if delta_e00(_to_lab(med), best_lab) < 4.0:
            merged |= (labels == i)

    sample_mask = merged.astype(np.uint8) * 255
    ys, xs = np.where(merged)
    x, y = int(xs.min()), int(ys.min())
    ww, hh = int(xs.max() - x + 1), int(ys.max() - y + 1)
    area_ratio = float(merged.sum()) / float(h * w)

    # 5. 代表色：中位数比均值抗反光
    pixels = rgb[sample_mask > 0]
    med = np.median(pixels, axis=0)
    rgb_repr = tuple(int(round(v)) for v in med)

    lab = cv2.cvtColor(np.uint8([[med]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    lab_std = (float(lab[0] * 100.0 / 255.0), float(lab[1] - 128.0), float(lab[2] - 128.0))

    return {
        "mask": sample_mask,
        "rgb": rgb_repr,
        "lab": lab_std,
        "bbox": (int(x), int(y), int(ww), int(hh)),
        "area_ratio": float(area_ratio),
        "ok": True,
    }


def draw_sample_debug(rgb: np.ndarray, result: dict) -> np.ndarray:
    """把抠出来的饰品区域涂成绿色半透明，并画框，方便人眼检查。"""
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask = result["mask"]
    if result["ok"]:
        overlay = out.copy()
        overlay[mask > 0] = (0, 255, 0)
        out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
        x, y, w, h = result["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), max(2, out.shape[1] // 900))
    else:
        cv2.putText(out, "NO SAMPLE", (30, 80), cv2.FONT_HERSHEY_SIMPLEX,
                    2.0, (0, 0, 255), max(3, out.shape[1] // 900))
    return out
