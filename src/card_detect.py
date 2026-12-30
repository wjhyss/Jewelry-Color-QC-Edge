"""
课题06 · 色卡自动识别
=====================

输入一张照片，输出色卡上 5 个圆形色块的名字和实际 RGB。

为什么需要这一步？
------------------
相机拍出来的颜色不是"真实颜色"：灯光偏暖、白平衡漂移、镜头暗角……
色卡是"标准答案"——我们知道这 5 个圆本来是啥颜色。
用"照片里读到的颜色"对比"它本来该是什么颜色"，就能反推相机的偏差，
再把整张图的颜色校正回来。这叫**色卡标定**。

色卡（福瑞徕电镀色卡）从左到右：
    NO.5 白K → NO.4 18K → NO.3 24K → NO.2 香槟红 → NO.1 香槟金

怎么找？
--------
1. 色卡是画面里唯一的"大块黑色" → 先找黑色矩形
2. 矩形里有 5 个"亮色圆点" → 用圆形度筛出来
3. 5 个圆点排成一条线 → 按长轴方向排序
4. 判断方向：白K 最不鲜艳（低彩度），香槟红 最红（a* 最大）
   靠这个能认出哪头是 NO.5、哪头是 NO.1，不怕卡片放反

用法
----
    from src.card_detect import detect_card_patches, draw_debug
    patches = detect_card_patches(rgb)     # rgb = np.uint8 (H,W,3) RGB
    for p in patches:
        print(p.name, p.rgb)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# 从左到右（卡片正放时）的官方名称
PATCH_NAMES_L2R = ["NO.5 白K", "NO.4 18K", "NO.3 24K", "NO.2 香槟红", "NO.1 香槟金"]


@dataclass
class Patch:
    """一个色块：叫什么名字、照片里读到的 RGB 是多少、圆心和半径。"""
    name: str
    rgb: tuple[int, int, int]
    cx: float
    cy: float
    r: float

    def __repr__(self) -> str:
        return f"<{self.name} rgb={self.rgb} @({self.cx:.0f},{self.cy:.0f}) r={self.r:.0f}>"


# ──────────────────────────────────────────────
# 第 1 步：找黑色色卡
# ──────────────────────────────────────────────

def _find_dark_card(hsv: np.ndarray) -> np.ndarray | None:
    """
    在 HSV 图里找那块"大黑卡"，返回它的最小外接矩形（4 个角点）。
    找不到返回 None。
    """
    v = hsv[:, :, 2]
    # 黑色：明度很低。阈值给 85 是留余量，卡片可能有反光
    mask = (v < 85).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)  # 补掉反光造成的洞
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)   # 去掉零碎黑点

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_rect = None
    best_area = 0.0
    img_area = hsv.shape[0] * hsv.shape[1]

    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.004 * img_area:      # 太小的不要（至少占画面 0.4%）
            continue
        rect = cv2.minAreaRect(c)
        (_cx, _cy), (w, h), _ang = rect
        if w < 10 or h < 10:
            continue
        long_side, short_side = max(w, h), min(w, h)
        aspect = long_side / short_side
        if not (1.3 <= aspect <= 6.0):   # 色卡是长条形
            continue
        fill = area / (w * h)            # 矩形填充率，判断是不是真的矩形
        if fill < 0.55:
            continue
        if area > best_area:
            best_area = area
            best_rect = rect

    if best_rect is None:
        return None
    return cv2.boxPoints(best_rect)      # (4,2) 四个角点


# ──────────────────────────────────────────────
# 第 2 步：在色卡里找 5 个圆形色块
# ──────────────────────────────────────────────

def _find_circles_in_card(rgb: np.ndarray, card_quad: np.ndarray) -> list[tuple[float, float, float]]:
    """
    只在色卡范围内找亮色圆点，返回 [(cx, cy, r), ...]。
    找不到足够圆点就返回空列表。
    """
    h, w = rgb.shape[:2]
    card_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(card_mask, [card_quad.astype(np.int32)], 255)

    # 在卡片内部，色块是"比卡片背景亮得多"的圆形
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)

    bright = ((v > 95) & (card_mask > 0)).astype(np.uint8) * 255
    # 开运算去掉细线、文字
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, k, iterations=1)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, k, iterations=2)

    n, labels, stats, cents = cv2.connectedComponentsWithStats(bright, connectivity=8)
    card_area = float(cv2.countNonZero(card_mask))
    cands = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        # 实测：每个色块约占卡片面积的 2.4%，给一个宽松但安全的窗口
        if area < 0.008 * card_area:     # 太小（文字、logo 碎片）
            continue
        if area > 0.045 * card_area:     # 太大（不是单个色块）
            continue
        if ww < 6 or hh < 6:
            continue
        ar = max(ww, hh) / min(ww, hh)
        if ar > 1.6:                     # 不像圆
            continue
        cnts, _ = cv2.findContours((labels[y:y+hh, x:x+ww] == i).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        circularity = 4 * np.pi * area / (peri * peri)
        if circularity < 0.55:           # 圆形度不够
            continue
        r = float(np.sqrt(area / np.pi))
        cands.append((float(cents[i][0]), float(cents[i][1]), r, circularity))

    if len(cands) < 5:
        return []

    # 只保留半径接近的 5 个（色块大小一致）
    radii = np.array([c[2] for c in cands], dtype=np.float32)
    med = float(np.median(radii))
    same_size = [c for c in cands if 0.7 * med <= c[2] <= 1.35 * med]
    if len(same_size) < 5:
        same_size = cands

    # 按圆形度优先 + 找共线组合
    same_size.sort(key=lambda c: -c[3])
    best = None
    for combo in _combinations(same_size[:10], 5):
        pts = np.array([[c[0], c[1]] for c in combo], dtype=np.float32)
        if not _is_collinear(pts):
            continue
        # 排序后间距要均匀
        ordered = _sort_along_axis(pts)
        d = np.linalg.norm(np.diff(ordered, axis=0), axis=1)
        if len(d) != 4 or d.mean() <= 0:
            continue
        uniformity = d.std() / d.mean()
        score = uniformity + np.mean([1 - c[3] for c in combo])
        if best is None or score < best[0]:
            best = (score, combo)
    if best is None:
        return []

    combo = best[1]
    return [(c[0], c[1], c[2]) for c in combo]


def _combinations(items, k):
    """从 items 里挑 k 个的所有组合（不用 itertools 是为了读起来直观）。"""
    from itertools import combinations
    return list(combinations(items, k))


def _sort_along_axis(pts: np.ndarray) -> np.ndarray:
    """把点按它们的主方向排成一列（不管卡片是横是竖是斜）。"""
    mean = pts.mean(axis=0)
    centered = pts - mean
    # PCA：第一主成分就是 5 个点排成的直线方向
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    proj = centered @ direction
    return pts[np.argsort(proj)]


def _is_collinear(pts: np.ndarray, tol: float = 0.045) -> bool:
    """5 个点是不是差不多在一条直线上。"""
    mean = pts.mean(axis=0)
    centered = pts - mean
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    normal = np.array([-direction[1], direction[0]])
    residual = np.abs(centered @ normal)
    length = np.linalg.norm(centered @ direction).max()
    if length <= 0:
        return False
    return float(residual.max() / length) < tol


# ──────────────────────────────────────────────
# 第 3 步：认出每个圆点是哪一号色
# ──────────────────────────────────────────────

def _read_patch_rgb(rgb: np.ndarray, cx: float, cy: float, r: float) -> tuple[int, int, int]:
    """在圆心周围取一个半径 0.55r 的小圆，算平均 RGB（避开边缘反光）。"""
    h, w = rgb.shape[:2]
    rr = max(int(r * 0.55), 3)
    x0, y0 = int(round(cx)) - rr, int(round(cy)) - rr
    x1, y1 = int(round(cx)) + rr, int(round(cy)) + rr
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0)

    yy, xx = np.mgrid[y0:y1, x0:x1]
    circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= (rr * 0.9) ** 2
    patch = rgb[y0:y1, x0:x1][circle]
    if patch.size == 0:
        return (0, 0, 0)
    # 用中位数比均值抗反光
    med = np.median(patch, axis=0)
    return tuple(int(round(x)) for x in med)


def _lab_chroma_and_a(rgb_triple) -> tuple[float, float]:
    """把 RGB 转 Lab，返回 (彩度C, a*)。用来判断 5 个色块的排列方向。"""
    arr = np.array(rgb_triple, dtype=np.float32) / 255.0
    lab = cv2.cvtColor(np.uint8([[arr * 255]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    L = lab[0] * 100.0 / 255.0
    a = lab[1] - 128.0
    b = lab[2] - 128.0
    return float(np.hypot(a, b)), float(a)


# ──────────────────────────────────────────────
# 第 3.5 步：几何兜底
# 实测 5 张真实照片，色块在卡片上的相对位置非常稳定：
#   长边方向 15.2% / 32.8% / 50.3% / 67.8% / 85.2%，短边方向 51.7%
#   半径 = 长边的 5.5%
# 万一色块粘连、反光导致连通域合并，就直接按这个比例去"卡点采样"。
# ──────────────────────────────────────────────

_EXPECT_FRACS = (0.152, 0.328, 0.503, 0.678, 0.852)
_EXPECT_SHORT = 0.517
_EXPECT_RADIUS = 0.055


def _order_quad(quad: np.ndarray) -> np.ndarray:
    """把 4 个角点按绕中心的角度排序，保证每次顺序一致。"""
    c = quad.mean(axis=0)
    ang = np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0])
    return quad[np.argsort(ang)]


def _card_axes(quad: np.ndarray):
    """
    返回 (origin, u, v, Lu, Lv)：
      origin = 长边起点，u = 长边方向向量，v = 短边方向向量
      Lu/Lv  = 长边/短边长度
    """
    q = _order_quad(quad)
    edges = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    if edges[0] >= edges[1]:
        origin = q[0]
        u = q[1] - q[0]
        v = q[3] - q[0]
        Lu, Lv = edges[0], edges[3]
    else:
        origin = q[1]
        u = q[2] - q[1]
        v = q[0] - q[1]
        Lu, Lv = edges[1], edges[0]
    return origin, u, v, float(Lu), float(Lv)


def _sample_geometric(rgb: np.ndarray, quad: np.ndarray):
    """按标准比例直接在卡片上取 5 个点，返回 readings 列表。"""
    origin, u, v, Lu, _Lv = _card_axes(quad)
    r = _EXPECT_RADIUS * Lu
    readings = []
    for f in _EXPECT_FRACS:
        p = origin + u * f + v * _EXPECT_SHORT
        cx, cy = float(p[0]), float(p[1])
        readings.append((cx, cy, r, _read_patch_rgb(rgb, cx, cy, r)))
    return readings


def _orient_readings(readings: list):
    """
    判断 5 个色块的左右方向。
    正放时最左边是 NO.5 白K（彩度最低），最右边附近是 NO.2 香槟红（a* 最大）。
    """
    if len(readings) != 5:
        return readings
    chromas = [_lab_chroma_and_a(r[3])[0] for r in readings]
    a_vals = [_lab_chroma_and_a(r[3])[1] for r in readings]

    # 白K 应该在一头；如果它在另一头，就反转
    if chromas[0] > chromas[-1]:
        readings = readings[::-1]
        a_vals = a_vals[::-1]

    # 再验一次：最红的是 NO.2，位置应该在右数第 2 个（索引 3）
    if int(np.argmax(a_vals)) < 2:
        readings = readings[::-1]
    return readings


def _refine_centers(rgb: np.ndarray, readings: list, long_side: float) -> list:
    """
    局部吸附：在预期位置附近找"最亮的圆心"。

    为什么需要？
    ------------
    黑卡检测出来的外接矩形可能比真实卡片大一点（把阴影也算进去了），
    按比例采样时，最边上的两个色块就容易偏出去读到黑色卡片，读数变成 (34,32,17)。
    实测 360 张里有 90 张出现过这种偏移，集中在两端的白K和香槟金。

    做法：先把亮度做均值模糊（相当于每个位置算一个圆盘的亮度），
    再在 ±5% 长边范围内找峰值位置。窗口小于色块间距的一半，不会跳到隔壁色块。
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    # 模糊核大小取色块半径，只算一次
    k = max(int(np.mean([r for (_cx, _cy, r, _rgb) in readings])), 3)
    blur = cv2.boxFilter(v, -1, (2 * k + 1, 2 * k + 1), normalize=True)

    out = []
    for (cx, cy, r, _rgb) in readings:
        best = None
        # 两级窗口：先小窗找，如果读出来还是暗的（说明偏得比较多），再放大窗口重找
        for ratio in (0.05, 0.10):
            half = max(int(ratio * long_side), 6)
            x0, x1 = max(int(cx) - half, 0), min(int(cx) + half + 1, rgb.shape[1])
            y0, y1 = max(int(cy) - half, 0), min(int(cy) + half + 1, rgb.shape[0])
            if x1 <= x0 or y1 <= y0:
                break
            roi = blur[y0:y1, x0:x1]
            dy, dx = np.unravel_index(int(np.argmax(roi)), roi.shape)
            nx, ny = float(x0 + dx), float(y0 + dy)
            cand = (nx, ny, r, _read_patch_rgb(rgb, nx, ny, r))
            if best is None or max(cand[3]) > max(best[3]):
                best = cand
            if max(cand[3]) >= 70:      # 够亮了，不用再扩大
                break
        if best is None:
            best = (cx, cy, r, _rgb)
        out.append(best)
    return out


def detect_card_patches(rgb: np.ndarray) -> list[Patch] | None:
    """
    主入口：输入 RGB 图（uint8，H×W×3），返回按 NO.5→NO.1 顺序排好的 5 个 Patch。
    找不到色卡返回 None。
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("需要 RGB 三通道图")

    # 统一缩放到长边 1200，提速且参数稳定
    h, w = rgb.shape[:2]
    scale = 1200.0 / max(h, w)
    small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1 else rgb.copy()

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    quad = _find_dark_card(hsv)
    if quad is None:
        return None

    circles = _find_circles_in_card(small, quad)

    readings = []
    use_geometric = True

    if len(circles) >= 5:
        pts = np.array([[c[0], c[1]] for c in circles], dtype=np.float32)
        ordered = _sort_along_axis(pts)
        r_map = {(round(c[0], 3), round(c[1], 3)): c[2] for c in circles}

        for cx, cy in ordered:
            r = r_map.get((round(float(cx), 3), round(float(cy), 3)), 0.0)
            if r == 0.0:
                r = float(np.mean([c[2] for c in circles]))
            readings.append((float(cx), float(cy), float(r),
                             _read_patch_rgb(small, float(cx), float(cy), float(r))))

        # 校验：检测到的位置是否和标准比例吻合（正反两个方向都试）
        origin, u, v, Lu, _Lv = _card_axes(quad)
        expected = np.array([origin + u * f + v * _EXPECT_SHORT for f in _EXPECT_FRACS])
        detected = np.array([[r[0], r[1]] for r in readings])
        err_fwd = np.linalg.norm(detected - expected, axis=1).max() / Lu
        err_rev = np.linalg.norm(detected - expected[::-1], axis=1).max() / Lu
        if min(err_fwd, err_rev) <= 0.06:
            use_geometric = False

    if use_geometric:
        readings = _sample_geometric(small, quad)

    # 局部吸附，修掉"采样点偏出色块"的问题
    _origin, _u, _v, Lu, _Lv = _card_axes(quad)
    readings = _refine_centers(small, readings, Lu)

    readings = _orient_readings(readings)

    # 坐标换回原图尺度（检测是在缩略图上做的）
    inv = 1.0 / scale if scale < 1 else 1.0

    patches = []
    for name, (cx, cy, r, rgb_triple) in zip(PATCH_NAMES_L2R, readings):
        patches.append(Patch(name=name, rgb=rgb_triple,
                             cx=cx * inv, cy=cy * inv, r=r * inv))
    return patches


# ──────────────────────────────────────────────
# 调试：把找到的结果画在图上
# ──────────────────────────────────────────────

def detect_card_quad(rgb: np.ndarray) -> np.ndarray | None:
    """
    只返回色卡的 4 个角点（原图坐标），不读色块。
    给"排除色卡区域"这种任务用。
    """
    h, w = rgb.shape[:2]
    scale = 1200.0 / max(h, w)
    small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1 else rgb.copy()
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    quad = _find_dark_card(hsv)
    if quad is None:
        return None
    inv = 1.0 / scale if scale < 1 else 1.0
    return quad * inv


def draw_debug(rgb: np.ndarray, patches: list[Patch] | None) -> np.ndarray:
    """返回一张画了圈和标签的图，方便人眼检查检测对不对。"""
    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # 字号/线宽随图片大小缩放，保证大图上看得清
    s = max(out.shape[1] / 1200.0, 1.0)
    thick = max(int(round(3 * s)), 2)
    font = 0.7 * s

    if not patches:
        cv2.putText(out, "NO CARD", (int(30 * s), int(60 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    2.0 * s, (0, 0, 255), thick)
        return out

    xs = [p.cx for p in patches]
    ys = [p.cy for p in patches]
    vertical = (max(ys) - min(ys)) > (max(xs) - min(xs))

    for p in patches:
        cv2.circle(out, (int(p.cx), int(p.cy)), int(p.r), (0, 255, 0), thick)
        if vertical:
            # 竖着摆的卡片：标签放右边，避免叠在一起
            pos = (int(p.cx + p.r * 1.2), int(p.cy + p.r * 0.3))
        else:
            # 横着摆的卡片：标签放上方
            pos = (int(p.cx - p.r), int(p.cy - p.r * 1.3))
        cv2.putText(out, p.name, pos, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 255, 0), thick)
    return out
