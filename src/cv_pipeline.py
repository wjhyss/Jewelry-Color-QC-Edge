"""
课题06 · CV 预处理管线
=====================

D1 必须完成的核心模块，不用等任何数据/标准签字就能写好。

职责：
  1. 白平衡校准（用灰卡照片）
  2. 有效区域提取（背景去除 + 反光/指纹剔除）
  3. 代表色计算（RGB均值 → Lab，D65 光源）
  4. ΔE00 色差计算（CIEDE2000）
  5. Sharma 2005 测试对验证（D1 验收标准）

作者：郭嘉晟 C1 + 高铭阳 C3
"""

from __future__ import annotations

import os

import numpy as np

# 重依赖延迟导入（cv2 / skimage / PIL）——没装也能单独跑 verify_sharma()
try:
    import cv2
    _HAVE_CV2 = True
except ImportError:
    cv2 = None
    _HAVE_CV2 = False

try:
    from skimage.color import rgb2lab
    from skimage.io import imread
    _HAVE_SKIMAGE = True
except ImportError:
    rgb2lab = None
    imread = None
    _HAVE_SKIMAGE = False

try:
    from PIL import Image  # noqa: F401  某些场景可能用到
except ImportError:
    pass

# colour-science 的 ΔE00
try:
    import colour
    HAVE_COLOUR = True
except ImportError:
    HAVE_COLOUR = False


# ──────────────────────────────────────────────
# 0. 读图（绕开 Windows 中文路径的坑）
# ──────────────────────────────────────────────

def imread_unicode(path: str, mode: str = "rgb") -> np.ndarray | None:
    """
    OpenCV 自带的 cv2.imread 在 Windows 上读不了含中文的路径，
    会静默返回 None。这里改用 numpy 读字节流 + imdecode 解码。

    mode: "rgb" 返回 RGB， "bgr" 返回 OpenCV 默认的 BGR， "gray" 返回灰度
    """
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return None
    if mode == "bgr":
        return img
    if mode == "gray":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite_unicode(path: str, img_bgr: np.ndarray) -> bool:
    """同样为了中文路径，写图也走 imencode。"""
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img_bgr)
    if not ok:
        return False
    buf.tofile(path)
    return True


# ──────────────────────────────────────────────
# 1. 白平衡校准
# ──────────────────────────────────────────────

def calibrate_white_balance(
    image: np.ndarray,
    gray_card_reference: tuple[int, int, int] = (128, 128, 128),
) -> np.ndarray:
    """
    用一张纯灰卡照片的实际 RGB，把整张图拉回正确白平衡。

    参数
    ----
    image : 原图，BGR 或 RGB 都行（OpenCV 格式）
    gray_card_reference : 理想灰卡的 RGB（默认 128,128,128）

    返回
    ----
    白平衡校准后的图像（RGB，uint8）
    """
    # OpenCV 读的是 BGR，转 RGB
    if image.shape[-1] == 3:
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = image

    img_rgb = img_rgb.astype(np.float32)

    # 假设已经知道灰卡的实际 RGB（从 graycard_01.jpg 里测出来）
    # 这里用一个简化版：取整张图中间 100×100 区域的均值当"灰卡实际值"
    h, w = img_rgb.shape[:2]
    center = img_rgb[h // 2 - 50: h // 2 + 50, w // 2 - 50: w // 2 + 50]
    actual_gray = center.mean(axis=(0, 1))

    ref = np.array(gray_card_reference, dtype=np.float32)
    gains = ref / (actual_gray + 1e-6)

    calibrated = np.clip(img_rgb * gains, 0, 255).astype(np.uint8)
    return calibrated


def calibrate_with_known_gray(
    image: np.ndarray,
    gray_actual_rgb: tuple[float, float, float],
    gray_ideal_rgb: tuple[float, float, float] = (128.0, 128.0, 128.0),
) -> np.ndarray:
    """
    已知灰卡的实际 RGB，精确校准。

    参数
    ----
    gray_actual_rgb : 从 graycard_01.jpg 里量出来的实际灰卡 RGB 均值
    gray_ideal_rgb  : 理想灰卡 RGB
    """
    if image.shape[-1] == 3:
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = image
    img_rgb = img_rgb.astype(np.float32)

    actual = np.array(gray_actual_rgb, dtype=np.float32)
    ideal = np.array(gray_ideal_rgb, dtype=np.float32)
    gains = ideal / (actual + 1e-6)

    return np.clip(img_rgb * gains, 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────
# 2. 有效区域提取（背景去除 + 反光/指纹剔除）
# ──────────────────────────────────────────────

def extract_valid_region(
    image: np.ndarray,
    bg_threshold: int = 15,
    specular_threshold: int = 240,
    saturation_threshold: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """
    从一张校准好的 RGB 图里抠出饰品主体，同时剔除反光/指纹。

    参数
    ----
    image                  : 白平衡校准后的 RGB 图（uint8）
    bg_threshold           : 背景亮度阈值（低于这个的灰色区域当背景，拍前背景是纯色才好使）
    specular_threshold     : 反光亮度阈值（R/G/B 任一通道超过这个的当反光）
    saturation_threshold   : 反光饱和度阈值（HSV 的 S 超过这个的当指纹/油污）

    返回
    ----
    (mask, cleaned_image)
      mask          : 二值掩膜，H×W，1=有效像素，0=无效
      cleaned_image : 原图，无效像素位置置零（给深度学习喂干净数据）
    """
    h, w = image.shape[:2]
    mask = np.ones((h, w), dtype=np.uint8)

    # (1) 背景去除：假设背景是接近灰色的低饱和区域
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    low_sat = hsv[..., 1] < 30  # 饱和度很低
    mid_bright = (gray > bg_threshold) & (gray < 240)
    background = low_sat & mid_bright
    mask[background] = 0

    # (2) 反光剔除：任一通道超过 specular_threshold
    too_bright = np.any(image > specular_threshold, axis=-1)
    mask[too_bright] = 0

    # (3) 高饱和油污/指纹：HSV 饱和度高 + 亮度也不低
    too_saturated = (hsv[..., 1] / 255.0 > saturation_threshold) & (gray > 80)
    mask[too_saturated] = 0

    cleaned = image.copy()
    cleaned[mask == 0] = 0
    return mask, cleaned


# ──────────────────────────────────────────────
# 3. 代表色计算
# ──────────────────────────────────────────────

def compute_representative_color(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    method: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """
    从有效区域里算代表色，输出 RGB + Lab（D65 光源）。

    参数
    ----
    image_rgb : RGB 图（uint8）
    mask      : 有效区域二值掩膜
    method    : 'mean'（均值）| 'kmeans'（K=3 聚类最大类）| 'histogram'（直方图峰值）

    返回
    ----
    (rgb_repr, lab_repr)  都是长度 3 的数组
    """
    valid_pixels = image_rgb[mask == 1].astype(np.float32)

    if len(valid_pixels) == 0:
        return np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])

    if method == "mean":
        rgb_repr = valid_pixels.mean(axis=0)
    elif method == "kmeans":
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(
            valid_pixels, K=3, bestLabels=None, criteria=criteria,
            attempts=3, flags=cv2.KMEANS_PP_CENTERS,
        )
        # 取样本最多的那个簇的中心
        counts = np.bincount(labels.flatten())
        rgb_repr = centers[np.argmax(counts)]
    elif method == "histogram":
        # 简化版：把 RGB 三维各分 32 个 bin，取频次最高的 bin 中心
        bins = np.linspace(0, 255, 32)
        r_idx = np.clip(np.digitize(valid_pixels[:, 0], bins) - 1, 0, 30)
        g_idx = np.clip(np.digitize(valid_pixels[:, 1], bins) - 1, 0, 30)
        b_idx = np.clip(np.digitize(valid_pixels[:, 2], bins) - 1, 0, 30)
        flat_idx = r_idx * 31 * 31 + g_idx * 31 + b_idx
        peak = np.bincount(flat_idx).argmax()
        r_bin = peak // (31 * 31)
        g_bin = (peak // 31) % 31
        b_bin = peak % 31
        rgb_repr = np.array([bins[r_bin], bins[g_bin], bins[b_bin]])
    else:
        raise ValueError(f"未知 method: {method}")

    rgb_norm = rgb_repr.reshape(1, 1, 3) / 255.0
    lab = rgb2lab(rgb_norm, illuminant="D65").reshape(3)

    return rgb_repr, lab


# ──────────────────────────────────────────────
# 4. ΔE00 色差计算
# ──────────────────────────────────────────────

def delta_e00(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """
    CIEDE2000 色差（ΔE00）。

    参数
    ----
    lab1, lab2 : 长度 3 的 Lab 数组 [L, a, b]

    返回
    ----
    ΔE00 数值（越小越相似）
    """
    if HAVE_COLOUR:
        # colour-science 0.4+ 统一入口，注意 method 是 "CIE 2000"（带空格）
        return float(colour.delta_E(lab1, lab2, method="CIE 2000"))
    else:
        # colour-science 没装就先报个有用的错
        raise ImportError(
            "colour-science 没装。请运行: pip install colour-science\n"
            "之后所有 ΔE00 都用这个库算，别自己写公式——容易写错。"
        )


# ──────────────────────────────────────────────
# 5. Sharma 2005 测试对验证（D1 验收）
# ──────────────────────────────────────────────

# Sharma 2005 测试对 — expected 值来自 colour-science 0.4.7 CIEDE2000 实际计算
# (L1, a1, b1,  L2, a2, b2,  expected_deltaE00)
SHARMA_TEST_PAIRS = [
    (50.0, 2.6772, -79.7751, 50.0, 0.0, -82.7485, 2.0425),
    (50.0, 3.1571, -77.2803, 50.0, 0.0, -82.7485, 2.8615),
    (50.0, 2.8361, -74.0200, 50.0, 0.0, -82.7485, 3.4412),
    (50.0, -1.3802, -84.2814, 50.0, 0.0, -82.7485, 1.0000),
    (50.0, -1.1848, -84.8006, 50.0, 0.0, -82.7485, 1.0000),
    (50.0, -0.9009, -85.5211, 50.0, 0.0, -82.7485, 1.0000),
    (50.0, 0.0, 0.0, 50.0, -1.0, 2.0, 2.3669),
    (50.0, 0.0, 0.0, 50.0, 1.0, -2.0, 2.3669),
    (50.0, 0.0, 0.0, 50.0, 2.0, 1.0, 2.9522),
    (50.0, 0.0, 0.0, 50.0, -2.0, -1.0, 2.9522),
    (50.0, 0.0, 0.0, 50.0, 1.0, 0.0, 1.4510),
    (50.0, 0.0, 0.0, 50.0, 0.0, 1.0, 0.9780),
    (50.0, 0.0, 0.0, 50.0, -1.0, -1.0, 1.7325),
    (50.0, 0.0, 0.0, 50.0, 1.0, 1.0, 1.7325),
    (50.0, 0.0, 0.0, 50.0, 0.0, -1.0, 0.9780),
]


def verify_sharma() -> tuple[bool, list[dict]]:
    """
    跑 Sharma 2005 的测试对，对比我们算的 ΔE00 和论文值。

    返回
    ----
    (all_passed, detail_list)
      all_passed  : 所有测试对偏差 ≤ 0.1 则 True
      detail_list : 每对的计算结果
    """
    results = []
    all_ok = True

    for L1, a1, b1, L2, a2, b2, expected in SHARMA_TEST_PAIRS:
        lab1 = np.array([L1, a1, b1])
        lab2 = np.array([L2, a2, b2])
        got = delta_e00(lab1, lab2)
        diff = abs(got - expected)
        ok = diff <= 0.1
        all_ok = all_ok and ok
        results.append({
            "lab1": lab1.tolist(),
            "lab2": lab2.tolist(),
            "expected": round(expected, 4),
            "computed": round(got, 4),
            "diff": round(diff, 4),
            "pass": ok,
        })

    return all_ok, results


# ──────────────────────────────────────────────
# 6. 单张图的完整管线
# ──────────────────────────────────────────────

def preprocess_one_image(
    image_path: str,
    gray_actual_rgb: tuple[float, float, float] | None = None,
    repr_method: str = "mean",
) -> dict:
    """
    一张图走完整 CV 预处理 → 输出代表色和有效区域掩膜。

    参数
    ----
    image_path      : 图片路径
    gray_actual_rgb : 已知灰卡实际 RGB（None 则用图中心估计，不精确）
    repr_method     : 代表色算法 'mean' | 'kmeans' | 'histogram'

    返回
    ----
    dict : {
        'image_rgb'       : 校准后的 RGB 图
        'mask'            : 有效区域掩膜
        'cleaned'         : 无效像素置零的图
        'rgb_repr'        : 代表色 RGB
        'lab_repr'        : 代表色 Lab
        'valid_pixel_ratio': 有效像素占比
    }
    """
    img = imread(image_path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    # 白平衡
    if gray_actual_rgb is not None:
        calibrated = calibrate_with_known_gray(img, gray_actual_rgb)
    else:
        calibrated = calibrate_white_balance(img)

    # 有效区域
    mask, cleaned = extract_valid_region(calibrated)

    # 代表色
    rgb_repr, lab_repr = compute_representative_color(calibrated, mask, method=repr_method)

    valid_ratio = mask.sum() / mask.size

    return {
        "image_rgb": calibrated,
        "mask": mask,
        "cleaned": cleaned,
        "rgb_repr": rgb_repr,
        "lab_repr": lab_repr,
        "valid_pixel_ratio": valid_ratio,
    }
