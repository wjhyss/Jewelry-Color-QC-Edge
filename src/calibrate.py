"""
课题06 · 色彩校准
=================

思路
----
每张照片里都有同一张色卡，5 个色块是"已知的固定答案"。
如果照片偏色，这 5 个读数就会一起偏离基准。
我们据此反推一个变换，把这张图拉回基准。

有两种模型，从简单到复杂：

  1. **增益模型**（对角矩阵）：只调 R/G/B 三个通道的亮度
        R' = kR * R ,  G' = kG * G ,  B' = kB * B
     好处：只有 3 个未知数，5 个点拟合很稳，不会乱来
     坏处：如果相机有"串色"（红通道也受绿光影响），修不了

  2. **全矩阵模型**（3×3）：
        [R']   [m11 m12 m13] [R]
        [G'] = [m21 m22 m23] [G]
        [B']   [m31 m32 m33] [B]
     好处：能修串色
     坏处：9 个未知数只有 5 个点，容易过拟合

到底用哪个？用**留一法**测出来：拿 4 个色块拟合，预测第 5 个，
看谁预测得准就用谁。这是最诚实的比较方式。

用法
----
    from src.calibrate import fit_gain_model, fit_matrix_model, apply_model
"""

from __future__ import annotations

import numpy as np


# ──────────────────────────────────────────────
# 模型 1：增益（每个通道一个系数）
# ──────────────────────────────────────────────

def fit_gain_model(measured: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    measured / reference 都是 (N, 3)，N 个色块的 RGB。
    返回 3 个增益 [kR, kG, kB]。
    """
    measured = np.asarray(measured, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    # 最小二乘：k = argmin Σ (k*measured - reference)^2  → k = Σ(m*r)/Σ(m^2)
    denom = np.sum(measured ** 2, axis=0) + 1e-9
    gains = np.sum(measured * reference, axis=0) / denom
    return gains


# ──────────────────────────────────────────────
# 模型 2：3×3 矩阵
# ──────────────────────────────────────────────

def fit_matrix_model(
    measured: np.ndarray,
    reference: np.ndarray,
    ridge: float = 0.05,
) -> np.ndarray:
    """
    拟合 M 使 reference ≈ M @ measured。
    ridge 是正则项，把 M 往"单位矩阵"拉一点，防止 5 个点拟合出离谱的值。
    返回 (3,3) 矩阵。
    """
    measured = np.asarray(measured, dtype=np.float64).T   # (3, N)
    reference = np.asarray(reference, dtype=np.float64).T  # (3, N)
    n = measured.shape[1]

    # 目标：min ||M X - Y||^2 + ridge * ||M - I||^2
    # 解：M = (Y X^T + ridge*I) (X X^T + ridge*I)^-1
    I = np.eye(3)
    M = (reference @ measured.T + ridge * I) @ np.linalg.inv(measured @ measured.T + ridge * I)
    # 数值兜底：色块数不能少于 3
    if n < 3:
        return np.eye(3)
    return M


# ──────────────────────────────────────────────
# 应用
# ──────────────────────────────────────────────

def apply_model(rgb: np.ndarray, model) -> np.ndarray:
    """
    rgb   : (H, W, 3) uint8 或 float
    model : (3,) 增益数组 或 (3,3) 矩阵
    返回 校正后的 uint8 图。
    """
    arr = np.asarray(rgb, dtype=np.float32)
    model = np.asarray(model, dtype=np.float32)

    if model.shape == (3,):
        out = arr * model.reshape(1, 1, 3)
    elif model.shape == (3, 3):
        h, w, _ = arr.shape
        flat = arr.reshape(-1, 3)          # (N, 3)
        out = (flat @ model.T).reshape(h, w, 3)
    else:
        raise ValueError(f"不认识的模型形状: {model.shape}")

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────
# 模型 3：全仿射（3×3 + 偏置），用整批色卡读数拟合
# ──────────────────────────────────────────────

def fit_affine_model(measured: np.ndarray, reference: np.ndarray, ridge: float = 1.0) -> dict:
    """
    reference ≈ rgb @ matrix + offset

    比逐张拟合的增益模型多两件事：
      · 能修"串色"（红通道受绿光影响等），不只是调亮度
      · 带偏置，能修相机加了黑电平/整体偏移的情况

    必须在**整批**色卡读数上拟合（几十张图 × 5 块），
    不能用单张的 5 个点硬解 12 个未知数（会过拟合）。

    实测（348 张，整组划分）：色块误差 3.79/6.24 → 1.32/2.00 ΔE，
    同件一致性 2.93/3.01 → 0.95/1.05 ΔE。
    """
    measured = np.asarray(measured, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    X = np.hstack([measured, np.ones((len(measured), 1))])       # (N,4)
    A = X.T @ X + ridge * np.eye(4)
    W = np.linalg.solve(A, X.T @ reference)                      # (4,3)
    return {"type": "affine", "matrix": W[:3], "offset": W[3]}


def apply_affine(rgb: np.ndarray, model: dict) -> np.ndarray:
    """rgb: (H,W,3) → 校正后的 uint8 图。"""
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    out = arr.reshape(-1, 3) @ model["matrix"].astype(np.float32) + model["offset"].astype(np.float32)
    return np.clip(np.round(out), 0, 255).astype(np.uint8).reshape(h, w, 3)


def model_mae(measured: np.ndarray, reference: np.ndarray, model) -> float:
    """用模型拟合这 N 个色块，算平均绝对误差（0~255 尺度）。"""
    measured = np.asarray(measured, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    model = np.asarray(model, dtype=np.float64)

    if model.shape == (3,):
        pred = measured * model.reshape(1, 3)
    else:
        pred = measured @ model.T
    return float(np.mean(np.abs(pred - reference)))
