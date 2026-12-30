"""
课题06 · 色彩校准效果验证（留一法）
===================================

问题：3 个增益够不够？还是必须用 3×3 矩阵？
方法：拿 5 个色块里的 4 个拟合，预测剩下的第 5 个，
      看预测值和真实基准差多少。这叫"留一法交叉验证"。

如果全矩阵明显比增益好 → 说明相机有串色，值得用矩阵
如果两者差不多 → 用增益，更稳更简单

用法：
  python scripts/05_test_calibration.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.calibrate import fit_gain_model, fit_matrix_model  # noqa: E402

CSV_PATH = os.path.join("reports", "色卡读数.csv")
REF_PATH = os.path.join("checkpoints", "card_reference.json")


def main():
    with open(REF_PATH, "r", encoding="utf-8") as f:
        ref_cfg = json.load(f)
    names = list(ref_cfg["reference_rgb"].keys())
    ref = np.array([ref_cfg["reference_rgb"][n] for n in names], dtype=np.float64)

    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8-sig")))
    print(f"[数据] {len(rows)} 张照片，{len(names)} 个色块")

    raw_err, gain_err, mat_err = [], [], []

    for r in rows:
        meas = np.array([_parse(r[n]) for n in names], dtype=np.float64)

        # 不校正的原始误差（相对基准）
        raw_err.append(np.mean(np.abs(meas - ref)))

        # 留一法
        for hold in range(5):
            idx = [i for i in range(5) if i != hold]
            m_train, r_train = meas[idx], ref[idx]
            m_test, r_test = meas[hold:hold + 1], ref[hold:hold + 1]

            g = fit_gain_model(m_train, r_train)
            gain_pred = m_test * g.reshape(1, 3)
            gain_err.append(np.mean(np.abs(gain_pred - r_test)))

            M = fit_matrix_model(m_train, r_train)
            mat_pred = m_test @ M.T
            mat_err.append(np.mean(np.abs(mat_pred - r_test)))

    raw_err = np.array(raw_err)
    gain_err = np.array(gain_err)
    mat_err = np.array(mat_err)

    print("\n=== 留一法预测误差（RGB 0~255 尺度，越小越好）===")
    print(f"  不校正          : 平均 {raw_err.mean():6.2f}   中位 {np.median(raw_err):6.2f}")
    print(f"  增益模型 (3 参数): 平均 {gain_err.mean():6.2f}   中位 {np.median(gain_err):6.2f}")
    print(f"  全矩阵 (9 参数)  : 平均 {mat_err.mean():6.2f}   中位 {np.median(mat_err):6.2f}")
    print(f"\n  增益模型把误差降低了 {100 * (1 - gain_err.mean() / raw_err.mean()):.1f}%")
    print(f"  全矩阵把误差降低了 {100 * (1 - mat_err.mean() / raw_err.mean()):.1f}%")

    diff = gain_err.mean() - mat_err.mean()
    if diff > 0.5:
        print(f"\n[结论] 全矩阵比增益好 {diff:.2f}，说明相机有串色，建议用全矩阵")
    else:
        print(f"\n[结论] 两者差距只有 {diff:.2f}，用增益模型更稳（参数少、不易过拟合）")


def _parse(s: str):
    """CSV 里存的是 '(131, 136, 124)' 这种字符串。"""
    s = s.strip().strip("()[]")
    return [float(x) for x in s.split(",")]


if __name__ == "__main__":
    main()
