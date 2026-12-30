"""
课题06 · 学习式颜色标定（MLP）验证
==================================

思路来自高铭阳：用"同帧 5 个色块的实测 Lab + 饰品 Lab + 白平衡增益"作为输入，
训练一个小 MLP 去预测"该件在标准光下的 Lab"，把跨光照/跨曝光的漂移压下去。

与他的做法不同的是：
  · 目标值不用他的参考库，而是**每件自身在留一法下的中位色**（不需要仪器真值）
  · 严格遵守我们的整组划分：训练组拟合，验证/测试组只评估，不开卷

输出（命令行打印 + reports/标定对比.csv）
    基线（现有增益模型）与 MLP 标定在验证/测试组上的 ΔE 对比

用法
----
    python scripts/19_fit_calib.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.calibrate import apply_model, fit_gain_model  # noqa: E402

try:
    import colour
    def rgb2lab(rgb):
        rgb = np.asarray(rgb, np.float64) / 255.0
        return np.array(colour.XYZ_to_Lab(colour.sRGB_to_XYZ(rgb)))
    def de00(a, b):
        return float(colour.delta_E(a, b, method="CIE 2000"))
except Exception as e:  # pragma: no cover
    raise SystemExit(f"需要 colour-science：{e}")

PATCH_NAMES = ["NO.1 香槟金", "NO.2 香槟红", "NO.3 24K", "NO.4 18K", "NO.5 白K"]


def parse_rgb(s: str) -> np.ndarray:
    return np.array(json.loads(s.replace("'", '"')), np.float64)


def main():
    meas = pd.read_csv("reports/样品测量.csv", encoding="utf-8-sig")
    cards = pd.read_csv("reports/色卡读数.csv", encoding="utf-8-sig")
    labels = pd.read_csv("data/real_labels.csv", encoding="utf-8-sig")
    ref = json.load(open("checkpoints/card_reference.json", encoding="utf-8"))["reference_rgb"]

    # 色卡读数表的列名与标准色名对齐（"NO.1 香槟金" / "NO.5 白K"）
    col_by_name = {}
    for c in cards.columns:
        for n in PATCH_NAMES:
            if c.startswith(n.split()[0]):
                col_by_name[n] = c

    df = meas.merge(cards, on="filename", how="inner").merge(
        labels[["filename", "sample_id", "class_name", "group", "split"]], on="filename", how="inner")
    print(f"[数据] 合并后 {len(df)} 张 / {df.sample_id.nunique()} 件")

    # ── 1. 全局增益模型（只在训练组上拟合，避免开卷）───────────────
    measured = np.array([[parse_rgb(row[col_by_name[n]]) for n in PATCH_NAMES]
                         for _, row in df.iterrows()], np.float64)          # (N,5,3)
    reference = np.array([ref[n] for n in PATCH_NAMES], np.float64)         # (5,3)
    tr_mask = (df["split"] == "train").to_numpy()
    gains = fit_gain_model(measured[tr_mask].reshape(-1, 3),
                           np.tile(reference, (int(tr_mask.sum()), 1)))
    print(f"[基线] 增益 {np.round(gains, 4)}（仅训练组拟合）")

    # ── 2. 特征与基线颜色 ────────────────────────────────────────
    feats, base_lab, sids, splits = [], [], [], []
    for i, row in df.reset_index(drop=True).iterrows():
        item_rgb = np.array([row.sample_R, row.sample_G, row.sample_B], np.float64)
        item_lab = rgb2lab(np.clip(item_rgb * gains, 0, 255))
        patch_lab = np.array([rgb2lab(np.clip(p * gains, 0, 255)) for p in measured[i]])
        feats.append(np.concatenate([item_lab, patch_lab.ravel(), gains,
                                     [patch_lab[:, 0].mean()]]))
        base_lab.append(item_lab)
        sids.append(row.sample_id)
        splits.append(row.split)

    X = np.array(feats)
    base_lab = np.array(base_lab)
    sids = np.array(sids)
    splits = np.array(splits)

    # ── 3. 目标：每件扣除自身后的中位色（留一法）──────────────────
    target = np.zeros_like(base_lab)
    for sid in np.unique(sids):
        idx = np.where(sids == sid)[0]
        for j in idx:
            others = base_lab[np.setdiff1d(idx, [j])]
            target[j] = np.median(others, axis=0)

    # ── 4. 训练 MLP（仅训练组），验证/测试组只评估 ─────────────────
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tr = splits == "train"
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=3000, random_state=0,
                     early_stopping=True, n_iter_no_change=50, learning_rate_init=1e-3),
    )
    model.fit(X[tr], target[tr])
    pred = model.predict(X)

    print("\n[结果] 与“该件留一中位色”的 ΔE00")
    print(f"{'组':<8}{'方法':<10}{'中位':>7}{'均值':>7}{'P90':>7}")
    rows = []
    for split_name, mask in [("train", tr), ("val", splits == "val"), ("test", splits == "test")]:
        if not mask.any():
            continue
        for name, p in [("基线增益", base_lab), ("MLP标定", pred)]:
            d = np.array([de00(p[i], target[i]) for i in np.where(mask)[0]])
            print(f"{split_name:<8}{name:<10}{np.median(d):7.2f}{d.mean():7.2f}"
                  f"{np.percentile(d, 90):7.2f}")
            rows.append({"split": split_name, "method": name, "median": round(float(np.median(d)), 3),
                         "mean": round(float(d.mean()), 3), "p90": round(float(np.percentile(d, 90)), 3)})

    # ── 5. 同件稳定性（同组内，扣除批次差）────────────────────────
    print("\n[稳定性] 同件同组内 ΔE00 两两差的均值（越小越稳）")
    for name, p in [("基线增益", base_lab), ("MLP标定", pred)]:
        vals = []
        for sid in np.unique(sids):
            idx = np.where(sids == sid)[0]
            for j in idx:
                others = base_lab[np.setdiff1d(idx, [j])]
                vals.append(np.mean([de00(p[j], o) for o in others]))
        print(f"  {name:<8} 中位 {np.median(vals):.2f}  均值 {np.mean(vals):.2f}")

    # ── 6. 判别能力：同件 vs 异件（EER）────────────────────────────
    # 参考色只用训练组建，测试组完全不参与；这是真正的开集指标
    canon = {sid: np.median(base_lab[(sids == sid) & tr], axis=0)
             for sid in np.unique(sids[tr])}
    same, diff = [], []
    for i in np.where(splits == "test")[0]:
        for sid, c in canon.items():
            d = de00(base_lab[i], c)
            (same if sid == sids[i] else diff).append(d)
    same, diff = np.array(same), np.array(diff)
    ts = np.arange(0, 20, 0.1)
    frr = np.array([(same > t).mean() for t in ts])
    far = np.array([(diff <= t).mean() for t in ts])
    k = int(np.argmin(np.abs(frr - far)))
    print(f"\n[判别] 测试组 {len(np.where(splits == 'test')[0])} 张，"
          f"同件 {len(same)} 对 / 异件 {len(diff)} 对")
    print(f"  EER {100 * (frr[k] + far[k]) / 2:.1f}% @ ΔE={ts[k]:.1f}"
          f"（同件中位 {np.median(same):.2f}，异件中位 {np.median(diff):.2f}）")
    for t in (3.0, 5.0):
        print(f"  t={t:.0f}: 漏判 FRR {100 * (same > t).mean():.0f}% / 误判 FAR {100 * (diff <= t).mean():.0f}%")

    os.makedirs("reports", exist_ok=True)
    pd.DataFrame(rows).to_csv("reports/标定对比.csv", index=False, encoding="utf-8-sig")
    print("\n[保存] reports/标定对比.csv")


if __name__ == "__main__":
    main()
