"""
课题06 · 色彩采集方法对比（择优）
==================================

比两处可替换的环节，都用我们的整组划分评估（训练组拟合，验证/测试组只读）：

  A. 颜色校准模型：从"色卡 5 块读数"映射到"标准色"
     A1 对角增益（现有，3 参数）
     A2 全仿射 3×3+偏置（12 参数）
     A3 根多项式二阶 root-polynomial（6 项，业界常用，抗曝光变化）
     A4 完全二阶多项式（9 项）

  B. 饰品代表色：从抠出的像素里算一个代表色
     B1 均值（现有）
     B2 中位数
     B3 截尾均值（按 L* 去掉最亮/最暗各 10%）
     B4 K-means(3) 最大簇（张天伟验证集选出的方法）
     B5 主色众数（Lab 直方图最密格）

输出：reports/色彩方法对比.csv

用法：python scripts/20_compare_color_methods.py
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.calibrate import fit_gain_model  # noqa: E402
from src.cv_pipeline import delta_e00, imread_unicode  # noqa: E402
from src.sample_detect import extract_sample  # noqa: E402

PATCH_NAMES = ["NO.1 香槟金", "NO.2 香槟红", "NO.3 24K", "NO.4 18K", "NO.5 白K"]


def rgb2lab(rgb):
    import colour
    rgb = np.clip(np.asarray(rgb, np.float64), 0, 255) / 255.0
    return np.array(colour.XYZ_to_Lab(colour.sRGB_to_XYZ(rgb)))


def parse_rgb(s: str):
    return np.array(json.loads(s.replace("'", '"')), np.float64)


# ───────────── 校准模型 ─────────────

def feats(rgb, kind):
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    if kind == "affine":
        return np.stack([r, g, b, np.ones_like(r)], 1)
    if kind == "rootpoly":
        return np.stack([r, g, b, np.sqrt(r * g), np.sqrt(r * b), np.sqrt(g * b)], 1)
    if kind == "poly2":
        return np.stack([r, g, b, r * r, g * g, b * b, r * g, r * b, g * b], 1)
    raise ValueError(kind)


def fit_ridge(X, Y, alpha=1.0):
    # 标准化输入与输出；输入里的常数列方差为 0，置 1 避免除零
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-6] = 1.0
    my, sy = Y.mean(0), Y.std(0) + 1e-9
    Xs = (X - mu) / sd
    Ys = (Y - my) / sy
    W = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ Ys)
    return {"mu": mu, "sd": sd, "my": my, "sy": sy, "W": W}


def predict(m, X):
    return ((X - m["mu"]) / m["sd"]) @ m["W"] * m["sy"] + m["my"]


def main():
    meas = pd.read_csv("reports/样品测量.csv", encoding="utf-8-sig")
    cards = pd.read_csv("reports/色卡读数.csv", encoding="utf-8-sig")
    labels = pd.read_csv("data/real_labels.csv", encoding="utf-8-sig")
    ref = json.load(open("checkpoints/card_reference.json", encoding="utf-8"))["reference_rgb"]
    std = json.load(open("checkpoints/standard_v1.json", encoding="utf-8"))["standards"]

    col_by_name = {}
    for c in cards.columns:
        for n in PATCH_NAMES:
            if c.startswith(n.split()[0]):
                col_by_name[n] = c

    df = meas.merge(cards, on="filename").merge(
        labels[["filename", "processed", "sample_id", "class_name", "split"]], on="filename")
    print(f"[数据] {len(df)} 张 / {df.sample_id.nunique()} 件")

    measured = np.array([[parse_rgb(row[col_by_name[n]]) for n in PATCH_NAMES]
                         for _, row in df.iterrows()], np.float64)
    reference = np.array([ref[n] for n in PATCH_NAMES], np.float64)
    tr = (df["split"] == "train").to_numpy()

    rows = []
    fitted = {}
    gains = fit_gain_model(measured[tr].reshape(-1, 3), np.tile(reference, (int(tr.sum()), 1)))
    fitted["A1 对角增益"] = ("gain", gains)
    for name, kind in [("A2 全仿射", "affine"), ("A3 根多项式2", "rootpoly"), ("A4 二阶多项式", "poly2")]:
        fitted[name] = (kind, fit_ridge(feats(measured[tr].reshape(-1, 3), kind),
                                        np.tile(reference, (int(tr.sum()), 1))))

    # ───────────── A. 校准模型 ─────────────
    print("\n[A] 校准模型：把色卡 5 块读数校正到标准色，看与标准的 ΔE")
    print(f"{'模型':<14}{'参数':>5}{'色卡train':>9}{'色卡test':>8}{'件内train':>9}{'件内test':>8}")
    item_rgb = df[["sample_R", "sample_G", "sample_B"]].to_numpy(np.float64)
    for name, (kind, m) in fitted.items():
        params = 3 if kind == "gain" else (12 if kind == "affine" else (18 if kind == "rootpoly" else 27))

        def correct(arr):
            if kind == "gain":
                return arr * m
            return predict(m, feats(arr, kind))

        # 指标1：色卡块与标准的 ΔE
        patch_de = {}
        for split in ["train", "val", "test"]:
            idx = np.where((df["split"] == split).to_numpy())[0]
            if len(idx) == 0:
                patch_de[split] = float("nan")
                continue
            sub = measured[idx]
            corr = correct(sub.reshape(-1, 3)).reshape(sub.shape)
            dv = [delta_e00(rgb2lab(c), rgb2lab(r))
                  for c5, r5 in zip(corr, np.tile(reference, (len(idx), 1, 1)))
                  for c, r in zip(c5, r5)]
            patch_de[split] = float(np.mean(dv))

        # 指标2：校正后的饰品颜色，同件多张之间的一致性（留一法）
        labs = np.array([rgb2lab(c) for c in correct(item_rgb)])
        loo = np.zeros(len(labs))
        for sid in df.sample_id.unique():
            idx = np.where(df.sample_id.values == sid)[0]
            for j in idx:
                others = labs[np.setdiff1d(idx, [j])]
                loo[j] = float(np.mean([delta_e00(labs[j], o) for o in others]))
        item_de = {s: float(np.median(loo[(df["split"] == s).to_numpy()]))
                   for s in ["train", "val", "test"] if (df["split"] == s).any()}

        print(f"{name:<14}{params:>5}{patch_de['train']:>9.2f}{patch_de['test']:>8.2f}"
              f"{item_de.get('train', float('nan')):>9.2f}{item_de.get('test', float('nan')):>8.2f}")
        rows.append({"part": "A校准", "method": name, "params": params,
                     "train": round(patch_de["train"], 3), "test": round(patch_de["test"], 3),
                     "item_train": round(item_de.get("train", float("nan")), 3),
                     "item_test": round(item_de.get("test", float("nan")), 3)})

    # ───────────── B. 代表色 ─────────────
    print("\n[B] 代表色：同一件多张照片之间的一致性（越小越稳）")

    def methods(pix_rgb, pix_lab):
        """返回各方法的代表色（已做增益校正后的 Lab）。"""
        L = pix_lab[:, 0]
        reps = {}
        reps["B1 均值"] = pix_rgb.mean(0)
        reps["B2 中位数"] = np.median(pix_rgb, 0)
        lo, hi = np.percentile(L, [10, 90])
        sel = (L >= lo) & (L <= hi)
        reps["B3 截尾均值"] = pix_rgb[sel].mean(0)
        if len(pix_rgb) > 30:
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
            _, lb, cen = cv2.kmeans(pix_rgb.astype(np.float32), 3, None, crit, 2,
                                    cv2.KMEANS_PP_CENTERS)
            cnt = np.bincount(lb.ravel(), minlength=3)
            reps["B4 K-means主簇"] = cen[int(np.argmax(cnt))].astype(np.float64)
        else:
            reps["B4 K-means主簇"] = reps["B2 中位数"]
        key = np.floor(pix_lab / np.array([5.0, 5.0, 5.0])).astype(np.int32)
        uniq, cnt = np.unique(key, axis=0, return_counts=True)
        reps["B5 主色众数"] = pix_rgb[(key == uniq[int(np.argmax(cnt))]).all(1)].mean(0)
        return {k: rgb2lab(np.clip(v * gains, 0, 255)) for k, v in reps.items()}

    recs = {"B1 均值": [], "B2 中位数": [], "B3 截尾均值": [],
            "B4 K-means主簇": [], "B5 主色众数": []}
    kept, failed = [], 0
    for _, row in df.iterrows():
        raw = os.path.join("数据采集A", "数据采集A", row["filename"])
        rgb = imread_unicode(raw, "rgb")
        s = extract_sample(rgb) if rgb is not None else {"ok": False}
        if not s.get("ok"):
            failed += 1
            continue
        pix = rgb[s["mask"] > 0].astype(np.float64)
        if len(pix) > 40000:
            pix = pix[:: max(1, len(pix) // 40000)]
        m = methods(pix, rgb2lab(pix))
        for k, v in m.items():
            recs[k].append(v)
        kept.append(row)
    print(f"    可用 {len(kept)} 张（失败 {failed}），方法比较基于这 {len(kept)} 张")
    kept_df = pd.DataFrame(kept).reset_index(drop=True)

    print(f"{'方法':<14}{'train':>8}{'val':>8}{'test':>8}{'类一致':>8}")
    for name, labs in recs.items():
        labs = np.array(labs)
        # 留一法：与同件其它照片的中位色比
        d_all = np.zeros(len(labs))
        for sid in kept_df.sample_id.unique():
            idx = np.where(kept_df.sample_id.values == sid)[0]
            for j in idx:
                others = labs[np.setdiff1d(idx, [j])]
                d_all[j] = np.mean([delta_e00(labs[j], o) for o in others])
        line = [name]
        for split in ["train", "val", "test"]:
            idx = np.where(kept_df.split.values == split)[0]
            line.append(np.median(d_all[idx]) if len(idx) else float("nan"))
        # 颜色类别自洽（每件多数类与标签是否一致）
        cls_ok = 0
        for sid in kept_df.sample_id.unique():
            idx = np.where(kept_df.sample_id.values == sid)[0]
            preds = []
            for j in idx:
                preds.append(min(std, key=lambda k: delta_e00(labs[j], np.array(std[k]["Lab_mean"]))))
            label = kept_df.class_name.values[idx[0]]
            top = pd.Series(preds).mode()[0]
            cls_ok += int(std[top]["name"] == label)
        line.append(cls_ok / kept_df.sample_id.nunique())
        print(f"{line[0]:<14}{line[1]:>8.2f}{line[2]:>8.2f}{line[3]:>8.2f}{line[4]:>8.0%}")
        rows.append({"part": "B代表色", "method": name, "params": "-",
                     "train": round(line[1], 3), "val": round(line[2], 3),
                     "test": round(line[3], 3), "class_acc": round(line[4], 4)})

    os.makedirs("reports", exist_ok=True)
    pd.DataFrame(rows).to_csv("reports/色彩方法对比.csv", index=False, encoding="utf-8-sig")
    print("\n[保存] reports/色彩方法对比.csv")


if __name__ == "__main__":
    main()
