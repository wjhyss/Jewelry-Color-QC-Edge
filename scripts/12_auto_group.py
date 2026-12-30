"""
课题06 · 自动分组 + 异常剔除 + 核对页
=====================================

根据采集组确认的拍摄规则：
  · 一共 17 件饰品（验证/测试也用这 17 件）
  · 16 件 × 20 张 + 1 件 × 40 张 = 360 张
  · 普通件：45° 光5 + 暗5，90° 光5 + 暗5
  · 特殊件：45° 光10 + 暗10，90° 光10 + 暗10

做法
----
1. 用"颜色 + 形状"做动态规划，把 360 张切成 17 段（16 段 20 张 + 1 段 40 张）
2. 每段再按拍摄顺序均分成 4 组（普通件每组 5 张，特殊件每组 10 张）
3. 用色卡正反面判别结果给每组标上 A/B 面
4. 质检：挑出"误差极大 / 抠太小 / 色卡读数异常"的图，列进剔除清单
5. 生成核对网页：按饰品分段展示，人眼扫一遍就能确认

产出
----
  reports/自动分组.csv      filename → 样品ID / 组号 / 面 / 质检状态
  reports/剔除清单.csv      建议剔除的图 + 原因
  reports/分组核对_v2.html  按饰品分段的核对页

用法：
  python scripts/12_auto_group.py
"""

from __future__ import annotations

import csv
import os

import numpy as np

MEAS = "reports/样品测量.csv"
INV = "reports/照片盘点.csv"
FACE = "reports/色卡正反面.csv"
CARD = "reports/色卡读数.csv"

OUT_GROUP = "reports/自动分组.csv"
OUT_DROP = "reports/剔除清单.csv"
OUT_HTML = "reports/分组核对_v2.html"

NUM_ITEMS = 17
SEG_LENS = (20, 40)
PATCH_NAMES = ["NO.5 白K", "NO.4 18K", "NO.3 24K", "NO.2 香槟红", "NO.1 香槟金"]

# ── 人工确认的修正（2026-11-19，组长核对缩略图后给出）────────────────
# 1) 前两段其实是同一件细手镯，一共拍了 40 张（就是那件"特殊件"）
FORCE_MERGE = [(0, 1)]
# 2) 原第 16 段（40 张）其实是两件不同的饰品，各 20 张（耳环 / 戒指）
FORCE_SPLIT = [15]

# 3) 已知废图（空镜 / 没拍到饰品）
MANUAL_DROP = {
    "DSC03815.JPG": "废图：画面里没有饰品，只拍到了盒子角落",
}


def load_csv(path):
    if not os.path.exists(path):
        return {}
    return {r[list(r.keys())[0]]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def parse_bbox(s):
    return [float(v) for v in s.split(",")]


def parse_rgb(s):
    return [float(v) for v in s.strip().strip("()[]").split(",")]


def build_features(meas):
    feats = []
    for r in meas:
        b = parse_bbox(r["bbox"])
        w, h = max(b[2], 1), max(b[3], 1)
        px = float(r["area_pct"]) / 100 * 5472 * 3080
        fill = px / (w * h)
        feats.append([
            float(r["sample_L"]), float(r["sample_a"]), float(r["sample_b"]),
            np.log(max(float(r["area_pct"]), 1e-3)),
            np.log(fill + 1e-3),
            np.log(w / h),
            np.log(w), np.log(h),
        ])
    F = np.array(feats, dtype=np.float64)
    return (F - F.mean(axis=0)) / (F.std(axis=0) + 1e-9)


def segment(F, k_target):
    """动态规划：切成 k_target 段，每段长度只能是 20 或 40。"""
    n = len(F)
    INF = 1e18
    dp = np.full((n + 1, k_target + 1), INF)
    prev = np.full((n + 1, k_target + 1), -1, dtype=int)
    prev_len = np.zeros((n + 1, k_target + 1), dtype=int)
    dp[0][0] = 0.0

    for i in range(1, n + 1):
        for k in range(1, k_target + 1):
            for L in SEG_LENS:
                j = i - L
                if j < 0:
                    continue
                seg = F[j:i]
                cost = ((seg - seg.mean(axis=0)) ** 2).sum()
                if dp[j][k - 1] + cost < dp[i][k]:
                    dp[i][k] = dp[j][k - 1] + cost
                    prev[i][k] = j
                    prev_len[i][k] = L

    if dp[n][k_target] >= INF:
        raise SystemExit(f"切不成 {k_target} 段")

    segs = []
    i, k = n, k_target
    while i > 0:
        j = prev[i, k]
        segs.append((j, i, prev_len[i, k]))
        i, k = j, k - 1
    segs.reverse()
    return segs


def apply_corrections(segs):
    """把人工确认的修正套到自动分段结果上。"""
    # 先拆：原第 15 段（0 开始编号）拆成两段
    out = []
    for idx, (a, b, L) in enumerate(segs):
        if idx in FORCE_SPLIT and L >= 40:
            half = L // 2
            out.append((a, a + half, half))
            out.append((a + half, b, L - half))
        else:
            out.append((a, b, L))

    # 再合：把指定的相邻段合并
    merged = []
    skip = set()
    for a_idx, b_idx in FORCE_MERGE:
        skip.add(b_idx)
    i = 0
    while i < len(out):
        if i in skip:
            i += 1
            continue
        partners = [b_idx for a_idx, b_idx in FORCE_MERGE if a_idx == i]
        if partners:
            j = partners[0]
            start, end = out[i][0], out[j][1]
            merged.append((start, end, end - start))
            i = j + 1
        else:
            merged.append(out[i])
            i += 1
    return merged


def main():
    meas = list(csv.DictReader(open(MEAS, encoding="utf-8-sig")))
    meas.sort(key=lambda r: int(r["order"]))
    inv = load_csv(INV)
    face = load_csv(FACE)
    card = load_csv(CARD)

    F = build_features(meas)
    segs = segment(F, NUM_ITEMS)
    segs = apply_corrections(segs)

    # ---------- 质检 ----------
    des = np.array([float(r["min_delta_e"]) for r in meas])
    de_thr = float(np.percentile(des, 99.5))

    rows, drops = [], []
    for si, (a, b, L) in enumerate(segs, 1):
        sid = f"S{si:02d}"
        sub = meas[a:b]
        group_size = L // 4
        for gi, r in enumerate(sub):
            g = gi // group_size + 1
            fn = r["filename"]

            reasons = []
            if fn in MANUAL_DROP:
                reasons.append(MANUAL_DROP[fn])
            if float(r["area_pct"]) < 0.08:
                reasons.append("抠出的饰品太小(<0.08%)")
            if float(r["min_delta_e"]) > de_thr:
                reasons.append(f"ΔE 异常大({r['min_delta_e']}>{de_thr:.2f})")
            # 色卡读数里有暗块 → 说明这张色卡没读全
            if fn in card:
                if any(max(parse_rgb(card[fn][n])) < 70 for n in PATCH_NAMES):
                    reasons.append("色卡有暗块读数")

            f_tag = face.get(fn, {}).get("face", "?")
            f_margin = face.get(fn, {}).get("margin", "")

            rows.append({
                "filename": fn,
                "sample_id": sid,
                "group": g,
                "face": f_tag,
                "face_margin": f_margin,
                "area_pct": r["area_pct"],
                "min_delta_e": r["min_delta_e"],
                "nearest_patch": r["nearest_patch"],
                "qc": "剔除" if reasons else "保留",
                "reason": "；".join(reasons),
            })
            if reasons:
                drops.append({"filename": fn, "sample_id": sid, "reason": "；".join(reasons)})

    with open(OUT_GROUP, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(OUT_DROP, "w", newline="", encoding="utf-8-sig") as f:
        if drops:
            w = csv.DictWriter(f, fieldnames=["filename", "sample_id", "reason"])
            w.writeheader()
            w.writerows(drops)

    # ---------- 核对页 ----------
    sections = []
    for si, (a, b, L) in enumerate(segs, 1):
        sid = f"S{si:02d}"
        sub = [r for r in rows if r["sample_id"] == sid]
        cards = []
        for r in sub:
            thumb = "thumbs/" + os.path.splitext(r["filename"])[0] + ".jpg"
            cls = "drop" if r["qc"] == "剔除" else ""
            cards.append(
                f'<figure class="{cls}"><img src="{thumb}" loading="lazy">'
                f'<figcaption>{r["filename"][:9]}<br>组{r["group"]} {r["face"]}面 '
                f'ΔE{r["min_delta_e"]}</figcaption></figure>'
            )
        lab_mean = np.mean([float(x["area_pct"]) for x in sub])
        sections.append(f"""
<section>
  <h2>{sid} <span>（{L} 张 · 4 组 · 平均面积 {lab_mean:.2f}%）</span></h2>
  <div class="grid">{''.join(cards)}</div>
</section>""")

    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>课题06 · 自动分组核对</title>
<style>
 body{{font-family:-apple-system,"Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8}}
 header{{position:sticky;top:0;background:#fff;padding:12px 20px;border-bottom:1px solid #e3e5e8;z-index:9}}
 h1{{font-size:17px;margin:0 0 4px}} .hint{{font-size:12px;color:#666}}
 section{{background:#fff;margin:14px 20px;border-radius:10px;padding:12px 14px;box-shadow:0 1px 3px rgba(0,0,0,.06)}}
 h2{{font-size:15px;margin:0 0 8px}} h2 span{{font-weight:400;color:#777;font-size:12px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:8px}}
 figure{{margin:0;background:#fafafa;border:1px solid #eee;border-radius:7px;padding:5px}}
 figure.drop{{border-color:#e88;background:#fff5f5}}
 img{{width:100%;border-radius:5px;display:block}}
 figcaption{{font-size:10px;color:#555;margin-top:3px;line-height:1.35;word-break:break-all}}
</style></head><body>
<header><h1>课题06 · 自动分组核对（{NUM_ITEMS} 件 / {len(meas)} 张）</h1>
<div class="hint">按"颜色+形状"自动切成 17 段（16 段 20 张 + 1 段 40 张）。
红框=建议剔除。请确认：每段里的 20 张是不是同一件饰品。</div></header>
{''.join(sections)}
</body></html>"""

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[分组] {len(segs)} 件，长度分布 {[int(s[2]) for s in segs]}")
    print(f"[质检] 建议剔除 {len(drops)} 张")
    for d in drops[:10]:
        print(f"    {d['filename']} ({d['sample_id']}) {d['reason']}")
    print(f"[输出] {OUT_GROUP}")
    print(f"[清单] {OUT_DROP}")
    print(f"[核对] {OUT_HTML}")


if __name__ == "__main__":
    main()
