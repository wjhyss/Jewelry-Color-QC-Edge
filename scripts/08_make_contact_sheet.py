"""
课题06 · 生成"分组核对"网页
===========================

问题：360 张照片没有任何标签，不知道哪张是哪件饰品。
办法：按 EXIF 拍摄时间自动切成"拍摄块"（拍完一件停一下、再拍下一件），
      给每个块生成一个缩略图墙，人扫一眼就能确认"这几张是同一件"。

产出：
  reports/thumbs/*.jpg        每张照片的饰品局部缩略图
  reports/分组核对.html       按拍摄块分组的核对页

怎么用：
  1. 用浏览器打开 reports/分组核对.html
  2. 看每个块里的照片是不是同一件饰品
  3. 把每块对应的样品编号记下来，填到 reports/块标签.csv（脚本会生成模板）

用法：
  python scripts/08_make_contact_sheet.py
"""

from __future__ import annotations

import base64
import csv
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cv_pipeline import imread_unicode, imwrite_unicode  # noqa: E402
from src.sample_detect import extract_sample  # noqa: E402

SRC = os.path.join("数据采集A", "数据采集A")
INV = os.path.join("reports", "照片盘点.csv")
MEAS = os.path.join("reports", "样品测量.csv")
THUMB_DIR = os.path.join("reports", "thumbs")
OUT_HTML = os.path.join("reports", "分组核对.html")
OUT_LABEL = os.path.join("reports", "块标签模板.csv")

GAP_SEC = 15          # 间隔超过 15 秒算"换了一件"
THUMB_SIZE = 240      # 缩略图边长


def load_inventory():
    rows = []
    if not os.path.exists(INV):
        return rows
    for r in csv.DictReader(open(INV, encoding="utf-8-sig")):
        rows.append(r)
    return rows


def load_measure():
    m = {}
    if not os.path.exists(MEAS):
        return m
    for r in csv.DictReader(open(MEAS, encoding="utf-8-sig")):
        m[r["filename"]] = r
    return m


def make_thumb(name: str) -> str | None:
    """裁出饰品周围的正方形缩略图，存成 jpg，返回文件名。"""
    out_name = os.path.splitext(name)[0] + ".jpg"
    out_path = os.path.join(THUMB_DIR, out_name)
    if os.path.exists(out_path):
        return out_name

    rgb = imread_unicode(os.path.join(SRC, name), "rgb")
    if rgb is None:
        return None
    res = extract_sample(rgb)

    h, w = rgb.shape[:2]
    if res["ok"]:
        x, y, bw, bh = res["bbox"]
        cx, cy = x + bw / 2, y + bh / 2
        side = max(bw, bh) * 1.7
        side = max(side, THUMB_SIZE)
        x0 = int(max(cx - side / 2, 0))
        y0 = int(max(cy - side / 2, 0))
        x1 = int(min(x0 + side, w))
        y1 = int(min(y0 + side, h))
        crop = rgb[y0:y1, x0:x1]
    else:
        crop = rgb

    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (THUMB_SIZE, THUMB_SIZE), interpolation=cv2.INTER_AREA)
    imwrite_unicode(out_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    return out_name


def split_blocks(inv_rows):
    """按时间间隔切块，返回 [[row, row, ...], ...]"""
    blocks = []
    cur = []
    prev = None
    for r in inv_rows:
        if not r.get("shot_time"):
            continue
        gap = None
        if prev is not None:
            try:
                from datetime import datetime
                fmt = "%Y:%m:%d %H:%M:%S"
                gap = (datetime.strptime(r["shot_time"], fmt) -
                       datetime.strptime(prev, fmt)).total_seconds()
            except ValueError:
                gap = None
        if gap is not None and gap >= GAP_SEC and cur:
            blocks.append(cur)
            cur = []
        cur.append(r)
        prev = r["shot_time"]
    if cur:
        blocks.append(cur)
    return blocks


def main():
    os.makedirs(THUMB_DIR, exist_ok=True)
    inv = load_inventory()
    meas = load_measure()
    if not inv:
        raise SystemExit("先跑 scripts/01_inventory.py")

    blocks = split_blocks(inv)
    print(f"[分组] {len(inv)} 张 → {len(blocks)} 个拍摄块")

    cards_html = []
    label_rows = []

    for bi, block in enumerate(blocks, 1):
        times = [r["shot_time"] for r in block if r.get("shot_time")]
        des = [float(meas[r["filename"]]["min_delta_e"]) for r in block if r["filename"] in meas]
        nearest = [meas[r["filename"]]["nearest_patch"] for r in block if r["filename"] in meas]

        def thumb_tag(r):
            t = make_thumb(r["filename"])
            info = meas.get(r["filename"])
            cap = r["filename"]
            if info:
                cap += f"<br><b>ΔE {info['min_delta_e']}</b> {info['nearest_patch']}"
            if t:
                return (f'<figure><img src="thumbs/{t}" loading="lazy">'
                        f'<figcaption>{cap}</figcaption></figure>')
            return f'<figure><div class="miss">无图</div><figcaption>{cap}</figcaption></figure>'

        figs = "\n".join(thumb_tag(r) for r in block)
        summary = ""
        if des:
            summary = (f"ΔE 均值 {sum(des)/len(des):.2f}　"
                       f"最像：{max(set(nearest), key=nearest.count) if nearest else '-'}")
        cards_html.append(f"""
<section class="blk">
  <h2>块 {bi:02d} <span class="meta">{times[0][11:] if times else ''} ~ {times[-1][11:] if times else ''}
   · {len(block)} 张 · {summary}</span></h2>
  <div class="grid">{figs}</div>
  <div class="assign">第 {bi:02d} 块 → 样品编号 <input placeholder="如 S01">，
      条件 <input placeholder="standard/cardlight/carddark"></div>
</section>""")

        label_rows.append({"block": bi, "count": len(block),
                           "first": block[0]["filename"], "last": block[-1]["filename"],
                           "time_from": times[0] if times else "", "time_to": times[-1] if times else "",
                           "sample_id": "", "condition": ""})

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>课题06 · 拍摄分组核对</title>
<style>
 body{{font-family:-apple-system,"Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8;color:#222}}
 header{{position:sticky;top:0;background:#fff;padding:14px 20px;border-bottom:1px solid #e3e5e8;z-index:9}}
 h1{{font-size:18px;margin:0 0 6px}}
 .hint{{font-size:13px;color:#666}}
 section.blk{{background:#fff;margin:16px 20px;border-radius:10px;padding:14px 16px;box-shadow:0 1px 3px rgba(0,0,0,.06)}}
 h2{{font-size:15px;margin:0 0 10px}}
 .meta{{font-weight:400;color:#777;font-size:13px;margin-left:8px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}}
 figure{{margin:0;background:#fafafa;border:1px solid #eee;border-radius:8px;padding:6px}}
 img{{width:100%;border-radius:6px;display:block}}
 figcaption{{font-size:11px;color:#555;margin-top:4px;line-height:1.4;word-break:break-all}}
 .miss{{height:150px;display:flex;align-items:center;justify-content:center;color:#bbb;font-size:12px}}
 .assign{{margin-top:10px;font-size:13px;color:#444}}
 .assign input{{width:110px;padding:4px 6px;border:1px solid #ccc;border-radius:4px;margin:0 6px}}
</style></head><body>
<header>
  <h1>课题06 · 拍摄分组核对（共 {len(blocks)} 块 / {len(inv)} 张）</h1>
  <div class="hint">判断依据：拍摄时间停顿 ≥ {GAP_SEC} 秒视为换了一件。缩略图已裁到饰品附近。
  确认每块里是不是同一件饰品，把样品编号填到 reports/块标签模板.csv 的 sample_id 列。</div>
</header>
{''.join(cards_html)}
</body></html>"""

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    with open(OUT_LABEL, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(label_rows[0].keys()))
        w.writeheader()
        w.writerows(label_rows)

    print(f"[输出] {OUT_HTML}")
    print(f"[模板] {OUT_LABEL}")
    print(f"[缩略图] {THUMB_DIR}")


if __name__ == "__main__":
    main()
