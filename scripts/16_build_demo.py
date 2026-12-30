"""
课题06 · 生成单文件网页 Demo
============================

目标
----
产出一个 `.html` 文件：
  · 双击就能用（不需要 Python、不需要联网）
  · 直接把照片拖进去就能识别
  · 可以微信/邮件转发给别人

怎么做到"不用 Python 也能推理"？
--------------------------------
我们的模型很小（3 层卷积 + 1 层全连接），
所以把权重导出成 JSON，直接内嵌到网页里，用 JavaScript 算一遍前向传播就够了。
不需要 ONNX、不需要服务器。

网页里做的事情（和 Python 管线一致）：
  1. 用画面里的白纸做白平衡（消除灯光偏色）
  2. 找金色的连通区域 → 裁出饰品
  3. 把裁图缩到 224×224 → 用 JS 跑 CNN → 得到 128 维特征
  4. 先判品类（镯/坠/链/耳/戒），再判具体款式
  5. 量饰品颜色 → 转 Lab → 算和 5 个标准色的 ΔE00 → 判合格

产出
----
  demo/饰品识别Demo.html

用法：
  python scripts/16_build_demo.py
"""

from __future__ import annotations

import base64
import csv
import json
import os

import cv2
import numpy as np
import torch

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cv_pipeline import imread_unicode  # noqa: E402
from src.model import ColorEmbedder  # noqa: E402

OUT_DIR = "demo"
OUT_HTML = os.path.join(OUT_DIR, "饰品识别Demo.html")

EMB = "checkpoints/embedder_hier.pt"
CAT_MODEL = "checkpoints/category_real.pt"
STD_JSON = "checkpoints/standard_v1.json"
THR_JSON = "checkpoints/thresholds_real.json"
ITEM_JSON = "checkpoints/item_names.json"

CAT_NAMES = ["手镯", "吊坠", "项链", "耳饰", "戒指"]
SAMPLE_IDS = ["S01", "S04", "S14"]


# ──────────────────────────────────────────────
# 1. 导出权重（把 BatchNorm 折进卷积，简化 JS 计算）
# ──────────────────────────────────────────────

def fold_bn(conv_w, conv_b, bn_w, bn_b, bn_mean, bn_var, eps=1e-5):
    scale = bn_w / np.sqrt(bn_var + eps)
    w = conv_w * scale.reshape(-1, 1, 1, 1)
    b = (conv_b - bn_mean) * scale + bn_b
    return w, b


def export_embedder() -> dict:
    sd = torch.load(EMB, map_location="cpu", weights_only=True)
    layers = []
    # Sequential 结构：0 Conv, 1 BN, 2 ReLU, 3 Conv, 4 BN, 5 ReLU, 6 Conv, 7 BN, 8 ReLU
    for i in (0, 3, 6):
        bn = i + 1
        w = sd[f"encoder.{i}.weight"].numpy()
        b = sd[f"encoder.{i}.bias"].numpy()
        bw = sd[f"encoder.{bn}.weight"].numpy()
        bb = sd[f"encoder.{bn}.bias"].numpy()
        bm = sd[f"encoder.{bn}.running_mean"].numpy()
        bv = sd[f"encoder.{bn}.running_var"].numpy()
        w, b = fold_bn(w, b, bw, bb, bm, bv)
        layers.append({
            "out": int(w.shape[0]),
            "in": int(w.shape[1]),
            "w": [round(float(x), 6) for x in w.reshape(-1)],
            "b": [round(float(x), 6) for x in b.reshape(-1)],
        })

    fc_w = sd["fc.weight"].numpy()
    fc_b = sd["fc.bias"].numpy()
    return {
        "layers": layers,
        "fc": {
            "w": [round(float(x), 6) for x in fc_w.reshape(-1)],
            "b": [round(float(x), 6) for x in fc_b.reshape(-1)],
        },
    }


def export_head(path: str) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    w = sd["classifier.weight"].numpy()
    b = sd["classifier.bias"].numpy()
    return {
        "w": [round(float(x), 6) for x in w.reshape(-1)],
        "b": [round(float(x), 6) for x in b.reshape(-1)],
        "n": int(w.shape[0]),
    }


def export_heads() -> dict:
    heads = {"category": export_head(CAT_MODEL)}
    for c in CAT_NAMES:
        p = f"checkpoints/sub_{c}.pt"
        if os.path.exists(p):
            heads[f"sub_{c}"] = export_head(p)
    return heads


# ──────────────────────────────────────────────
# 2. 打包示例图片（转成 base64 内嵌）
# ──────────────────────────────────────────────

def pack_samples() -> list[dict]:
    """选每个样品的代表帧：挑"饰品在画面里占比最大"的那张，检测最稳。"""
    rows = list(csv.DictReader(open("reports/自动分组.csv", encoding="utf-8-sig")))
    by_id: dict[str, list[str]] = {}
    for r in rows:
        if r["qc"] == "保留":
            by_id.setdefault(r["sample_id"], []).append(r["filename"])

    # 用全量测量表里的面积挑图
    area = {r["filename"]: float(r["area_pct"])
            for r in csv.DictReader(open("reports/样品测量.csv", encoding="utf-8-sig"))}

    out = []
    for sid in SAMPLE_IDS:
        files = by_id.get(sid, [])
        if not files:
            continue
        fn = max(files, key=lambda f: area.get(f, 0.0))
        img = imread_unicode(os.path.join("数据采集A", "数据采集A", fn), "rgb")
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = 1600.0 / max(h, w)
        small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            continue
        out.append({
            "label": sid,
            "data": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(),
        })
    return out


# ──────────────────────────────────────────────
# 3. 网页模板
# ──────────────────────────────────────────────

TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>课题06 · 仿金饰品色差检测 Demo</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,"Microsoft YaHei",sans-serif;
         background:linear-gradient(160deg,#f7f8fa,#eceff4); color:#1c2024; }
  header { padding:22px 26px 10px; }
  h1 { font-size:20px; margin:0 0 6px; }
  .sub { color:#6b7280; font-size:13px; }
  main { display:grid; grid-template-columns: 1fr 1fr; gap:18px; padding:14px 26px 30px; }
  @media (max-width: 900px){ main{ grid-template-columns:1fr; } }
  .card { background:#fff; border-radius:14px; padding:16px; box-shadow:0 2px 10px rgba(0,0,0,.05); }
  .drop { border:2px dashed #cbd5e1; border-radius:12px; padding:26px; text-align:center;
          color:#64748b; cursor:pointer; transition:.2s; }
  .drop.hot { border-color:#f59e0b; background:#fffbeb; }
  .samples { display:flex; gap:8px; margin-top:12px; flex-wrap:wrap; }
  .samples button { border:0; padding:8px 12px; border-radius:9px; background:#f1f5f9;
                    cursor:pointer; font-size:13px; }
  .samples button:hover { background:#e2e8f0; }
  canvas#view { width:100%; border-radius:10px; margin-top:12px; background:#f8fafc; }
  .res { display:flex; flex-direction:column; gap:10px; }
  .row { display:flex; justify-content:space-between; align-items:baseline;
         padding:10px 12px; border-radius:10px; background:#f8fafc; }
  .k { color:#64748b; font-size:13px; }
  .v { font-size:16px; font-weight:600; }
  .big { font-size:22px; }
  .ok { color:#15803d; } .bad { color:#b91c1c; } .gray { color:#b45309; }
  .hint { font-size:12px; color:#94a3b8; margin-top:10px; line-height:1.6; }
  .bar { height:8px; background:#e5e7eb; border-radius:99px; overflow:hidden; margin-top:6px; }
  .bar > i { display:block; height:100%; background:#f59e0b; }
  #status { font-size:12px; color:#94a3b8; margin-top:8px; min-height:16px; }
  #crop { width:96px; height:96px; border-radius:10px; border:1px solid #e5e7eb; }
</style>
</head>
<body>
<header>
  <h1>课题06 · 仿金饰品色差检测</h1>
  <div class="sub">上传或拖入一张「饰品 + 色卡」照片，自动识别款式、量颜色、判合格</div>
</header>

<main>
  <section class="card">
    <div id="drop" class="drop">
      <div style="font-size:15px;margin-bottom:6px">把照片拖到这里</div>
      <div style="font-size:12px">或点击选择文件（支持 JPG / PNG）</div>
      <input id="file" type="file" accept="image/*" hidden>
    </div>
    <div class="samples" id="samples"></div>
    <canvas id="view"></canvas>
    <div id="status"></div>
  </section>

  <section class="card res">
    <div style="display:flex;gap:12px;align-items:center">
      <canvas id="crop" width="96" height="96"></canvas>
      <div>
        <div class="k">识别到的饰品</div>
        <div id="itemName" class="v big">—</div>
      </div>
    </div>
    <div class="row"><span class="k">品类</span><span id="cat" class="v">—</span></div>
    <div class="row"><span class="k">颜色类别</span><span id="cls" class="v">—</span></div>
    <div class="row"><span class="k">色差 ΔE00</span><span id="de" class="v">—</span></div>
    <div class="row"><span class="k">判定</span><span id="verdict" class="v">—</span></div>
    <div>
      <div class="k">款式置信度</div>
      <div class="bar"><i id="confbar" style="width:0%"></i></div>
    </div>
    <div class="hint">
      ΔE00 ≤ 合格线判为合格。判定链路：白平衡 → 抠饰品 → CNN 认款式 → Lab 比色卡 → ΔE00。<br>
      本页面完全在浏览器本地运行，照片不会上传到任何服务器。
    </div>
    <div id="selftest" class="hint"></div>
  </section>
</main>

<script>
const W = __WEIGHTS__;
const SAMPLES = __SAMPLES__;
const STD = W.standards, THR = W.thresholds, ITEMS = W.items;

/* ---------- 基础数学 ---------- */
function softmax(a){ const m=Math.max(...a); const e=a.map(x=>Math.exp(x-m)); const s=e.reduce((p,c)=>p+c,0); return e.map(x=>x/s); }
function argmax(a){ let k=0; for(let i=1;i<a.length;i++) if(a[i]>a[k]) k=i; return k; }

/* ---------- 卷积前向 ---------- */
function convRelu(input, H, Wd, Cin, layer){
  const k=3, s=2, p=1;
  const outH = Math.floor((H + 2*p - k)/s) + 1;
  const outW = Math.floor((Wd + 2*p - k)/s) + 1;
  const Cout = layer.out;
  const w = layer.w, b = layer.b;
  const out = new Float32Array(outH*outW*Cout);
  for (let oc=0; oc<Cout; oc++){
    const wBase = oc*Cin*9, bb = b[oc];
    for (let y=0; y<outH; y++){
      const iy0 = y*s - p;
      for (let x=0; x<outW; x++){
        const ix0 = x*s - p;
        let acc = bb;
        for (let ky=0; ky<k; ky++){
          const iy = iy0 + ky;
          if (iy<0 || iy>=H) continue;
          for (let kx=0; kx<k; kx++){
            const ix = ix0 + kx;
            if (ix<0 || ix>=Wd) continue;
            const iBase = (iy*Wd + ix)*Cin;
            for (let ic=0; ic<Cin; ic++){
              // 权重的内存顺序是 [out][in][ky][kx]，别写反了
              acc += input[iBase+ic] * w[wBase + ic*9 + ky*3 + kx];
            }
          }
        }
        out[(y*outW + x)*Cout + oc] = acc > 0 ? acc : 0;
      }
    }
  }
  return {data: out, H: outH, W: outW, C: Cout};
}

function embed(pixels){   // pixels: Float32Array NHWC 224*224*3
  let x = {data: pixels, H:224, W:224, C:3};
  for (const layer of W.embedder.layers){
    x = convRelu(x.data, x.H, x.W, x.C, layer);
  }
  // 全局平均池化
  const C = x.C, n = x.H*x.W;
  const v = new Float32Array(C);
  for (let i=0;i<n;i++) for (let c=0;c<C;c++) v[c] += x.data[i*C+c];
  for (let c=0;c<C;c++) v[c] /= n;
  // 全连接
  const fc = W.embedder.fc, z = new Float32Array(128);
  for (let j=0;j<128;j++){
    let s = fc.b[j];
    for (let i=0;i<C;i++) s += v[i]*fc.w[j*C+i];
    z[j] = s;
  }
  let norm = 0; for (let j=0;j<128;j++) norm += z[j]*z[j];
  norm = Math.sqrt(norm) + 1e-9;
  for (let j=0;j<128;j++) z[j] /= norm;
  return z;
}

function head(z, key){
  const h = W.heads[key]; if (!h) return null;
  const n = h.n, logits = new Float32Array(n);
  for (let j=0;j<n;j++){
    let s = h.b[j];
    for (let i=0;i<128;i++) s += z[i]*h.w[j*128+i];
    logits[j] = s;
  }
  return Array.from(softmax(Array.from(logits)));
}

/* ---------- 颜色工具 ---------- */
function rgb2lab(r,g,b){
  const f = v => { v/=255; return v<=0.04045 ? v/12.92 : Math.pow((v+0.055)/1.055, 2.4); };
  const R=f(r), G=f(g), B=f(b);
  let X = R*0.4124564 + G*0.3575761 + B*0.1804375;
  let Y = R*0.2126729 + G*0.7151522 + B*0.0721750;
  let Z = R*0.0193339 + G*0.1191920 + B*0.9503041;
  const Xn=0.95047, Yn=1.0, Zn=1.08883;
  const t = v => v > 0.008856 ? Math.cbrt(v) : (7.787*v + 16/116);
  const fx=t(X/Xn), fy=t(Y/Yn), fz=t(Z/Zn);
  return [116*fy-16, 500*(fx-fy), 200*(fy-fz)];
}

function de00(lab1, lab2){
  const [L1,a1,b1]=lab1, [L2,a2,b2]=lab2;
  const rad=Math.PI/180, deg=180/Math.PI;
  const C1=Math.hypot(a1,b1), C2=Math.hypot(a2,b2);
  const Cb=(C1+C2)/2;
  const G=0.5*(1-Math.sqrt(Math.pow(Cb,7)/(Math.pow(Cb,7)+Math.pow(25,7))));
  const a1p=(1+G)*a1, a2p=(1+G)*a2;
  const C1p=Math.hypot(a1p,b1), C2p=Math.hypot(a2p,b2);
  let h1p=Math.atan2(b1,a1p)*deg; if(h1p<0) h1p+=360;
  let h2p=Math.atan2(b2,a2p)*deg; if(h2p<0) h2p+=360;
  const dLp=L2-L1, dCp=C2p-C1p;
  let dhp=0;
  if (C1p*C2p !== 0){
    dhp = h2p-h1p;
    if (dhp>180) dhp-=360; else if (dhp<-180) dhp+=360;
  }
  const dHp=2*Math.sqrt(C1p*C2p)*Math.sin(dhp*rad/2);
  const Lbp=(L1+L2)/2, Cbp=(C1p+C2p)/2;
  let hbp;
  if (C1p*C2p === 0) hbp = h1p+h2p;
  else { hbp=(h1p+h2p)/2; if (Math.abs(h1p-h2p)>180) hbp += (h1p+h2p<360)?180:-180; }
  const T=1-0.17*Math.cos((hbp-30)*rad)+0.24*Math.cos(2*hbp*rad)
            +0.32*Math.cos((3*hbp+6)*rad)-0.20*Math.cos((4*hbp-63)*rad);
  const dTheta=30*Math.exp(-Math.pow((hbp-275)/25,2));
  const Rc=2*Math.sqrt(Math.pow(Cbp,7)/(Math.pow(Cbp,7)+Math.pow(25,7)));
  const Sl=1+(0.015*Math.pow(Lbp-50,2))/Math.sqrt(20+Math.pow(Lbp-50,2));
  const Sc=1+0.045*Cbp, Sh=1+0.015*Cbp*T;
  const Rt=-Math.sin(2*dTheta*rad)*Rc;
  return Math.sqrt(Math.pow(dLp/Sl,2)+Math.pow(dCp/Sc,2)+Math.pow(dHp/Sh,2)
                   +Rt*(dCp/Sc)*(dHp/Sh));
}

/* ---------- 图像处理 ---------- */
function toHSV(r,g,b){
  r/=255; g/=255; b/=255;
  const mx=Math.max(r,g,b), mn=Math.min(r,g,b), d=mx-mn;
  let h=0;
  if (d>1e-6){
    if (mx===r) h=((g-b)/d)%6; else if (mx===g) h=(b-r)/d+2; else h=(r-g)/d+4;
    h*=60; if (h<0) h+=360;
  }
  return [h, mx<=0?0:d/mx, mx];
}

function whiteBalance(data, n){
  // 用画面里"亮且不鲜艳"的像素（白纸）估计偏色
  let sr=0,sg=0,sb=0,c=0;
  for (let i=0;i<n;i++){
    const r=data[i*4], g=data[i*4+1], b=data[i*4+2];
    const [h,s,v]=toHSV(r,g,b);
    if (s<0.18 && v>0.72){ sr+=r; sg+=g; sb+=b; c++; }
  }
  if (c<50) return [1,1,1];
  const mr=sr/c, mg=sg/c, mb=sb/c, target=(mr+mg+mb)/3;
  const cl=v=>Math.min(1.8, Math.max(0.55, target/(v+1e-6)));
  return [cl(mr), cl(mg), cl(mb)];
}

/* ---------- 连通块 ---------- */
function largestComponent(mask, w, h, minRatio){
  const n = w*h, lab = new Int32Array(n).fill(-1);
  const stack = new Int32Array(n);
  let best=-1, bestArea=0, bestBox=null, comp=0;
  for (let i=0;i<n;i++){
    if (!mask[i] || lab[i]!==-1) continue;
    let sp=0; stack[sp++]=i; lab[i]=comp;
    let area=0, x0=1e9,y0=1e9,x1=-1,y1=-1;
    while (sp>0){
      const p = stack[--sp]; area++;
      const x = p%w, y = (p/w)|0;
      if (x<x0)x0=x; if (x>x1)x1=x; if (y<y0)y0=y; if (y>y1)y1=y;
      for (let dy=-1;dy<=1;dy++) for (let dx=-1;dx<=1;dx++){
        const nx=x+dx, ny=y+dy;
        if (nx<0||ny<0||nx>=w||ny>=h) continue;
        const q=ny*w+nx;
        if (mask[q] && lab[q]===-1){ lab[q]=comp; stack[sp++]=q; }
      }
    }
    if (area>bestArea){ bestArea=area; best=comp; bestBox=[x0,y0,x1,y1]; }
    comp++;
  }
  if (!bestBox || bestArea < n*minRatio) return null;
  return {labels: lab, best, box: bestBox, area: bestArea};
}

function expandBox(box, ratio, w, h){
  const [x0,y0,x1,y1] = box;
  const cx=(x0+x1)/2, cy=(y0+y1)/2;
  const hw=(x1-x0)/2*(1+ratio), hh=(y1-y0)/2*(1+ratio);
  return [Math.max(0,Math.round(cx-hw)), Math.max(0,Math.round(cy-hh)),
          Math.min(w-1,Math.round(cx+hw)), Math.min(h-1,Math.round(cy+hh))];
}

function analyze(bitmap){
  // A. 缩小图上做检测（快）
  const DET = 768;
  const sc = Math.min(1, DET/Math.max(bitmap.width, bitmap.height));
  const w = Math.round(bitmap.width*sc), h = Math.round(bitmap.height*sc);
  const cv = document.createElement('canvas'); cv.width=w; cv.height=h;
  const ctx = cv.getContext('2d', {willReadFrequently:true});
  ctx.drawImage(bitmap, 0,0,w,h);
  const img = ctx.getImageData(0,0,w,h);
  const data = img.data, n = w*h;

  // 1) 白平衡（用画面里的白纸估计偏色）
  const [gr,gg,gb] = whiteBalance(data, n);
  for (let i=0;i<n;i++){
    data[i*4]   = Math.min(255, data[i*4]*gr);
    data[i*4+1] = Math.min(255, data[i*4+1]*gg);
    data[i*4+2] = Math.min(255, data[i*4+2]*gb);
  }

  // 2) 先找大块暗区（色卡），后面要排除掉
  const dark = new Uint8Array(n);
  for (let i=0;i<n;i++){
    const vv = Math.max(data[i*4], data[i*4+1], data[i*4+2]) / 255;
    if (vv < 0.30) dark[i] = 1;
  }
  const cardComp = largestComponent(dark, w, h, 0.01);

  // 3) 金色掩膜
  const mask = new Uint8Array(n);
  for (let i=0;i<n;i++){
    const [hh,ss,vv] = toHSV(data[i*4], data[i*4+1], data[i*4+2]);
    if (hh>=12 && hh<=55 && ss>0.32 && vv>0.22) mask[i]=1;
  }
  // 排除色卡区域（放大 12%）：色卡上的 5 个色块也是金色，不排掉会抢走"最大连通块"
  if (cardComp){
    const [cx0,cy0,cx1,cy1] = expandBox(cardComp.box, 0.12, w, h);
    for (let y=cy0;y<=cy1;y++) for (let x=cx0;x<=cx1;x++) mask[y*w+x] = 0;
  }
  // 排除右下角的日期水印（橙色，很容易被当成金饰）
  {
    const wx0 = Math.floor(w*0.72), wy0 = Math.floor(h*0.80);
    for (let y=wy0;y<h;y++) for (let x=wx0;x<w;x++) mask[y*w+x] = 0;
  }

  // 4) 取最大的金色连通块 = 饰品
  const goldComp = largestComponent(mask, w, h, 0.0004);
  if (!goldComp) return {error:'没找到金色饰品，换一张试试'};

  // B. 回到原图裁高清图（关键：缩略图上只有几十像素，喂给 CNN 全是糊的）
  const [x0,y0,x1,y1] = goldComp.box;
  const inv = 1/sc;
  const ox0=x0*inv, oy0=y0*inv, ox1=(x1+1)*inv, oy1=(y1+1)*inv;
  const ocx=(ox0+ox1)/2, ocy=(oy0+oy1)/2;
  const oside = Math.max(ox1-ox0, oy1-oy0)*1.9 + 24;
  let sx = Math.max(0, ocx-oside/2), sy = Math.max(0, ocy-oside/2);
  let sw = Math.min(bitmap.width-sx, oside), sh = Math.min(bitmap.height-sy, oside);
  const sq = Math.max(sw, sh);
  sw = Math.min(sw, sq); sh = Math.min(sh, sq);

  const cnv = document.createElement('canvas'); cnv.width=224; cnv.height=224;
  const cctx = cnv.getContext('2d', {willReadFrequently:true});
  cctx.fillStyle='#fff'; cctx.fillRect(0,0,224,224);
  cctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, 224, 224);
  const cropImg = cctx.getImageData(0,0,224,224);
  const cropData = cropImg.data;

  // 把白平衡增益同样施加到裁图上
  for (let i=0;i<224*224;i++){
    cropData[i*4]   = Math.min(255, cropData[i*4]*gr);
    cropData[i*4+1] = Math.min(255, cropData[i*4+1]*gg);
    cropData[i*4+2] = Math.min(255, cropData[i*4+2]*gb);
  }

  // C. 在裁图上找饰品像素（比在缩略图上准，也用于量颜色）
  const px = new Float32Array(224*224*3);
  const rs=[], gs2=[], bs2=[];
  for (let i=0;i<224*224;i++){
    const r=cropData[i*4], g=cropData[i*4+1], b=cropData[i*4+2];
    px[i*3]=r/255; px[i*3+1]=g/255; px[i*3+2]=b/255;
    const [hh,ss,vv] = toHSV(r,g,b);
    if (hh>=12 && hh<=55 && ss>0.32 && vv>0.22){ rs.push(r); gs2.push(g); bs2.push(b); }
  }
  if (rs.length < 200) return {error:'饰品太小，拍近一点再试'};

  // 5) CNN → 特征
  const z = embed(px);

  // 6) 品类 + 款式
  const catP = head(z, 'category');
  const catIdx = argmax(catP);
  const catName = W.catNames[catIdx];
  let itemName = '—', conf = catP[catIdx];
  const sub = head(z, 'sub_' + catName);
  if (sub){
    const k = argmax(sub);
    itemName = W.itemNames[catName][k];
    conf = sub[k];
  } else {
    itemName = W.itemNames[catName][0];
  }

  // 8) 颜色：用裁图上筛出的饰品像素取中位数
  const med = arr => { const s=arr.slice().sort((a,b)=>a-b); return s[(s.length/2)|0]; };
  const mr=med(rs), mg=med(gs2), mb=med(bs2);
  const labSample = rgb2lab(mr,mg,mb);

  let best_i=-1, best_de=1e9;
  W.standards.forEach((s,i)=>{
    const d = de00(labSample, s.Lab);
    if (d<best_de){ best_de=d; best_i=i; }
  });

  // 8) 把裁图回显
  const cropCv = document.getElementById('crop');
  const c2 = cropCv.getContext('2d');
  c2.clearRect(0,0,96,96); c2.drawImage(cnv,0,0,96,96);

  // 9) 原图预览 + 框出饰品
  const view = document.getElementById('view');
  view.width = w; view.height = h;
  const vctx = view.getContext('2d');
  vctx.putImageData(img,0,0);
  vctx.strokeStyle='#f59e0b'; vctx.lineWidth=Math.max(3, w/240);
  vctx.strokeRect(x0,y0,x1-x0,y1-y0);

  // 8) 三态判定：≤T_accept 合格；≤T_reject 待复检；否则不合格
  const verdict = best_de <= W.thresholds.T_accept ? 'ok'
                : (best_de <= W.thresholds.T_reject ? 'gray' : 'bad');
  return {
    catName, itemName, conf,
    colorName: W.standards[best_i].name,
    deltaE: best_de,
    threshold: W.thresholds.T_accept,
    tReject: W.thresholds.T_reject,
    verdict: verdict,
    rgb: [mr|0, mg|0, mb|0],
    zhead: [z[0], z[1], z[2]],
    cropBox: [Math.round(sx), Math.round(sy), Math.round(sw), Math.round(sh)],
  };
}

/* ---------- 界面 ---------- */
const drop = document.getElementById('drop');
const fileInput = document.getElementById('file');
const statusEl = document.getElementById('status');

function setStatus(t){ statusEl.textContent = t; }

function show(res){
  if (res.error){ setStatus('⚠ ' + res.error); return; }
  document.getElementById('itemName').textContent = res.itemName;
  document.getElementById('cat').textContent = res.catName;
  document.getElementById('cls').textContent = res.colorName;
  document.getElementById('de').textContent = res.deltaE.toFixed(2);
  const v = document.getElementById('verdict');
  const LABEL = {ok:'合格', gray:'待复检', bad:'不合格'};
  v.textContent = LABEL[res.verdict];
  v.className = 'v big ' + res.verdict;
  document.getElementById('confbar').style.width = Math.round(res.conf*100) + '%';
  setStatus(`款式置信度 ${(res.conf*100).toFixed(1)}% ｜ 主色 RGB(${res.rgb.join(',')})` +
            ` ｜ 特征 ${res.zhead.map(v=>v.toFixed(3)).join(',')}` +
            ` ｜ 裁图 ${res.cropBox.join(',')}`);
}

async function handleFile(file){
  if (!file) return;
  setStatus('识别中…');
  document.getElementById('view').getContext('2d').clearRect(0,0,1,1);
  const bmp = await createImageBitmap(file);
  setTimeout(()=>{
    try { show(analyze(bmp)); }
    catch(e){ setStatus('出错：' + e.message); console.error(e); }
  }, 30);
}

drop.addEventListener('click', ()=> fileInput.click());
drop.addEventListener('dragover', e=>{ e.preventDefault(); drop.classList.add('hot'); });
drop.addEventListener('dragleave', ()=> drop.classList.remove('hot'));
drop.addEventListener('drop', e=>{
  e.preventDefault(); drop.classList.remove('hot');
  handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e=> handleFile(e.target.files[0]));

const sw = document.getElementById('samples');
SAMPLES.forEach(s=>{
  const b = document.createElement('button');
  b.textContent = '示例 ' + s.label;
  b.onclick = async ()=>{
    setStatus('识别中…');
    const blob = await (await fetch(s.data)).blob();
    handleFile(new File([blob], s.label + '.jpg', {type:'image/jpeg'}));
  };
  sw.appendChild(b);
});

/* ---------- 自检：ΔE 算法 + CNN 前向 ---------- */
(function selftest(){
  const cases = [
    [[50,2.6772,-79.7751],[50,0,-82.7485],2.0425],
    [[50,0,0],[50,-1,2],2.3669],
    [[50,2.49,-0.001],[50,-2.49,0.0009],7.1792],
  ];
  let okDE = true;
  for (const [a,b,e] of cases){
    if (Math.abs(de00(a,b)-e) > 0.01) okDE = false;
  }

  // CNN 自检：用一张固定的合成图跑一遍，和 Python 导出的参考向量比余弦相似度
  let okCNN = true;
  try {
    const N = 224*224*3, px = new Float32Array(N);
    for (let i=0;i<N;i++) px[i] = ((i*37) % 256) / 255;
    const z = embed(px);
    let dot=0, na=0, nb=0;
    for (let i=0;i<z.length;i++){ dot += z[i]*W.embedRef[i]; na += z[i]*z[i]; nb += W.embedRef[i]*W.embedRef[i]; }
    okCNN = (dot / (Math.sqrt(na)*Math.sqrt(nb) + 1e-9)) > 0.999;
  } catch(e) { okCNN = false; }

  const parts = [];
  parts.push(okDE ? '✔ ΔE00 算法自检通过（与 Sharma 标准测试对一致）'
                  : '✘ ΔE00 算法自检未通过，结果仅供参考');
  parts.push(okCNN ? '✔ CNN 自检通过（与训练时模型一致）'
                   : '✘ CNN 自检未通过，识别结果不可信');
  document.getElementById('selftest').innerHTML = parts.join('<br>');
})();
</script>
</body>
</html>
"""


def reference_embedding() -> list[float]:
    """给网页做自检用：对一张固定合成图算出的参考特征向量。"""
    n = 224 * 224 * 3
    px = ((np.arange(n) * 37) % 256) / 255.0
    nhwc = px.reshape(224, 224, 3).astype(np.float32)
    t = torch.from_numpy(nhwc).permute(2, 0, 1).unsqueeze(0)
    model = ColorEmbedder(out_dim=128)
    model.load_state_dict(torch.load(EMB, map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        z = model(t).squeeze(0).numpy()
    return [round(float(x), 6) for x in z]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    std_cfg = json.load(open(STD_JSON, encoding="utf-8"))["standards"]
    standards = []
    for k in sorted(std_cfg.keys()):
        v = std_cfg[k]
        standards.append({
            "key": k,
            "name": v.get("name", k),
            "Lab": [round(float(x), 4) for x in v["Lab_mean"]],
            "tolerance": v.get("tolerance", 3.0),
        })

    thr = json.load(open(THR_JSON, encoding="utf-8"))
    item_cfg = json.load(open(ITEM_JSON, encoding="utf-8"))["items"]

    # 每个品类下的款式名（顺序要和训练时的 sub_items 顺序一致）
    rows = list(csv.DictReader(open("data/real_labels.csv", encoding="utf-8-sig")))
    ids = sorted({r["sample_id"] for r in rows})
    cat_of = {sid: item_cfg.get(sid, {}).get("type", "未知") for sid in ids}
    cat_names = [c for c in CAT_NAMES if any(v == c for v in cat_of.values())]
    item_names = {}
    for c in cat_names:
        item_names[c] = [item_cfg[sid]["name"] for sid in ids if cat_of[sid] == c]

    weights = {
        "catNames": cat_names,
        "itemNames": item_names,
        "standards": standards,
        "thresholds": {"T_accept": float(thr.get("T_accept", 3.5)),
                       "T_reject": float(thr.get("T_reject", 6.0))},
        "items": {sid: item_cfg.get(sid, {}) for sid in ids},
        "embedder": export_embedder(),
        "heads": export_heads(),
        "embedRef": reference_embedding(),
    }

    samples = pack_samples()

    html = TEMPLATE.replace("__WEIGHTS__", json.dumps(weights, ensure_ascii=False)) \
                   .replace("__SAMPLES__", json.dumps(samples, ensure_ascii=False))

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    size_mb = os.path.getsize(OUT_HTML) / 1024 / 1024
    print(f"[完成] {OUT_HTML}  ({size_mb:.2f} MB)")
    print(f"[内容] 品类 {len(cat_names)} 个 / 款式 {sum(len(v) for v in item_names.values())} 个 / "
          f"示例图 {len(samples)} 张")
    for c in cat_names:
        print(f"    {c}: {item_names[c]}")


if __name__ == "__main__":
    main()
