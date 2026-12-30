"""
课题06 · RDK X3 板端实时演示
============================

在 RDK X3（Ubuntu 22.04 / ARM）上用 USB 摄像头实时跑：
  色卡检测 → 自动颜色校准 → 饰品抠图 → ONNX 款式识别 → CIEDE2000 色差 → 合格判定

不需要 BPU 工具链，不需要 x86：本模型只有 ~0.25 GFLOPs，4 核 A53 跑 720p 足够。

板端依赖（一次装好）
--------------------
  sudo apt install -y python3-opencv python3-numpy fonts-noto-cjk
  pip3 install onnxruntime

要拷到板子上的文件
------------------
  项目根/
    edge/rdk_demo.py        ← 本文件
    deploy/model.onnx       ← 由 scripts/17_export_onnx.py 生成
    deploy/meta.json
    src/card_detect.py
    src/sample_detect.py
    src/calibrate.py
    src/cv_pipeline.py
    src/__init__.py
    src/model.py            （只是为了让 import 不报错，板端不训练）

用法
----
  python3 edge/rdk_demo.py                    # USB 摄像头实时演示
  python3 edge/rdk_demo.py --image a.jpg      # 先拿一张图自测
  python3 edge/rdk_demo.py --record demo.mp4  # 同时录制，方便塞进 PPT

键盘：q 退出，c 重新校准（换灯/换环境时按一下）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.cv_pipeline import imread_unicode  # noqa: E402
from src.sample_detect import extract_sample  # noqa: E402

IMG_SIZE = 224
D65 = np.array([0.95047, 1.00000, 1.08883])


# ──────────────────────────────────────────────
# 颜色计算（板端不装 colour-science，自己实现，公式与 PC 版一致）
# ──────────────────────────────────────────────

def rgb2lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB(0~255) → CIELab(D65)，支持 (...,3)。"""
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / D65
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def de00(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """CIEDE2000 色差（Sharma 实现）。"""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = (C1 + C2) / 2.0
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180:
        dhp = h2p - h1p
    elif h2p - h1p > 180:
        dhp = h2p - h1p - 360
    else:
        dhp = h2p - h1p + 360
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2))
    Lbp = (L1 + L2) / 2
    Cbp = (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbp = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        hbp = (h1p + h2p + 360) / 2
    else:
        hbp = (h1p + h2p - 360) / 2
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dTheta = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1 + (0.015 * (Lbp - 50) ** 2) / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dTheta)) * Rc
    return float(np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                         + Rt * (dCp / Sc) * (dHp / Sh)))


# ──────────────────────────────────────────────
# 中文绘制（OpenCV 不支持中文，用 PIL）
# ──────────────────────────────────────────────

_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]


class Draw:
    def __init__(self):
        self.font = None
        try:
            from PIL import ImageFont
            for p in _FONT_CANDIDATES:
                if os.path.exists(p):
                    self.font = ImageFont.truetype(p, 28)
                    break
        except Exception:
            pass

    def text(self, img, s, xy, color=(0, 255, 0), size=28):
        """img 是 BGR；有中文字体就用 PIL，没有就退回 cv2 英文。"""
        if self.font is None:
            cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            return img
        from PIL import Image, ImageDraw, ImageFont
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        f = self.font if size == 28 else ImageFont.truetype(self.font.path, size)
        d.text(xy, s, font=f, fill=(color[2], color[1], color[0]))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────

class Pipeline:
    def __init__(self, model_path: str, meta_path: str, det_scale: float = 0.4):
        import onnxruntime as ort
        self.det_scale = det_scale  # 检测在缩小的图上做，裁图仍回原分辨率
        self.meta = json.load(open(meta_path, encoding="utf-8"))
        self.sess = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
            sess_options=self._opt(),
        )
        cal = self.meta.get("calibration") or {}
        self.cal_matrix = np.array(cal.get("matrix", np.eye(3)), np.float64)
        self.cal_offset = np.array(cal.get("offset", [0, 0, 0]), np.float64)
        self.std_lab = {k: np.array(v["Lab_mean"], np.float64)
                        for k, v in self.meta["standards"].items()}
        self.std_tol = {k: float(v["tolerance"]) for k, v in self.meta["standards"].items()}
        thr = self.meta.get("thresholds", {})
        self.t_accept = float(thr.get("T_accept", 4.59))
        self.t_reject = float(thr.get("T_reject", 6.89))
        self.draw = Draw()

    @staticmethod
    def _opt():
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = 4
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return o

    def infer(self, rgb: np.ndarray, bbox) -> dict:
        x, y, w, h = bbox
        p = 0.12
        x0, y0 = max(0, int(x - w * p)), max(0, int(y - h * p))
        x1, y1 = min(rgb.shape[1], int(x + w * (1 + p))), min(rgb.shape[0], int(y + h * (1 + p)))
        crop = cv2.resize(rgb[y0:y1, x0:x1], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        inp = crop.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        outs = self.sess.run(None, {"img": inp})

        cat_i = int(np.argmax(outs[0][0]))
        sub_i = int(np.argmax(outs[1 + cat_i][0]))
        sub = self.meta["subs"][cat_i]
        sid, name = sub["sids"][sub_i], sub["classes"][sub_i]
        conf = float(np.max(outs[1 + cat_i][0]))
        return {"cat": self.meta["categories"][cat_i], "sid": sid,
                "name": name, "conf": conf, "crop": crop}

    def color_judge(self, rgb_mean: np.ndarray) -> dict:
        rgb = np.clip(rgb_mean @ self.cal_matrix + self.cal_offset, 0, 255)
        lab = rgb2lab(rgb)
        best = min(self.std_lab, key=lambda k: de00(lab, self.std_lab[k]))
        d = de00(lab, self.std_lab[best])
        # 三态：≤T_accept 合格；≤T_reject 待复检；再高不合格
        verdict = "合格" if d <= self.t_accept else ("待复检" if d <= self.t_reject else "不合格")
        return {"color": self.meta["standards"][best]["name"], "de": d, "judge": verdict}

    def run_frame(self, rgb: np.ndarray) -> dict | None:
        # 检测（色卡 + 抠图）在小图上做，推理裁图回原图，兼顾速度与清晰度
        small = rgb
        if self.det_scale != 1.0:
            small = cv2.resize(rgb, None, fx=self.det_scale, fy=self.det_scale,
                               interpolation=cv2.INTER_AREA)
        s = extract_sample(small)
        if not s.get("ok"):
            return None
        inv = 1.0 / self.det_scale
        bbox = tuple(int(round(v * inv)) for v in s["bbox"])
        # 代表色用中位数：抗高光/过曝，和网页端同口径
        mean_rgb = np.array(np.median(small[s["mask"] > 0], axis=0), np.float64)
        r = self.infer(rgb, bbox)
        r.update(self.color_judge(mean_rgb))
        r["bbox"] = bbox
        return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "deploy", "model.onnx"))
    ap.add_argument("--meta", default=os.path.join(ROOT, "deploy", "meta.json"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--image", default="", help="用单张图自测，不打开摄像头")
    ap.add_argument("--record", default="", help="录制 mp4，方便放进 PPT")
    ap.add_argument("--det-scale", type=float, default=0.4,
                    help="检测缩放（0.4=默认，板子卡就调到 0.3）")
    args = ap.parse_args()

    pipe = Pipeline(args.model, args.meta, det_scale=args.det_scale)

    if args.image:
        rgb = imread_unicode(args.image, "rgb")
        if rgb is None:
            raise SystemExit(f"读不到图片：{args.image}")
        t0 = time.time()
        r = pipe.run_frame(rgb)
        dt = (time.time() - t0) * 1000
        if r is None:
            print("没找到饰品（检查是否拍到饰品、背景是否干净）")
            return
        print(f"{r['cat']} / {r['name']} ({r['sid']})  置信度 {r['conf']:.2f}  "
              f"{r['color']} ΔE={r['de']:.2f} {r['judge']}  耗时 {dt:.0f} ms")
        out = "/tmp/rdk_result.jpg"
        cv2.imwrite(out, cv2.cvtColor(r["crop"], cv2.COLOR_RGB2BGR))
        print(f"饰品裁剪已存 {out}")
        return

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit("打不开摄像头：检查 /dev/video0 和是否被占用")

    writer = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.record, fourcc, 20, (args.width, args.height))

    last, fps = time.time(), 0.0
    print("开始演示：q 退出，c 重新校准")
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = pipe.run_frame(rgb)

        if r is not None:
            x, y, w, h = r["bbox"]
            cv2.rectangle(bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
            lines = [
                (f"{r['name']}  [{r['cat']}]", (0, 255, 0)),
                (f"{r['sid']}", (0, 255, 0)),
                (f"{r['color']}  ΔE={r['de']:.2f}", (0, 255, 255)),
                (f"{r['judge']}", {"合格": (0, 255, 0), "待复检": (0, 200, 255)}.get(r["judge"], (0, 0, 255))),
            ]
            for i, (s, c) in enumerate(lines):
                bgr = pipe.draw.text(bgr, s, (20, 30 + i * 36), c)

        bgr = pipe.draw.text(bgr, f"FPS {fps:.1f}", (args.width - 140, 30), (255, 255, 255))

        cv2.imshow("K06 Demo", bgr)
        if writer is not None:
            writer.write(bgr)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-3))
        last = now

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
