"""
课题06 · 导出边缘部署模型（ONNX）
==================================

把分层识别模型（品类头 + 5 个款式头）合并成**一个 ONNX**，一次前向出 6 组结果，
方便在 RDK X3 / 树莓派这类 ARM 板子上用 ONNX Runtime 直接跑（CPU 就够，不需要 BPU）。

为什么每个头都带一份自己的特征层？
----------------------------------
冻结特征层训练时，model.train() 仍会更新 BatchNorm 的 running_mean / running_var，
所以各款式模型的 BN 统计量与 embedder_hier.pt 有细微差别，卷积权重则完全一致。
为了板上结果与训练评估**逐位一致**，这里每个分支都还原各自的完整模型，不强行共用。

产出
----
  deploy/model.onnx   单输入 6 输出的模型（opset 11）
  deploy/meta.json    类别名、标准色、容差、色卡基准（板端程序读它）

用法
----
  python scripts/17_export_onnx.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.calibrate import fit_gain_model  # noqa: E402
from src.model import ColorClassifier, ColorEmbedder  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("train_real", os.path.join(_here, "14_train_real.py"))
t14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t14)

CAT_NAMES = ["手镯", "吊坠", "项链", "耳饰", "戒指"]
CKPT = "checkpoints"
OUT_DIR = "deploy"
ONNX_PATH = os.path.join(OUT_DIR, "model.onnx")
META_PATH = os.path.join(OUT_DIR, "meta.json")
IMG_SIZE = t14.IMG_SIZE  # 224


class MultiBranch(nn.Module):
    """6 个独立分支（品类 + 5 个款式），一次前向全部算完。"""

    def __init__(self, branches: list[nn.Module]):
        super().__init__()
        self.branches = nn.ModuleList(branches)

    def forward(self, x: torch.Tensor):
        return tuple(b(x) for b in self.branches)


def load_branch(path: str, num_classes: int, embedder_path: str | None = None) -> nn.Module:
    """还原一个完整的 ColorClassifier（特征层 + 分类头）。"""
    emb = ColorEmbedder()
    sd = torch.load(path, map_location="cpu")
    emb.load_state_dict({k[len("embedder."):]: v for k, v in sd.items() if k.startswith("embedder.")})
    model = ColorClassifier(emb, num_classes=num_classes)
    model.classifier.load_state_dict({"weight": sd["classifier.weight"], "bias": sd["classifier.bias"]})
    return model.eval()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── 1. 重建类别顺序（和 15_hier_train.py 完全一致）──────────────
    _, item_ids = t14.load_records()
    item_names = t14.load_item_names(item_ids)
    cfg = json.load(open(os.path.join(CKPT, "item_names.json"), encoding="utf-8"))["items"]
    order = sorted(item_ids.items(), key=lambda kv: kv[1])
    sids = [sid for sid, _ in order]
    cats = [cfg.get(sid, {}).get("type", "未知") for sid in sids]
    name_of = dict(zip(sids, item_names))

    sub_plan = []
    for cname in CAT_NAMES:
        sub_sids = [sid for sid, c in zip(sids, cats) if c == cname]
        sub_plan.append((cname, sub_sids, [name_of[s] for s in sub_sids]))

    print("[类别]")
    for cname, ss, nn_ in sub_plan:
        print(f"  {cname}: {len(ss)} 款 {nn_}")

    # ── 2. 组模型：品类分支 + 5 个款式分支 ────────────────────────
    branches = [load_branch(os.path.join(CKPT, "category_real.pt"), len(CAT_NAMES))]
    for cname, ss, _ in sub_plan:
        if len(ss) < 2:
            raise SystemExit(f"{cname} 只有 {len(ss)} 款，不需要款式头，请检查数据")
        branches.append(load_branch(os.path.join(CKPT, f"sub_{cname}.pt"), len(ss)))

    model = MultiBranch(branches).eval()

    # 自检：branch 的卷积权重应与共用特征层一致（BN 统计量允许不同）
    hier = torch.load(os.path.join(CKPT, "embedder_hier.pt"), map_location="cpu")
    conv_diff = 0.0
    for b in branches:
        sd = b.embedder.state_dict()
        for k, v in hier.items():
            if "running" in k or "num_batches" in k:
                continue
            conv_diff = max(conv_diff, float((sd[k] - v).abs().max()))
    print(f"[自检] 各分支卷积权重与 embedder_hier 最大差异 {conv_diff:.2e}"
          + ("  (应为 0)" if conv_diff < 1e-6 else "  !!! 请检查"))

    # ── 3. 导出 ONNX ─────────────────────────────────────────────
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    names = ["cat"] + [f"sub_{i}" for i in range(len(branches) - 1)]
    torch.onnx.export(
        model, dummy, ONNX_PATH,
        input_names=["img"], output_names=names,
        opset_version=11, do_constant_folding=True, dynamo=False,
    )
    print(f"[导出] {ONNX_PATH} ({os.path.getsize(ONNX_PATH)/1024:.0f} KB)")

    # ── 4. 用 ONNX Runtime 逐张核对，防止导出悄悄变了结果 ─────────
    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

    recs, _ = t14.load_records()
    sample_recs = recs[:24]
    max_diff, agree = 0.0, 0
    for r in sample_recs:
        x = t14.load_image(r["path"]).unsqueeze(0)
        with torch.no_grad():
            t_outs = [o.numpy() for o in model(x)]
        o_outs = sess.run(None, {"img": x.numpy()})
        for a, b in zip(t_outs, o_outs):
            max_diff = max(max_diff, float(np.abs(a - b).max()))
        # 用分层逻辑比较最终预测是否一致
        t_cat = int(np.argmax(t_outs[0]))
        o_cat = int(np.argmax(o_outs[0]))
        t_sub = int(np.argmax(t_outs[1 + t_cat]))
        o_sub = int(np.argmax(o_outs[1 + o_cat]))
        agree += int(t_cat == o_cat and t_sub == o_sub)
    print(f"[核对] {len(sample_recs)} 张图，最大绝对误差 {max_diff:.2e}，最终预测一致 {agree}/{len(sample_recs)}")

    # ── 5. 写板端配置 ────────────────────────────────────────────
    std = json.load(open(os.path.join(CKPT, "standard_v1.json"), encoding="utf-8"))
    thr = json.load(open(os.path.join(CKPT, "thresholds_real.json"), encoding="utf-8"))
    card = json.load(open(os.path.join(CKPT, "card_reference.json"), encoding="utf-8"))

    # 板端用的校准参数：整批色卡读数拟合的对角增益（与训练/评估口径一致）
    import csv as _csv
    _ref = json.load(open(os.path.join(CKPT, "card_reference.json"), encoding="utf-8"))["reference_rgb"]
    _names = list(_ref.keys())
    _rows = list(_csv.DictReader(open("reports/色卡读数.csv", encoding="utf-8-sig")))
    _meas = np.array([[json.loads(r[n].replace("'", '"')) for n in _names] for r in _rows], np.float64)
    _gains = fit_gain_model(_meas.reshape(-1, 3), np.tile(np.array([_ref[n] for n in _names]),
                                                           (len(_rows), 1)))

    meta = {
        "input": {"size": IMG_SIZE, "layout": "NCHW", "color": "RGB", "scale": 255.0},
        "categories": CAT_NAMES,
        "thresholds": {"T_accept": json.load(open(os.path.join(CKPT, "thresholds_real.json"),
                                                  encoding="utf-8")).get("T_accept", 4.59),
                       "T_reject": json.load(open(os.path.join(CKPT, "thresholds_real.json"),
                                                  encoding="utf-8")).get("T_reject", 6.89)},
        "calibration": {"type": "diag", "matrix": np.diag(_gains).tolist(), "offset": [0.0, 0.0, 0.0],
                        "source": f"{len(_rows)} 张色卡整批拟合"},
        "subs": [
            {"cat": c, "output": f"sub_{i}", "sids": ss, "classes": nn_}
            for i, (c, ss, nn_) in enumerate(sub_plan)
        ],
        "items": cfg,
        "standards": std["standards"],
        "judge": thr,
        "card_reference": card["reference_rgb"],
    }
    json.dump(meta, open(META_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[配置] {META_PATH}")


if __name__ == "__main__":
    main()
