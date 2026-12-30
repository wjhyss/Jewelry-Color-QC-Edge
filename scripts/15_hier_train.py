"""
课题06 · 分层识别（先判品类，再判具体款式）
===========================================

为什么分层？
------------
直接 17 类一起分，模型容易在"同品类内部"认混（手镯认成手镯、链子认成链子）。
分层后：
  第一层：镯 / 坠 / 链 / 耳 / 戒  —— 只分 5 类，形状差异大，很容易分对
  第二层：在判对的大类里，再细分到具体款式

好处：就算第二层错了，第一层仍然对。
业务上至少知道"这是条链子、颜色香槟金、ΔE 2.3、合格"。

产出
----
  checkpoints/category_real.pt      第一层（5 类品类）
  checkpoints/sub_<品类>.pt          第二层（每个品类一个模型）
  checkpoints/test_report_hier.json 测试报告

用法：
  python scripts/15_hier_train.py --val-only
  python scripts/15_hier_train.py            # 跑测试集（只跑一次）
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 复用 14 脚本里的数据加载和训练函数，避免复制一份
_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("train_real", os.path.join(_here, "14_train_real.py"))
t14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t14)

import torch  # noqa: E402

CAT_NAMES = ["手镯", "吊坠", "项链", "耳饰", "戒指"]
CAT_JSON = "checkpoints/item_names.json"
CAT_MODEL = "checkpoints/category_real.pt"
EMB_HIER = "checkpoints/embedder_hier.pt"
REPORT = "checkpoints/test_report_hier.json"


def item_categories(item_ids: dict) -> list[str]:
    """按 item_id 顺序返回每件饰品的品类。"""
    cfg = json.load(open(CAT_JSON, encoding="utf-8"))["items"]
    out = []
    for sid, _ in sorted(item_ids.items(), key=lambda kv: kv[1]):
        out.append(cfg.get(sid, {}).get("type", "未知"))
    return out


def build_records():
    recs, item_ids = t14.load_records()
    names = t14.load_item_names(item_ids)
    cats = item_categories(item_ids)
    cat_idx = {c: i for i, c in enumerate(CAT_NAMES)}
    for r in recs:
        r["cat_id"] = cat_idx.get(cats[r["item_id"]], 0)
    return recs, item_ids, names, cats


def split(recs):
    return ([r for r in recs if r["split"] == "train"],
            [r for r in recs if r["split"] == "val"],
            [r for r in recs if r["split"] == "test"])


def accuracy(model, recs, key):
    preds = []
    model.eval()
    with torch.no_grad():
        for r in recs:
            x = t14.load_image(r["path"]).unsqueeze(0)
            preds.append(int(torch.softmax(model(x), dim=1).argmax()))
    y = np.array([r[key] for r in recs])
    return np.array(preds), float((np.array(preds) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    recs, item_ids, item_names, item_cats = build_records()
    train, val, test = split(recs)
    print(f"[数据] train {len(train)} / val {len(val)} / test {len(test)}")

    cats_present = sorted({r["cat_id"] for r in recs})
    cat_names = [CAT_NAMES[i] for i in cats_present]
    print(f"[品类] {cat_names}")

    # ── 第一层：品类 ────────────────────────────
    print("\n=== 第一层：判品类 ===")
    cat_model, cat_val_acc = t14.train_classifier(
        train, val, epochs=args.epochs, finetune=True,
        num_classes=len(CAT_NAMES), label_key="cat_id",
        out_path=CAT_MODEL, names=CAT_NAMES, lr=args.lr,
    )
    val_cat_pred, _ = accuracy(cat_model, val, "cat_id")
    print(f"[第一层] 验证品类准确率 {cat_val_acc:.4f}")

    # 把第一层微调后的特征层单独存出来：后面的款式模型都基于它，保证共用同一个嵌入
    emb_sd = {k[len("embedder."):]: v for k, v in cat_model.state_dict().items()
              if k.startswith("embedder.")}
    torch.save(emb_sd, EMB_HIER)
    print(f"[保存] 共用特征层 → {EMB_HIER}")

    # ── 第二层：每个品类内部再分 ─────────────────
    print("\n=== 第二层：品类内部细分 ===")
    sub_models = {}
    for ci, cname in enumerate(CAT_NAMES):
        sub_items = [i for i, c in enumerate(item_cats) if c == cname]
        if len(sub_items) < 2:
            print(f"  [{cname}] 只有 {len(sub_items)} 款，不需要细分")
            continue

        local = {gid: k for k, gid in enumerate(sub_items)}
        tr, va = [], []
        for r in train:
            if r["item_id"] in local:
                rr = dict(r)
                rr["sub_id"] = local[r["item_id"]]
                tr.append(rr)
        for r in val:
            if r["item_id"] in local:
                rr = dict(r)
                rr["sub_id"] = local[r["item_id"]]
                va.append(rr)
        if len(va) == 0 or len(tr) == 0:
            print(f"  [{cname}] 样本不足，跳过")
            continue

        print(f"  [{cname}] {len(sub_items)} 款 / 训练 {len(tr)} 张")
        m, acc = t14.train_classifier(
            tr, va, epochs=args.epochs // 2, finetune=False,
            num_classes=len(sub_items), label_key="sub_id",
            out_path=f"checkpoints/sub_{cname}.pt",
            names=[item_names[i] for i in sub_items], lr=args.lr,
            embedder_path=EMB_HIER,
        )
        sub_models[ci] = (m, sub_items, local)
        print(f"  [{cname}] 内部验证准确率 {acc:.4f}")

    # ── 合并评估 ────────────────────────────────
    def hier_predict(recs_):
        cat_p, _ = accuracy(cat_model, recs_, "cat_id")
        item_p = []
        for r, cp in zip(recs_, cat_p):
            if cp in sub_models:
                m, sub_items, local = sub_models[cp]
                x = t14.load_image(r["path"]).unsqueeze(0)
                with torch.no_grad():
                    lg = m(x)
                pred_local = int(lg.argmax())
                item_p.append(sub_items[pred_local])
            else:
                # 该品类只有一款，直接就是它
                same = [i for i, c in enumerate(item_cats) if c == CAT_NAMES[cp]]
                item_p.append(same[0] if same else 0)
        return cat_p, np.array(item_p)

    def evaluate(split_name, recs_):
        if not recs_:
            return None
        cat_p, item_p = hier_predict(recs_)
        cat_y = np.array([r["cat_id"] for r in recs_])
        item_y = np.array([r["item_id"] for r in recs_])
        cat_acc = float((cat_p == cat_y).mean())
        item_acc = float((item_p == item_y).mean())
        given = item_p[cat_p == cat_y] == item_y[cat_p == cat_y]
        cond = float(given.mean()) if len(given) else 0.0
        print(f"\n[{split_name}] 品类准确率 {cat_acc:.4f} | "
              f"款式准确率(分层) {item_acc:.4f} | 品类对时款式也对 {cond:.4f}")
        return {
            "split": split_name,
            "n": len(recs_),
            "category_accuracy": round(cat_acc, 4),
            "item_accuracy_hier": round(item_acc, 4),
            "item_accuracy_given_cat": round(cond, 4),
        }

    val_res = evaluate("验证集", val)
    if args.val_only:
        print("\n[仅验证] 跳过测试集")
        return
    test_res = evaluate("测试集", test)

    rep = {
        "category_accuracy_val": val_res["category_accuracy"],
        "category_accuracy_test": test_res["category_accuracy"],
        "item_accuracy_hier_test": test_res["item_accuracy_hier"],
        "item_accuracy_given_cat_test": test_res["item_accuracy_given_cat"],
        "n_val": val_res["n"],
        "n_test": test_res["n"],
    }
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"\n[报告] {REPORT}")


if __name__ == "__main__":
    main()
