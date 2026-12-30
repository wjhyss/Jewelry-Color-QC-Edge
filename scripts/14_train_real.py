"""
课题06 · 真实数据训练 + 阈值 + 测试
===================================

一条龙：
  1. 对比学习预训练（同一件饰品的不同照片拉近，不同件推远）
  2. 分类头训练（5 类颜色：香槟金 / 香槟红 / 24K / 18K / 白K）
  3. 用验证集定阈值（ΔE 合格线 + 特征距离线）
  4. 测试集只跑一次，出报告

数据来自 data/processed（已校准 + 裁好），标签来自 data/real_labels.csv。

用法：
  python scripts/14_train_real.py
  python scripts/14_train_real.py --skip-contrastive    # 复用已有嵌入模型
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from src.cv_pipeline import imread_unicode  # noqa: E402
from src.model import ColorClassifier, ColorEmbedder, cosine_embedding_loss  # noqa: E402

import cv2  # noqa: E402

LABEL_CSV = "data/real_labels.csv"
MEAS_CSV = "reports/样品测量.csv"
EMB_OUT = "checkpoints/embedder_real.pt"
CLS_OUT = "checkpoints/classifier_real.pt"
ITEM_CLS_OUT = "checkpoints/item_classifier_real.pt"
REPORT = "checkpoints/test_report_real.json"
REPORT_ITEM = "checkpoints/test_report_items.json"

IMG_SIZE = 224
CLASS_NAMES = ["NO.1 香槟金", "NO.2 香槟红", "NO.3 24K", "NO.4 18K", "NO.5 白K"]


def load_records():
    rows = list(csv.DictReader(open(LABEL_CSV, encoding="utf-8-sig")))
    meas = {r["filename"]: r for r in csv.DictReader(open(MEAS_CSV, encoding="utf-8-sig"))}
    item_ids = {sid: i for i, sid in enumerate(sorted({r["sample_id"] for r in rows}))}
    out = []
    for r in rows:
        fn = r["filename"]
        out.append({
            "path": r["processed"],
            "sample_id": r["sample_id"],
            "item_id": item_ids[r["sample_id"]],
            "class_id": int(r["class_id"]),
            "split": r["split"],
            "filename": fn,
            "delta_e": float(meas.get(fn, {}).get("min_delta_e", 0.0)),
        })
    return out, item_ids


def load_item_names(item_ids: dict) -> list[str]:
    """把 S01..S17 映射成好听的名字，给报告用。"""
    import json
    path = "checkpoints/item_names.json"
    if not os.path.exists(path):
        return [sid for sid, _ in sorted(item_ids.items(), key=lambda kv: kv[1])]
    cfg = json.load(open(path, encoding="utf-8"))["items"]
    return [cfg.get(sid, {}).get("name", sid)
            for sid, _ in sorted(item_ids.items(), key=lambda kv: kv[1])]


def load_image(path: str) -> torch.Tensor:
    rgb = imread_unicode(path, "rgb")
    if rgb is None:
        rgb = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return t


class ContrastiveReal(Dataset):
    def __init__(self, records, pairs_per_epoch: int = 1200):
        self.records = records
        self.pairs = pairs_per_epoch
        self.by_item: dict[str, list[dict]] = {}
        for r in records:
            self.by_item.setdefault(r["sample_id"], []).append(r)
        self.items = list(self.by_item.keys())

    def __len__(self):
        return self.pairs

    def __getitem__(self, idx):
        if idx % 2 == 0:
            sid = np.random.choice(self.items)
            a, b = np.random.choice(len(self.by_item[sid]), 2, replace=False)
            ra, rb = self.by_item[sid][a], self.by_item[sid][b]
            label = 1.0
        else:
            s1, s2 = np.random.choice(self.items, 2, replace=False)
            ra = self.by_item[s1][np.random.randint(len(self.by_item[s1]))]
            rb = self.by_item[s2][np.random.randint(len(self.by_item[s2]))]
            label = 0.0
        return load_image(ra["path"]), load_image(rb["path"]), torch.tensor(label, dtype=torch.float32)


class ClassReal(Dataset):
    def __init__(self, records, label_key: str = "class_id", augment: bool = False):
        self.records = records
        self.label_key = label_key
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = imread_unicode(r["path"], "rgb")
        if img is None:
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        if self.augment:
            # 只做"不改变颜色本质"的增强：翻转、轻微亮度、轻微缩放平移
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            if np.random.rand() < 0.5:
                k = 1.0 + np.random.uniform(-0.12, 0.12)
                img = np.clip(img.astype(np.float32) * k, 0, 255).astype(np.uint8)
            if np.random.rand() < 0.5:
                s = 1.0 + np.random.uniform(-0.10, 0.10)
                side = max(int(IMG_SIZE * s), 8)
                scaled = cv2.resize(img, (side, side), interpolation=cv2.INTER_LINEAR)
                if side >= IMG_SIZE:
                    x0 = np.random.randint(0, side - IMG_SIZE + 1)
                    y0 = np.random.randint(0, side - IMG_SIZE + 1)
                    img = scaled[y0:y0 + IMG_SIZE, x0:x0 + IMG_SIZE]
                else:
                    canvas = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
                    ox = (IMG_SIZE - side) // 2
                    oy = (IMG_SIZE - side) // 2
                    canvas[oy:oy + side, ox:ox + side] = scaled
                    img = canvas

        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return t, torch.tensor(r[self.label_key], dtype=torch.long)


def train_contrastive(train_recs, epochs=12, batch_size=16, lr=1e-3):
    ds = ContrastiveReal(train_recs, pairs_per_epoch=max(len(train_recs) * 8, 800))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    model = ColorEmbedder(out_dim=128)
    opt = optim.Adam(model.parameters(), lr=lr)

    for ep in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for a, b, y in dl:
            za, zb = model(a), model(b)
            loss = cosine_embedding_loss(za, zb, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n += 1
        print(f"[对比学习] epoch {ep:02d}/{epochs}  loss={total / max(n,1):.4f}")

    torch.save(model.state_dict(), EMB_OUT)
    print(f"[保存] {EMB_OUT}")
    return model


def train_classifier(train_recs, val_recs, epochs=25, batch_size=16, lr=1e-2,
                     finetune: bool = False, num_classes: int = 5,
                     label_key: str = "class_id", out_path: str = CLS_OUT,
                     names: list[str] | None = None, embedder_path: str = EMB_OUT):
    names = names or CLASS_NAMES
    embedder = ColorEmbedder(out_dim=128)
    if os.path.exists(embedder_path):
        embedder.load_state_dict(torch.load(embedder_path, map_location="cpu", weights_only=True))
        print(f"[加载] {embedder_path}")

    model = ColorClassifier(embedder, num_classes=num_classes, freeze_backbone=not finetune)

    counts = np.bincount([r[label_key] for r in train_recs], minlength=num_classes).astype(np.float64)
    print(f"[类别分布] { {names[i]: int(c) for i, c in enumerate(counts)} }")
    # 类别不均衡：样本少的类给更大权重，避免模型只会猜最多的那类
    w = np.where(counts > 0, counts.sum() / (num_classes * np.maximum(counts, 1)), 0.0)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))

    train_dl = DataLoader(ClassReal(train_recs, label_key, augment=True),
                          batch_size=batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(ClassReal(val_recs, label_key), batch_size=batch_size, shuffle=False, num_workers=0)

    if finetune:
        opt = optim.Adam(model.parameters(), lr=lr * 0.1)
        print("[模式] 微调：特征层也参与训练")
    else:
        opt = optim.Adam(model.classifier.parameters(), lr=lr)
        print("[模式] 冻结特征层，只训分类头")

    best_acc, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        model.train()
        if not finetune:
            # 冻结特征层时 BN 也必须留在 eval，否则 running_mean/var 会被继续更新，
            # 导致"共用特征层"实际上不再共用
            model.embedder.eval()
        for x, y in train_dl:
            logits = model(x)
            loss = crit(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                pred = model(x).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        acc = correct / max(total, 1)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f"[分类] epoch {ep:02d}/{epochs}  val_acc={acc:.4f}  (best={best_acc:.4f})")

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_path)
    print(f"[保存] {out_path}  best_val_acc={best_acc:.4f}")
    return model, best_acc


def embed_all(model, recs):
    model.eval()
    feats = []
    with torch.no_grad():
        for r in recs:
            x = load_image(r["path"]).unsqueeze(0)
            feats.append(model(x).squeeze(0).cpu().numpy())
    return np.array(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["color", "item"], default="item",
                    help="item=识别是哪一件（17类，深度学习）；color=颜色类别（5类，主要靠CV）")
    ap.add_argument("--skip-contrastive", action="store_true")
    ap.add_argument("--finetune", action="store_true", help="特征层也一起训练")
    ap.add_argument("--val-only", action="store_true", help="只评验证集，不动测试集")
    ap.add_argument("--epochs-con", type=int, default=12)
    ap.add_argument("--epochs-cls", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-2, help="分类训练学习率（微调时自动乘 0.1）")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    recs, item_ids = load_records()
    train = [r for r in recs if r["split"] == "train"]
    val = [r for r in recs if r["split"] == "val"]
    test = [r for r in recs if r["split"] == "test"]
    print(f"[数据] train {len(train)} / val {len(val)} / test {len(test)}")

    if not args.skip_contrastive:
        train_contrastive(train, epochs=args.epochs_con)

    if args.task == "item":
        n_cls = len(item_ids)
        key, out, names = "item_id", ITEM_CLS_OUT, load_item_names(item_ids)
        print(f"[任务] 识别是哪一件饰品（{n_cls} 类）")
    else:
        n_cls = 5
        key, out, names = "class_id", CLS_OUT, CLASS_NAMES
        print("[任务] 颜色类别（5 类）")

    model, best_acc = train_classifier(train, val, epochs=args.epochs_cls,
                                       finetune=args.finetune, num_classes=n_cls,
                                       label_key=key, out_path=out, names=names,
                                       lr=args.lr)

    # ── 验证集评估 ───────────────────────────────
    def predict(recs_):
        preds = []
        model.eval()
        with torch.no_grad():
            for r in recs_:
                x = load_image(r["path"]).unsqueeze(0)
                preds.append(int(torch.softmax(model(x), dim=1).argmax()))
        return np.array(preds)

    val_pred = predict(val)
    val_y = np.array([r[key] for r in val])
    val_acc = float((val_pred == val_y).mean())
    print(f"\n[验证] 准确率 {val_acc:.4f}  ({int((val_pred == val_y).sum())}/{len(val_y)})")

    if args.task == "color":
        # 只有颜色任务需要 ΔE 阈值（CV 判据）
        val_de = np.array([r["delta_e"] for r in val])
        correct_mask = val_pred == val_y
        t_accept = float(np.percentile(val_de[correct_mask], 95)) if correct_mask.any() else 3.0
        t_reject = float(max(t_accept * 1.5, np.percentile(val_de, 99)))
        print(f"[阈值] T_accept={t_accept:.3f}  T_reject={t_reject:.3f}")
        with open("checkpoints/thresholds_real.json", "w", encoding="utf-8") as f:
            json.dump({"T_accept": round(t_accept, 3), "T_reject": round(t_reject, 3),
                       "source": "验证集 ΔE 的 P95（分类正确样本）"},
                      f, ensure_ascii=False, indent=2)
    else:
        t_accept = None
        t_reject = None

    if args.val_only:
        print("\n[仅验证] 按要求跳过测试集")
        return

    # ── 测试集（只跑这一次）────────────────────────
    test_pred = predict(test)
    test_y = np.array([r[key] for r in test])
    acc = float((test_pred == test_y).mean())

    cm = np.zeros((n_cls, n_cls), int)
    for p, t in zip(test_pred, test_y):
        cm[t, p] += 1

    print(f"\n=== 测试集结果（只跑这一次）===")
    print(f"准确率: {acc:.4f}  ({int((test_pred == test_y).sum())}/{len(test_y)})")

    report = {
        "task": args.task,
        "test_accuracy": round(acc, 4),
        "val_accuracy": round(val_acc, 4),
        "best_val_acc": round(float(best_acc), 4),
        "n_test": len(test_y),
        "n_classes": n_cls,
        "class_names": names,
        "confusion_matrix": cm.tolist(),
    }
    if t_accept is not None:
        report["thresholds"] = {"T_accept": round(t_accept, 3), "T_reject": round(t_reject, 3)}

    os.makedirs("checkpoints", exist_ok=True)
    with open(REPORT_ITEM if args.task == "item" else REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[报告] {REPORT_ITEM if args.task == 'item' else REPORT}")

    # 逐件看准确率，方便找出哪几件容易混
    print("\n逐件准确率：")
    for i, nm in enumerate(names):
        m = test_y == i
        if m.sum() == 0:
            continue
        print(f"  {nm:10s} {int((test_pred[m] == i).sum())}/{int(m.sum())}")


if __name__ == "__main__":
    main()
