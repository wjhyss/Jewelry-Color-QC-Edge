# Jewelry-Color-QC-Edge · 仿金饰品智能色差检测与边缘视觉质检系统

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv)
![PyTorch](https://img.shields.io/badge/PyTorch-Lightweight%20CNN-ee4c2c?logo=pytorch)
![ONNX](https://img.shields.io/badge/ONNX-461%20KB%20Edge%20Model-005ced?logo=onnx)
![Edge](https://img.shields.io/badge/Edge-RDK%20X3%20Ready-0f172a)
![License](https://img.shields.io/badge/License-MIT-slate)

> **核心设计原则**：颜色是物理测量问题（有国际标准公式 $\Delta E_{00}$），交给确定性 CV；饰品款式是视觉分类问题（规则写不出来），交给轻量分层 CNN；最终导出 **461 KB ONNX 模型** 落地至 **RDK X3 边缘端** 与 **1.45 MB 单文件离线网页 Demo**。

> **在线体验（GitHub Pages）**：[**点击在线拖图体验单文件质检 Demo**](https://wjhyss.github.io/Jewelry-Color-QC-Edge/)（本地也可直接双击打开 [`docs/index.html`](./docs/index.html)）。

---

## 一、效果预览（原图 → 色卡自校准 → 相对色相抠图）

| 样品 | 原始输入图像 | 3 参数增益色彩校准 | 有效金属区域提取 |
|---|---|---|---|
| **S01** | ![S01 Raw](./assets/s01_raw.jpg) | ![S01 Calib](./assets/s01_calib.jpg) | ![S01 Mask](./assets/s01_mask.jpg) |
| **S05** | ![S05 Raw](./assets/s05_raw.jpg) | ![S05 Calib](./assets/s05_calib.jpg) | ![S05 Mask](./assets/s05_mask.jpg) |

---

## 二、系统架构与 6 步质检管线

```mermaid
flowchart LR
    A[输入图像<br/>饰品 + 五色卡] --> B[五色卡定位<br/>360/360 检出]
    B --> C[3参数增益色彩校准<br/>留一法误差 -22%]
    C --> D[HSV + 相对色相分割<br/>排除背景/阴影/胶带]
    D --> E1[CIELAB 中位数代表色<br/>CIEDE2000 ΔE00 三态判定]
    D --> E2[384×384 方形裁剪<br/>461 KB 分层 ONNX CNN]
    E1 --> F[输出: 颜色类别 / ΔE00 / 合格·待复检·不合格]
    E2 --> F
```

### 关键工程设计
1. **按“拍摄组”整组划分训练 / 验证 / 测试集**：杜绝同一组连拍照片跨集泄露造成的虚假高分。
2. **禁止在 Gamma 编码的 sRGB 空间直接求平均**：严格按 `sRGB → 线性 RGB（去 Gamma）→ XYZ (D65) → CIELAB` 转换，并以中位数代表色对抗高光/边缘异常像素。
3. **两级分层识别（5 品类 → 17 具体款式）**：先保底分大品类，再在品类内细分具体款式，在小样本场景下显著优于直接 17 类扁平分类。

---

## 三、实测核心指标

| 任务模块 | 实测指标 | 说明 |
|---|---|---|
| **五色卡自动定位** | **360 / 360 (100%)** | 实拍工业数据全量检出 |
| **3 参数增益色彩校准** | 留一法误差降低 **22%** | 有效补偿光源色温与亮度漂移 |
| **颜色同件测量重复性** | 中位 **2.50 ΔE** / **P90 3.41 ΔE** | 显著小于 5.0 ΔE 合格容差（基于 EER 分析确定） |
| **三态质量判定阈值** | `≤ 4.59` 合格 ｜ `4.59~6.89` 待复检 ｜ `> 6.89` 不合格 | 兼顾误杀率（FAR）与漏检率（FRR） |
| **分层 CNN（5 品类）** | 验证 **100%** / 测试 **88.2%** | — |
| **分层 CNN（17 款式）** | 验证 **84.2%** / 测试 **69.4%** | 品类正确时达 **78.7%**，显著优于直接 17 分类（56.5%） |
| **边缘模型体量** | **461 KB**（`deploy/model.onnx`） | 支持 RDK X3 + ONNX Runtime 轻量推理 |

---

## 四、工程复盘：三个极具价值的“负结果”

> **工程结论：代理指标好看 ≠ 真实工业测得准。**

| 尝试过的复杂方案 | 表面指标 | 实际致命缺陷 | 最终决策 |
|---|---|---|---|
| **9 参数多约束仿射 / 多项式校准** | 5 色块拟合误差 `6.24 → 2.00` | 仅 5 个色块拟合 9 参数严重过拟合，压平金属饱和度，导致款式识别率从 **88.2% 暴跌至 41.2%** | 淘汰，回归 3 参数增益模型 |
| **学习式 MLP 色彩标定** | 验证集误差 `2.39 → 1.36` | 跨拍摄条件直接崩溃，测试集误差从 `2.08` 飙升至 `5.59` | 淘汰，坚持物理可解释校准 |
| **9 种代表色统计方法对比** | 各方法差异均在 `0.5 ΔE` 以内 | 复杂聚类收益极低但增加计算开销与不稳定风险 | 选最稳健的中位数代表色 |

---

## 五、目录结构

```text
Jewelry-Color-QC-Edge/
├── src/                    # 核心 CV 与轻量 CNN 算法库
│   ├── card_detect.py      # 五色卡自动定位与 5 色块读数
│   ├── calibrate.py        # 3 参数增益色彩校准
│   ├── sample_detect.py    # 相对色相金属饰品区域提取
│   ├── cv_pipeline.py      # 线性 RGB -> XYZ -> CIELAB -> CIEDE2000 (ΔE00)
│   └── model.py            # 轻量级共享特征嵌入 + 分层分类头
├── edge/
│   ├── rdk_demo.py         # RDK X3 边缘端推理主程序（支持静态图 & USB 摄像头实时流）
│   └── requirements.txt    # 边缘端最小依赖
├── deploy/
│   ├── model.onnx          # 461 KB 导出的分层识别 ONNX 模型
│   └── meta.json           # 5 类标准色 Lab、容差、三态阈值与校准基准
├── scripts/                # 数据清洗、按组划分、训练、对比实验与 ONNX 导出脚本
├── docs/
│   └── index.html          # 1.45 MB 零依赖单文件离线质检网页 Demo（适配 GitHub Pages）
├── assets/                 # 流程三联对比展示图
└── requirements.txt
```

---

## 六、快速运行

### 1. 零安装体验单文件网页 Demo
直接双击打开 [`docs/index.html`](./docs/index.html)，拖入饰品图片或点击内置示例即可离线完成识别与 $\Delta E_{00}$ 判定。

### 2. RDK X3 / PC 边缘推理
```bash
pip install -r edge/requirements.txt

# 单张图测试
python edge/rdk_demo.py --image assets/s01_raw.jpg

# USB 摄像头实时质检（建议 720p）
python edge/rdk_demo.py --camera 0 --width 1280 --height 720
```

---

## License
MIT License.
