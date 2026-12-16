---
name: leaf-allometry-modeling
description: 从 YOLO 实例分割掩码（或监督多边形标签）中提取叶片几何表型，完成质控、叶面积异速生长模型拟合与多模型对比评估，并生成可交互网页报告。适用于“叶片/器官掩码 → 形态特征 → 叶面积建模”的可复现分析流程。
---

# Leaf Allometry Modeling（叶片形态表型与叶面积异速生长建模）

## 任务目标

给定一批带实例分割标注（YOLO-seg 多边形）或模型预测掩码的叶片图像，自动完成：

1. **几何特征提取**：为每个叶片实例计算面积 `A`、最小外接矩形长度 `L` 与宽度 `W`、长宽比 `AR`、周长、圆形度、凸包实度等；
2. **数据质控**：剔除退化实例，输出质控日志；
3. **建模**：检验经典叶面积系数 `A = k·L·W`（参考 Montgomery 1911 玉米系数 `k = 0.75`）在混合数据上的适用性，拟合本地 `k` 及其 95% 置信区间，比较幂律模型、分层 `k`、随机森林、梯度提升树等模型；
4. **评估与可视化**：在独立测试集上输出 R²、RMSE、MAE、MAPE、MdAPE、±20% 命中率、偏差，并生成可交互网页报告。

## 何时使用

- 需要从叶片实例分割结果估算叶面积、检验叶面积经验公式、做叶片表型建模；
- 需要复现“形态尺度 → 面积”异速生长关系（allometric scaling）；
- 换用其他作物/器官数据时，只需替换输入目录与类别名，流程可直接复用。

## 输入数据规范

```text
<DATASET_ROOT>/
├── yolo_leaf_train/images/train/*.jpg   + labels/train/*.txt
├── yolo_leaf_val/images/val/*.jpg       + labels/val/*.txt
└── yolo_leaf_test/images/test/*.jpg     + labels/test/*.txt
```

- 标签格式：Ultralytics YOLO-seg，每行 `class x1 y1 x2 y2 ...`，坐标归一化到 `[0,1]`；
- 类别：本流程针对单类 `class 0 = leaf`，预测掩码也可按同一格式（多边形轮廓）接入；
- 图像可为任意分辨率，特征以**像素单位**计算；`k = A/(L·W)` 为无量纲比值，与尺度无关，已知比例尺（cm/px）时面积可直接换算：`A_cm² = A_px · s²`。

## 输出规范

| 输出 | 路径 | 说明 |
| --- | --- | --- |
| 特征表 | `data/leaf_features.csv` | 每行一个叶片实例及其几何特征 |
| 模型指标 | `data/model_metrics.json` | 拟合系数、置信区间、幂律参数、数据规模 |
| 模型对比 | `data/model_comparison.csv` | 各模型验证/测试集指标 |
| 叶形分层 | `data/shape_strata.csv` | 不同长宽比档位的 k 与误差 |
| 测试预测 | `data/test_predictions.csv` | 测试集逐叶预测（供交互可视化） |
| 报告网页 | `index.html` | 单文件交互报告（可部署到 GitHub Pages） |

## 工作流步骤（按顺序执行）

### Step 1　输入检查
- 检查三个 split 目录存在、图片-标签一一对应、标签行可解析（`class + ≥3 个点`）。
- 记录：标注图片数、原始实例数、跳过实例数。

### Step 2　几何特征提取

```bash
python scripts/extract_features.py --root <DATASET_ROOT> --out data/leaf_features.csv --min-area 50
```

实现要点（`scripts/extract_features.py`）：
1. 将归一化多边形按原图分辨率还原为像素坐标并裁剪到图像边界；
2. 在实例外接框的局部掩码上 `cv2.fillPoly` 栅格化；
3. `area_px` = 掩码像素数；`length_px / width_px` = `cv2.minAreaRect` 的长边/短边；
4. 计算 `aspect_ratio = L/W`、`extent = A/(L·W)`、`circularity = 4πA/P²`、`solidity = A/A_hull`、`perimeter_px`；
5. 追加 `lw_product = L·W` 与 `k_inst = A/(L·W)`。

### Step 3　质量控制（硬门槛）
- 删除 `A ≤ 0`、`L ≤ 0`、`W ≤ 0`、非有限值；
- 删除 `k_inst < 0.05` 或 `> 1.0` 的退化/错误多边形；
- 删除 `solidity < 0.1` 或 `aspect_ratio > 40` 的极端实例；
- 在报告中公开 `原始实例数 / 剔除数 / 保留数`，保证可追溯。

### Step 4　数据划分与拟合
- 使用官方划分：`train` 拟合，`val` 仅作参考，`test` 独立评估；测试集只使用一次；
- 拟合本地系数：`k_hat = ΣA / Σ(L·W)`（过原点最小二乘），并对**图像分组 bootstrap（1000 次）**给出 95% 置信区间；
- 参考系数检验：固定 `k = 0.75`（Montgomery 1911 玉米叶面积公式），报告其偏差与误差；
- 对比模型（输入仅使用尺子可测的 `L、W` 及其派生 `AR`，不引入泄漏特征）：
  1. 均值基线；
  2. 固定系数 `A = 0.75·L·W`；
  3. 拟合比例模型 `A = k_hat·L·W`；
  4. 线性回归 `A ~ 1 + L + W + L·W`；
  5. 幂律模型 `ln A = b0 + b1 ln L + b2 ln W`（含 Duan smearing 修正）；
  6. 叶形分层 k 模型（`AR<2`、`2≤AR<4`、`AR≥4` 三段各自拟合 k）；
  7. 随机森林（`L, W, AR`）；
  8. 梯度提升树（`L, W, AR`）。

### Step 5　评估与质量检查
- 必报指标：`R²`、`RMSE (px²)`、`MAE (px²)`、`MAPE`、`MdAPE`、`±20% 命中率`、`bias%`；
- 分层报告：三档叶形的 `k_class`、固定系数 vs 拟合系数的指标；
- 通过标准（否则回到 Step 2/4 排查）：
  - 质控后无 NaN、无 `k_inst ∉ (0,1]`；
  - 测试集样本数与划分清单一致；
  - 拟合 k 的 95% CI 不包含 0.75 时，必须在结论中明确指出经典系数在本数据上不适用；
  - 最佳模型测试集 `R² > 0.90`，否则检查特征提取与数据泄漏。

### Step 6　报告与发布

```bash
python scripts/fit_models.py
python scripts/build_report.py
```

- `build_report.py` 读取 `data/model_metrics.json`、`model_comparison.csv`、`shape_strata.csv`、`test_predictions.csv`，生成单文件 `index.html`；
- 页面必须包含：研究问题、SKILL 工作流说明、数据与方法、可交互散点图（模型切换）、模型对比表、叶形分层结果、误差分析、调用记录、复现命令；
- 将 `index.html` 与仓库一起发布到 GitHub Pages。

## 复现命令

```bash
pip install -r requirements.txt   # numpy pandas opencv-python pillow scikit-learn matplotlib
python scripts/extract_features.py
python scripts/fit_models.py
python scripts/make_figures.py
python scripts/build_report.py
```

## 参考

- LaaGee Universal Leaf Segmentation Dataset (CC BY 4.0): https://huggingface.co/datasets/LaaGee/laagee-leaf-segmentation-yolo-v1
- Montgomery, E. G. (1911). Correlation studies in corn. *Nebraska Agricultural Experiment Station Annual Report*, 24, 108–159.（玉米叶面积 `0.75 × 长 × 宽` 经验系数）
- Weyler et al. (2024). PhenoBench — A Large Dataset and Benchmarks for Semantic Image Interpretation in the Agricultural Domain. *IEEE TPAMI*, 46(12), 9583–9594.
