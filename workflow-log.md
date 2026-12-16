# SKILL 调用记录 · week-03-ai4s-project

- 日期：2026-12-16
- 执行环境：Windows 11 + PowerShell 7，Python 3.13.9（numpy / pandas 2.3.3 / opencv / scikit-learn 1.7.2）
- 使用的 SKILL：`skills/leaf-allometry-modeling/SKILL.md`（本项目自建）
- 数据：`LaaGee/laagee-leaf-segmentation-yolo-v1`（CC BY 4.0），本地解压至 `leafseg/`

## 调用方式

由 AI Agent 读取 `SKILL.md` 的“工作流步骤”和“质量门槛”，按 Step 1–6 依次执行对应脚本，并将每步日志与产出写回 `data/` 与 `assets/`。各步骤输入输出均与 SKILL 的“输入规范 / 输出规范”一致。

## Step 1–2　输入检查与几何特征提取

```bash
python scripts/extract_features.py --root <DATASET_ROOT> --out data/leaf_features.csv --min-area 50
```

- 遍历 `train/val/test` 三个 split 的 YOLO-seg 多边形标签，用 `cv2.fillPoly` 栅格化局部掩码。
- 每片叶输出：`area_px, length_px, width_px, aspect_ratio, extent, circularity, solidity, perimeter_px, lw_product, k_inst`。
- 日志：`instances parsed=11286 kept=11286 excluded=0`。
- 分布：test 1,160 / train 8,865 / val 1,261 个原始实例；`k_inst` 分位 0.01=0.141、0.05=0.249、0.50=0.622、0.95=0.793、0.99=0.860；AR 中位数 2.30。
- 产出：`data/leaf_features.csv`（11,286 行）。

## Step 3–5　质量控制、拟合与模型评估

```bash
python scripts/fit_models.py
```

质控规则（来自 SKILL）：删除 A/L/W≤0、非有限值、`k_inst∉[0.05,1.0]`、`solidity<0.1`、`AR>40`。

- 质控剔除 16 个实例，保留 **11,270** 个叶片，来自 3,877 张含叶图像。
- 划分：train 3,099 图 / 8,852 叶；val 385 图 / 1,259 叶；test 393 图 / 1,159 叶（沿用官方划分，无泄漏）。
- 拟合系数（train，过原点最小二乘）：**k = 0.607149**；按图像分组 bootstrap（1,000 次）95% CI = **[0.59890, 0.61498]**。
- 经典系数检验：0.75 不在 95% CI 内；测试集固定 0.75 面积加权偏差 **+18.77%**。
- 幂律模型：`A = 0.7794 · L^0.9332 · W^1.0164`，Duan smearing 系数 1.0578。
- 线性回归 OLS：`intercept=3187.83, coef_L=-16.91, coef_W=-30.42, coef_LW=0.7033`。
- 产出：`data/model_metrics.json`、`data/model_comparison.csv`、`data/shape_strata.csv`、`data/test_predictions.csv`。

### 质量门槛检查

| 检查项 | 门槛 | 实际 | 结果 |
|---|---|---|---|
| 缺失/非有限特征 | 质控后为 0 | 0（剔除 16 个异常实例后） | 通过 |
| k 置信区间与 0.75 关系 | 若不含 0.75 必须说明 | 95% CI [0.599, 0.615]，不含 0.75；报告已明确说明 | 通过 |
| 最佳模型测试 R² | > 0.90 | 0.962（随机森林） | 通过 |
| 预测特征防泄漏 | 只用 L、W、AR | 树模型输入 `(L, W, AR)`；线性/幂律只用 L、W | 通过 |

### 测试集模型对比（1,159 片叶）

| 模型 | R² | RMSE (px²) | MAE (px²) | MAPE (%) | MdAPE (%) | ±20% 命中率 (%) | 偏差 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 均值基线 | -0.001 | 69,833 | 41,153 | 593.4 | 562.2 | 2.8 | -5.5 |
| 经典固定 k=0.75 | 0.923 | 19,410 | 7,238 | 43.1 | 20.0 | 49.8 | +18.8 |
| 拟合比例模型 A=k·L·W | 0.939 | 17,208 | 6,027 | 29.3 | 15.2 | 66.3 | -3.9 |
| 线性回归 OLS | 0.946 | 16,227 | 5,976 | 30.5 | 20.6 | 48.7 | -3.3 |
| 幂律模型 A=c·L^a·W^b | 0.918 | 19,955 | 7,126 | 28.8 | 16.5 | 61.1 | -11.0 |
| 叶形分层 k | 0.944 | 16,589 | 5,966 | 28.8 | 15.7 | 63.1 | -3.4 |
| 随机森林 (L,W,AR) | 0.962 | 13,586 | 5,072 | 25.0 | 14.8 | 63.9 | -2.1 |
| 梯度提升树 (L,W,AR) | 0.956 | 14,720 | 5,320 | 25.5 | 16.4 | 59.7 | -3.3 |

### 叶形分层结果

| 档位 | 训练/测试叶数 | 分层 k | 固定 0.75 R²/MAPE | 全局 k R²/MAPE | 分层 k R²/MAPE |
|---|---|---|---|---:|---:|
| 宽叶 AR<2 | 3,534 / 472 | 0.627 | 0.922 / 35.3% | 0.931 / 25.5% | 0.937 / 25.8% |
| 中间 2–4 | 2,644 / 357 | 0.578 | 0.882 / 48.7% | 0.960 / 31.4% | 0.958 / 31.0% |
| 窄叶 AR≥4 | 2,674 / 330 | 0.570 | 0.712 / 48.3% | 0.849 / 32.4% | 0.856 / 30.8% |

## Step 6　图表与交互报告

```bash
python scripts/make_demo_svg.py --root <DATASET_ROOT>
python scripts/build_report.py
```

- `make_demo_svg.py`：选取 `test_salma_00199` 中面积最大的真实实例（L=622 px、W=80 px、A=34,484 px²、k=0.692），绘制 `assets/measure_demo.svg`。
- `build_report.py`：生成 `index.html`（23.8 KB）与 `data/report-data.js`（21.6 KB，300 个按面积等距抽取的测试叶片 + 全量模型指标），页面提供叶形筛选、模型切换与悬停提示。
- 页面已在本地用 Edge 无头模式截图核验：样式、SVG 示意图、两幅 Canvas 散点图与指标卡均正常渲染。

## 发布

- GitHub 仓库：https://github.com/chongying30/leaf-allometry-ai4s
- GitHub Pages：https://chongying30.github.io/leaf-allometry-ai4s/