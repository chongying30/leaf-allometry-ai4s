# 从叶片掩码到叶面积异速生长模型 · leaf-allometry-ai4s

D2RS 2026 Autumn《AI4S 工作流与数据分析项目》（week-03-ai4s-project）提交仓库。

**作者：** 解家亮（学号 2026303120581，农业工程与信息技术）
**在线报告：** https://chongying30.github.io/leaf-allometry-ai4s/
**仓库地址：** https://github.com/chongying30/leaf-allometry-ai4s

---

## 项目简介

叶面积是最基础的表型性状之一，田间常用异速生长公式 `A = k · L · W` 由叶长 L、叶宽 W 估算面积，经典玉米系数取 k = 0.75（Montgomery, 1911）。本项目把 YOLO 实例分割掩码转化为几何表型，检验经典系数能否迁移到混合物种叶片，并比较多种建模方案。

工作流已沉淀为自定义 **SKILL**：`skills/leaf-allometry-modeling/SKILL.md`，包含输入规范、六步分析流程、质控门槛与输出格式，AI Agent 可按文件逐步复现。

### 核心结果（独立测试集 1,159 片叶）

| 模型 | 测试 R² | MdAPE | ±20% 命中率 | 偏差 |
|---|---:|---:|---:|---:|
| 经典固定 k = 0.75 | 0.923 | 20.0% | 49.8% | +18.8% |
| 拟合比例模型 k = 0.607 | 0.939 | 15.2% | 66.3% | −3.9% |
| 幂律模型 | 0.918 | 16.5% | 61.1% | −11.0% |
| 叶形分层 k | 0.944 | 15.7% | 63.1% | −3.4% |
| **随机森林（L, W, AR）** | **0.962** | **14.8%** | 63.9% | −2.1% |
| 梯度提升树（L, W, AR） | 0.956 | 16.4% | 59.7% | −3.3% |

- 本地拟合 **k = 0.607**（按图像分组 bootstrap 95% CI：0.599–0.615），置信区间不含 0.75；经典系数系统性高估叶面积 18.8%。
- 叶形越窄 k 越低：宽叶（AR<2）0.627、中间（2–4）0.578、窄叶（≥4）0.570；固定 0.75 在窄叶上 R² 仅 0.712。
- 随机森林仅用尺子可测的 L、W、AR 即取得最佳精度（R²=0.962、MdAPE=14.8%）。

## 数据来源

- **数据集：** [LaaGee Universal Leaf Segmentation Dataset](https://huggingface.co/datasets/LaaGee/laagee-leaf-segmentation-yolo-v1)（CC BY 4.0，YOLO-seg 多边形格式）
- 规模：4,343 张图像、11,286 个叶片多边形实例；按 SKILL 质控剔除 16 个退化实例后保留 **11,270** 片叶（3,877 张含叶图像）。
- 官方划分：train 3,099 图 / 8,852 叶；val 385 图 / 1,259 叶；test 393 图 / 1,159 叶。

> 由于原始图像数据体积较大，本仓库不直接托管数据集。请从 Hugging Face 下载并解压为如下结构（`--root` 指向该目录）：
>
> ```
> leafseg/
> └── yolo_leaf_{train,val,test}/
>     ├── images/{train,val,test}/*.jpg
>     └── labels/{train,val,test}/*.txt
> ```

## 复现步骤

环境：Python 3.10+（本机使用 Python 3.13），依赖见 `requirements.txt`。

```bash
pip install -r requirements.txt

# Step 2 掩码 → 几何特征（约 2.4 MB CSV）
python scripts/extract_features.py --root <DATASET_ROOT> --out data/leaf_features.csv --min-area 50

# Step 3–5 质控、拟合 k、多模型评估
python scripts/fit_models.py

# Step 6 生成交互网页报告 (index.html + data/report-data.js)
python scripts/make_demo_svg.py --root <DATASET_ROOT>   # 图 1 矢量示意（可选）
python scripts/build_report.py
```

`build_report.py` 依赖 `data/model_metrics.json`、`data/model_comparison.csv`、`data/shape_strata.csv` 与 `data/test_predictions.csv`，因此需先完整运行前两步脚本。当前仓库由作者本机直接同步，`scripts/make_figures.py` 生成的 JPG 版示例图未随仓库托管，网页使用的是 `make_demo_svg.py` 生成的矢量示意图。

> 说明：主仓库包含完整的汇总结果（`model_metrics.json`、`model_comparison.csv`、`shape_strata.csv`）和作图数据 `report-data.js`（按面积等距抽取 300 个测试叶片，指标表基于全部 1,159 个测试叶片）。全量 `leaf_features.csv`（2.4 MB）与 `test_predictions.csv`（256 KB）因体积限制未直接提交，可由上述脚本完全重新生成。

## 目录结构

```
leaf-allometry-ai4s/
├── index.html                          # 在线报告入口（GitHub Pages）
├── README.md
├── requirements.txt
├── workflow-log.md                     # SKILL 调用记录与质控检查
├── .nojekyll
├── skills/
│   └── leaf-allometry-modeling/
│       └── SKILL.md                    # 自定义 SKILL：流程、规范、质控、产出
├── scripts/
│   ├── extract_features.py             # 掩码 → 面积/外接矩形/形状特征
│   ├── fit_models.py                   # 质控 + bootstrap + 8 个模型对比
│   ├── make_demo_svg.py                # 单叶测量矢量示意
│   ├── build_report.py                 # 生成 index.html + report-data.js
│   └── template.html                   # 报告页面模板
├── assets/
│   ├── style.css
│   ├── app.js                          # 交互散点图与模型切换
│   └── measure_demo.svg
└── data/
    ├── model_metrics.json              # 关键指标与拟合参数
    ├── model_comparison.csv            # 8 个模型验证/测试集指标
    ├── shape_strata.csv                # 叶形分层结果
    └── report-data.js                  # 网页内嵌数据（300 抽样点 + 指标）
```

## 参考

- LaaGee Universal Leaf Segmentation Dataset (CC BY 4.0): https://huggingface.co/datasets/LaaGee/laagee-leaf-segmentation-yolo-v1
- Montgomery, E. G. (1911). Correlation studies in corn. *Nebraska Agricultural Experiment Station Annual Report*, 24, 108–159.
- Weyler et al. (2024). PhenoBench — A Large Dataset and Benchmarks for Semantic Image Interpretation in the Agricultural Domain. *IEEE TPAMI*, 46(12), 9583–9594.
