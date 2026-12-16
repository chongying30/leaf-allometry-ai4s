# -*- coding: utf-8 -*-
"""Step 6: 读取分析结果并生成单文件交互网页报告 index.html。"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TEMPLATE = ROOT / "scripts" / "template.html"


def fmt_int(x):
    return f"{int(round(x)):,}"


def fmt_signed(x, nd=1):
    return ("+" if x >= 0 else "") + f"{x:.{nd}f}"


def build_comp_table(comp):
    order = ["fixed_k_0.75", "fitted_k", "ols_linear", "power_law",
             "shape_class_k", "random_forest", "gradient_boosting"]
    rows = comp.set_index("model").loc[order].reset_index()
    html = ['<table class="data">',
            '<tr><th class="l">模型</th><th>测试 R² ↑</th><th>RMSE (px²) ↓</th>'
            '<th>MAE (px²) ↓</th><th>MAPE (%) ↓</th><th>MdAPE (%) ↓</th>'
            '<th>±20% 命中率 (%) ↑</th><th>偏差 (%)</th></tr>']
    for _, r in rows.iterrows():
        cls = ""
        if r["model"] == "fixed_k_0.75":
            cls = ' class="ref"'
        elif r["model"] == "random_forest":
            cls = ' class="best"'
        elif r["model"] == "fitted_k":
            cls = ' class="hl"'
        html.append(
            f'<tr{cls}><td class="l">{r["name"]}</td>'
            f'<td>{r["test_R2"]:.3f}</td>'
            f'<td>{fmt_int(r["test_RMSE"])}</td>'
            f'<td>{fmt_int(r["test_MAE"])}</td>'
            f'<td>{r["test_MAPE"]:.1f}</td>'
            f'<td>{r["test_MdAPE"]:.1f}</td>'
            f'<td>{r["test_within20_pct"]:.1f}</td>'
            f'<td>{fmt_signed(r["test_bias_pct"])}</td></tr>')
    html.append("</table>")
    return "\n".join(html)


def build_strata_table(strata):
    label = {
        "broad(<2)": "宽叶　AR &lt; 2",
        "medium(2-4)": "中间　2 ≤ AR &lt; 4",
        "narrow(>=4)": "窄叶　AR ≥ 4",
    }
    html = ['<table class="data">',
            '<tr><th class="l">叶形档位（长宽比）</th><th>训练 / 测试叶片数</th><th>分层 k</th>'
            '<th>经典 0.75 固定系数<br>R² / MAPE (%)</th>'
            '<th>全局拟合 k<br>R² / MAPE (%)</th>'
            '<th>叶形分层 k<br>R² / MAPE (%)</th></tr>']
    for _, r in strata.iterrows():
        html.append(
            f'<tr><td class="l">{label.get(r["class"], r["class"])}</td>'
            f'<td>{int(r["n_train"]):,} / {int(r["n_test"]):,}</td>'
            f'<td><b>{r["k_class"]:.3f}</b></td>'
            f'<td>{r["test_R2_fixed075"]:.3f} / {r["test_MAPE_fixed075"]:.1f}</td>'
            f'<td>{r["test_R2_global_k"]:.3f} / {r["test_MAPE_global_k"]:.1f}</td>'
            f'<td>{r["test_R2_class_k"]:.3f} / {r["test_MAPE_class_k"]:.1f}</td></tr>')
    html.append("</table>")
    return "\n".join(html)


def build_report_json(metrics, comp, pred):
    comp_map = {}
    for _, r in comp.iterrows():
        key = str(r["model"]).replace(".", "_")
        comp_map[key] = (
            f"{{r2:{round(float(r['test_R2']), 4)},mape:{round(float(r['test_MAPE']), 2)},"
            f"mdape:{round(float(r['test_MdAPE']), 2)},within20:{round(float(r['test_within20_pct']), 2)},"
            f"bias:{round(float(r['test_bias_pct']), 2)}}}"
        )
    # 网页展示用：按面积排序后等距抽取 300 片，覆盖全量程（指标表仍基于全量 1,159 片）
    pred_sorted = pred.sort_values("area_px").reset_index(drop=True)
    n_show = 300
    if len(pred_sorted) > n_show:
        idx = [int(round(i * (len(pred_sorted) - 1) / (n_show - 1))) for i in range(n_show)]
        pred_show = pred_sorted.iloc[idx]
    else:
        pred_show = pred_sorted
    points = []
    for _, r in pred_show.iterrows():
        points.append([
            round(float(r["aspect_ratio"]), 3),
            round(float(r["k_inst"]), 4),
            int(round(r["area_px"])),
            int(round(r["length_px"] * r["width_px"])),
            round(float(r["length_px"]), 1),
            round(float(r["width_px"]), 1),
            int(round(r["pred_fixed_k_0.75"])),
            int(round(r["pred_fitted_k"])),
            int(round(r["pred_power_law"])),
            int(round(r["pred_shape_class_k"])),
            int(round(r["pred_random_forest"])),
            int(round(r["pred_gradient_boosting"])),
        ])
    return {
        "k": round(metrics["k_estimate"]["fitted_k_train"], 6),
        "ci": [round(v, 6) for v in metrics["k_estimate"]["ci95"]],
        "refK": metrics["k_estimate"]["reference_k"],
        "comp": comp_map,
        "points": points,
    }


def main():
    metrics = json.loads((DATA / "model_metrics.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(DATA / "model_comparison.csv")
    strata = pd.read_csv(DATA / "shape_strata.csv")
    pred = pd.read_csv(DATA / "test_predictions.csv")

    comp_idx = comp.set_index("model")
    ds = metrics["dataset"]
    sc = ds["split_counts"]
    k_est = metrics["k_estimate"]
    pl = metrics["power_law"]

    report = build_report_json(metrics, comp, pred)

    tokens = {
        "N_QC": f"{ds['instances_qc']:,}",
        "N_IMG": f"{ds['images_labeled']:,}",
        "TRAIN_IMG": f"{sc['train']['images']:,}",
        "TRAIN_LEAVES": f"{sc['train']['leaves']:,}",
        "VAL_IMG": f"{sc['val']['images']:,}",
        "VAL_LEAVES": f"{sc['val']['leaves']:,}",
        "TEST_IMG": f"{sc['test']['images']:,}",
        "TEST_LEAVES": f"{sc['test']['leaves']:,}",
        "K": f"{k_est['fitted_k_train']:.3f}",
        "K_LO": f"{k_est['ci95'][0]:.3f}",
        "K_HI": f"{k_est['ci95'][1]:.3f}",
        "BIAS075": f"{k_est['reference_bias_pct_test']:.1f}",
        "BIASFIT": fmt_signed(comp_idx.loc["fitted_k", "test_bias_pct"]),
        "BIASRF": fmt_signed(comp_idx.loc["random_forest", "test_bias_pct"]),
        "POWER_C": f"{pl['c']:.3f}",
        "POWER_A": f"{pl['exponent_L']:.3f}",
        "POWER_B": f"{pl['exponent_W']:.3f}",
        "COMP_TABLE": build_comp_table(comp),
        "STRATA_TABLE": build_strata_table(strata),
    }

    # 先写网页数据文件 data/report-data.js
    data_js = DATA / "report-data.js"
    comp_js = "{" + ",".join(f"{k}:{v}" for k, v in report["comp"].items()) + "}"
    pts_js = "[" + ",".join("[" + ",".join(str(x) for x in row) + "]" for row in report["points"]) + "]"
    data_text = (f"window.REPORT_DATA = {{k:{report['k']},ci:{json.dumps(report['ci'])},"
                 f"refK:{report['refK']},comp:{comp_js},points:{pts_js}}};\n")
    data_js.write_text(data_text, encoding="utf-8")

    html = TEMPLATE.read_text(encoding="utf-8")
    for key, val in tokens.items():
        html = html.replace("{{" + key + "}}", val)

    # 检查是否还有未替换的占位符
    import re
    left = re.findall(r"\{\{[A-Z0-9_]+\}\}", html)
    if left:
        raise SystemExit(f"Unreplaced tokens: {sorted(set(left))}")

    out = ROOT / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"OK  wrote {out} ({out.stat().st_size/1024:.1f} KB) and {data_js} "
          f"({data_js.stat().st_size/1024:.1f} KB, {len(report['points'])} shown points)")


if __name__ == "__main__":
    main()
