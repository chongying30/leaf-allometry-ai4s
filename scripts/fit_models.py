"""Step 2-5 of the leaf-allometry SKILL: QC, model fitting and evaluation.

Input : data/leaf_features.csv  (output of extract_features.py)
Output: data/model_metrics.json, data/model_comparison.csv,
        data/test_predictions.csv, data/shape_strata.csv
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import r2_score

RANDOM_STATE = 42
REFERENCE_K = 0.75  # Montgomery (1911) classic maize leaf-area factor


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ape = np.abs(err / y_true) * 100
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE_px2": float(np.sqrt(np.mean(err ** 2))),
        "MAE_px2": float(np.mean(np.abs(err))),
        "MAPE_pct": float(np.mean(ape)),
        "MdAPE_pct": float(np.median(ape)),
        "within20_pct": float(np.mean(ape <= 20) * 100),
        "bias_pct": float(np.mean(err) / np.mean(y_true) * 100),
    }


def fit_k(df):
    return float(df["area_px"].sum() / df["lw_product"].sum())


def bootstrap_k(df, n_boot=1000, seed=RANDOM_STATE):
    """Cluster bootstrap: resample images, pool their leaves, recompute k."""
    rng = np.random.default_rng(seed)
    groups = {img: g for img, g in df.groupby("image")}
    names = np.array(list(groups.keys()))
    ks = np.empty(n_boot)
    for i in range(n_boot):
        picked = rng.choice(names, size=len(names), replace=True)
        a = sum(groups[n]["area_px"].sum() for n in picked)
        lw = sum(groups[n]["lw_product"].sum() for n in picked)
        ks[i] = a / lw
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


def main():
    df = pd.read_csv("data/leaf_features.csv")

    # ---------- QC ----------
    n_raw = len(df)
    qc_mask = (
        df["area_px"].gt(0)
        & df["length_px"].gt(0)
        & df["width_px"].gt(0)
        & df["k_inst"].between(0.05, 1.0)
        & df["solidity"].between(0.1, 1.05)
        & df["aspect_ratio"].le(40)
        & np.isfinite(df[["area_px", "length_px", "width_px", "k_inst"]].to_numpy()).all(axis=1)
    )
    df = df[qc_mask].copy().reset_index(drop=True)
    qc = {"raw_instances": int(n_raw), "excluded": int(n_raw - len(df)),
          "kept_instances": int(len(df)),
          "images": int(df["image"].nunique())}

    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()

    k_train = fit_k(train)
    k_ci_lo, k_ci_hi = bootstrap_k(train)

    # ---------- Models fitted on train ----------
    # M1 fixed Montgomery k = 0.75
    # M2 fitted proportional k
    # M3 OLS linear: A ~ 1 + L + W + L*W
    Xtr_ols = np.column_stack([train["length_px"], train["width_px"], train["lw_product"]])
    ols = LinearRegression().fit(Xtr_ols, train["area_px"])
    # M4 power law: ln A = b0 + b1 ln L + b2 ln W  (+ Duan smearing)
    Xtr_log = np.column_stack([np.log(train["length_px"]), np.log(train["width_px"])])
    logreg = LinearRegression().fit(Xtr_log, np.log(train["area_px"]))
    smear = float(np.mean(np.exp(np.log(train["area_px"]) - logreg.predict(Xtr_log))))
    # M5 shape-aware class k (3 aspect-ratio strata)
    bins = [0, 2.0, 4.0, np.inf]
    labels = ["broad(<2)", "medium(2-4)", "narrow(>=4)"]
    train["ar_class"] = pd.cut(train["aspect_ratio"], bins=bins, labels=labels, right=False)
    val["ar_class"] = pd.cut(val["aspect_ratio"], bins=bins, labels=labels, right=False)
    test["ar_class"] = pd.cut(test["aspect_ratio"], bins=bins, labels=labels, right=False)
    k_by_class = train.groupby("ar_class", observed=True).apply(
        lambda g: g["area_px"].sum() / g["lw_product"].sum(), include_groups=False)
    # M6 RandomForest on [L, W, AR]
    def feat(d):
        return np.column_stack([d["length_px"], d["width_px"], d["aspect_ratio"]])
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                               random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(feat(train), train["area_px"])
    # M7 HistGradientBoosting on [L, W, AR]
    gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                       random_state=RANDOM_STATE)
    gb.fit(feat(train), train["area_px"])

    def predict_all(d):
        L = d["length_px"].to_numpy()
        W = d["width_px"].to_numpy()
        LW = d["lw_product"].to_numpy()
        out = {}
        out["mean_baseline"] = np.full(len(d), train["area_px"].mean())
        out["fixed_k_0.75"] = REFERENCE_K * LW
        out["fitted_k"] = k_train * LW
        out["ols_linear"] = ols.predict(np.column_stack([L, W, LW]))
        out["power_law"] = np.exp(logreg.predict(np.column_stack([np.log(L), np.log(W)]))) * smear
        class_k = d["ar_class"].map(k_by_class).astype(float).to_numpy()
        out["shape_class_k"] = class_k * LW
        out["random_forest"] = rf.predict(feat(d))
        out["gradient_boosting"] = gb.predict(feat(d))
        return out

    model_names = {
        "mean_baseline": "均值基线",
        "fixed_k_0.75": "经典固定系数 k=0.75",
        "fitted_k": "拟合比例模型 A=k·L·W",
        "ols_linear": "线性回归 OLS",
        "power_law": "幂律模型 A=c·L^a·W^b",
        "shape_class_k": "叶形分层 k 模型",
        "random_forest": "随机森林 (L,W,AR)",
        "gradient_boosting": "梯度提升树 (L,W,AR)",
    }

    pred_val = predict_all(val)
    pred_test = predict_all(test)
    rows = []
    for key in model_names:
        mv = metrics(val["area_px"], pred_val[key])
        mt = metrics(test["area_px"], pred_test[key])
        rows.append({
            "model": key, "name": model_names[key],
            "val_R2": mv["R2"], "val_RMSE": mv["RMSE_px2"], "val_MAPE": mv["MAPE_pct"],
            "test_R2": mt["R2"], "test_RMSE": mt["RMSE_px2"], "test_MAE": mt["MAE_px2"],
            "test_MAPE": mt["MAPE_pct"], "test_MdAPE": mt["MdAPE_pct"],
            "test_within20_pct": mt["within20_pct"],
            "test_bias_pct": mt["bias_pct"],
        })
    comp = pd.DataFrame(rows)
    comp.to_csv("data/model_comparison.csv", index=False)

    # ---------- Shape-stratified analysis (test) ----------
    strata_rows = []
    for cls in labels:
        tr_cls = train[train["ar_class"] == cls]
        te_cls = test[test["ar_class"] == cls]
        k_cls = float(tr_cls["area_px"].sum() / tr_cls["lw_product"].sum())
        y = te_cls["area_px"].to_numpy()
        lw = te_cls["lw_product"].to_numpy()
        m_fixed = metrics(y, REFERENCE_K * lw)
        m_gobal = metrics(y, k_train * lw)
        m_class = metrics(y, k_cls * lw)
        strata_rows.append({
            "class": cls,
            "n_train": int(len(tr_cls)), "n_test": int(len(te_cls)),
            "k_class": k_cls,
            "test_R2_fixed075": m_fixed["R2"], "test_MAPE_fixed075": m_fixed["MAPE_pct"],
            "test_R2_global_k": m_gobal["R2"], "test_MAPE_global_k": m_gobal["MAPE_pct"],
            "test_R2_class_k": m_class["R2"], "test_MAPE_class_k": m_class["MAPE_pct"],
        })
    strata = pd.DataFrame(strata_rows)
    strata.to_csv("data/shape_strata.csv", index=False)

    # ---------- Save test predictions for the interactive report ----------
    test_out = test[["image", "area_px", "length_px", "width_px", "aspect_ratio",
                     "k_inst", "ar_class"]].copy()
    for key in ["fixed_k_0.75", "fitted_k", "power_law", "shape_class_k",
                "random_forest", "gradient_boosting"]:
        test_out["pred_" + key] = pred_test[key]
    test_out.to_csv("data/test_predictions.csv", index=False)

    # ---------- JSON summary ----------
    summary = {
        "dataset": {
            "name": "LaaGee Universal Leaf Segmentation Dataset",
            "license": "CC BY 4.0",
            "source": "https://huggingface.co/datasets/LaaGee/laagee-leaf-segmentation-yolo-v1",
            "images_labeled": qc["images"],
            "instances_raw": qc["raw_instances"],
            "instances_qc": qc["kept_instances"],
            "qc_excluded": qc["excluded"],
            "split_counts": {
                "train": {"images": int(train["image"].nunique()), "leaves": int(len(train))},
                "val": {"images": int(val["image"].nunique()), "leaves": int(len(val))},
                "test": {"images": int(test["image"].nunique()), "leaves": int(len(test))},
            },
        },
        "k_estimate": {
            "fitted_k_train": k_train,
            "ci95": [k_ci_lo, k_ci_hi],
            "reference_k": REFERENCE_K,
            "reference_bias_pct_test": float(
                (REFERENCE_K * test["lw_product"].sum() - test["area_px"].sum())
                / test["area_px"].sum() * 100),
        },
        "power_law": {
            "intercept": float(logreg.intercept_),
            "exponent_L": float(logreg.coef_[0]),
            "exponent_W": float(logreg.coef_[1]),
            "c": float(np.exp(logreg.intercept_) * smear),
            "smearing": smear,
        },
        "ols": {
            "intercept": float(ols.intercept_),
            "coef_L": float(ols.coef_[0]),
            "coef_W": float(ols.coef_[1]),
            "coef_LW": float(ols.coef_[2]),
        },
        "numpy_quantiles": {
            "k_p05": float(df["k_inst"].quantile(0.05)),
            "k_p50": float(df["k_inst"].quantile(0.50)),
            "k_p95": float(df["k_inst"].quantile(0.95)),
            "ar_p50": float(df["aspect_ratio"].quantile(0.50)),
        },
    }
    with open("data/model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("k_train = %.4f, 95%% CI [%.4f, %.4f]" % (k_train, k_ci_lo, k_ci_hi))
    print("power law: A = %.4f * L^%.3f * W^%.3f" % (
        summary["power_law"]["c"], summary["power_law"]["exponent_L"],
        summary["power_law"]["exponent_W"]))
    print(comp[["name", "test_R2", "test_RMSE", "test_MAPE", "test_bias_pct"]].round(4).to_string(index=False))
    print("\nstrata:")
    print(strata.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
