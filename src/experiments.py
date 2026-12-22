"""Experiments on TRAINING data only. Usage: python -m src.experiments 0|1|2|3|4|eda|figures

Run 3 before 4 (4 needs the tuned hyperparameters). "figures" needs final_eval first.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate, validation_curve
from sklearn.pipeline import Pipeline

from src.config import (CATEGORICAL, COLUMNS, COST_FN, COST_FP, FIGURES, FINANCE, NUMERIC, PERSONAL_CAT,
                        PERSONAL_NUM, RESULTS, ROOT, SEMESTER2)
from src.data import load_train
from src.models import GRIDS, calibrated, cv, make_pipeline

JOBS = 5  # one process per CV fold


def cv_row(pipe, X, y, **labels):
    """Mean and std of the 5 validation folds for one configuration."""
    r = cross_validate(pipe, X, y, cv=cv(), scoring=["roc_auc", "f1", "recall", "precision"],
                       return_train_score=True, n_jobs=JOBS)
    return {**labels, "train_auc": r["train_roc_auc"].mean(), "val_auc": r["test_roc_auc"].mean(),
            "val_auc_std": r["test_roc_auc"].std(), "val_f1": r["test_f1"].mean(),
            "val_recall": r["test_recall"].mean(), "val_precision": r["test_precision"].mean()}


def save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{name}.csv", index=False)
    print(f"\n{name}\n{df.round(3).to_string(index=False)}")
    return df


def metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold, "accuracy": (tp + tn) / len(y),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "cost_per_student": (COST_FN * fn + COST_FP * fp) / len(y)}


def eda():
    X, y = load_train()
    rows = []
    for name, desc in COLUMNS.values():
        s, code = X[name], name in CATEGORICAL + PERSONAL_CAT
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        # The IQR rule only makes sense for real measurements, not codes or 0/1 flags.
        skip = code or s.nunique() <= 2
        rows.append({"feature": name, "description": desc, "type": "code" if code else "number",
                     "used": name in NUMERIC + CATEGORICAL, "missing": int(s.isna().sum()), "unique": s.nunique(),
                     "min": s.min(), "median": s.median(), "max": s.max(),
                     "iqr_outliers": "" if skip else int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())})
    df = save(rows, "eda_train")
    print("Dropout rate:", y.mean(), "| zero units enrolled:", (X.s1_enrolled == 0).sum())
    lines = ["# Data dictionary", "", "Statistics are computed on the training set only.", "",
             "| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    (ROOT / "docs" / "data_dictionary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def exp0():
    """Leakage / feature-availability check."""
    X, y = load_train()
    sets = {
        "main (end of semester 1)": (NUMERIC, CATEGORICAL),
        "+ finance (date unknown)": (NUMERIC + FINANCE, CATEGORICAL),
        "+ personal and parents": (NUMERIC + PERSONAL_NUM, CATEGORICAL + PERSONAL_CAT),
        "+ semester 2 (LEAKAGE)": (NUMERIC + SEMESTER2, CATEGORICAL),
    }
    save([cv_row(make_pipeline(m, numeric=n, categorical=c), X, y, model=m, features=label)
          for m in ["Logistic Regression", "Random Forest"] for label, (n, c) in sets.items()], "exp0_leakage")


def exp1():
    """Raw versus scaled features. The tree is a control: scaling should not matter to it."""
    X, y = load_train()
    save([cv_row(make_pipeline(m, scaler=s), X, y, model=m, scaling=s or "raw")
          for m in ["KNN", "SVM", "Decision Tree"] for s in [None, "standard", "minmax"]], "exp1_scaling")


def exp2():
    """All features versus SelectKBest (ANOVA F-test) versus PCA; selection is inside the pipeline."""
    X, y = load_train()
    reducers = {"all features": None, "SelectKBest k=5": SelectKBest(f_classif, k=5),
                "SelectKBest k=10": SelectKBest(f_classif, k=10), "SelectKBest k=20": SelectKBest(f_classif, k=20),
                "PCA 80% variance": PCA(0.80, svd_solver="full"), "PCA 95% variance": PCA(0.95, svd_solver="full")}
    rows = []
    for m in ["KNN", "Logistic Regression", "Random Forest"]:
        for label, reducer in reducers.items():
            pipe = make_pipeline(m)
            if reducer is not None:
                pipe = Pipeline([pipe.steps[0], ("reduce", reducer), pipe.steps[1]])
            rows.append(cv_row(pipe, X, y, model=m, reduction=label))
    save(rows, "exp2_features")


def exp3():
    """Hyperparameter tuning, plus underfitting/overfitting curves."""
    X, y = load_train()
    best, summary, trials = {}, [], []
    for name, grid in GRIDS.items():
        gs = GridSearchCV(make_pipeline(name), grid, scoring="roc_auc", cv=cv(), n_jobs=JOBS,
                          return_train_score=True).fit(X, y)
        best[name] = gs.best_params_
        r, i = gs.cv_results_, gs.best_index_
        summary.append({"model": name, "best_params": json.dumps(gs.best_params_),
                        "train_auc": r["mean_train_score"][i], "val_auc": r["mean_test_score"][i],
                        "val_auc_std": r["std_test_score"][i]})
        trials += [{"model": name, "params": json.dumps(p), "train_auc": a, "val_auc": b, "val_auc_std": s}
                   for p, a, b, s in zip(r["params"], r["mean_train_score"], r["mean_test_score"], r["std_test_score"])]
    (RESULTS / "best_params.json").write_text(json.dumps(best, indent=2))
    pd.DataFrame(trials).to_csv(RESULTS / "exp3_all_trials.csv", index=False)
    save(summary, "exp3_best")

    curves = [("KNN", "clf__n_neighbors", [1, 3, 5, 11, 21, 51, 101, 301, 1001], "K (small K = complex model)"),
              ("Decision Tree", "clf__max_depth", [1, 2, 3, 4, 6, 8, 12, 16, 20], "max depth (deep = complex model)")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    rows = []
    for ax, (name, param, values, label) in zip(axes, curves):
        tr, va = validation_curve(make_pipeline(name), X, y, param_name=param, param_range=values,
                                  cv=cv(), scoring="roc_auc", n_jobs=JOBS)
        ax.plot(values, tr.mean(1), "o-", label="training")
        ax.plot(values, va.mean(1), "s-", label="validation")
        if name == "KNN":
            ax.set_xscale("log")
        ax.set(title=name, xlabel=label, ylabel="ROC-AUC")
        ax.grid(alpha=0.3)
        ax.legend()
        rows += [{"model": name, "value": v, "train_auc": a, "val_auc": b} for v, a, b in zip(values, tr.mean(1), va.mean(1))]
    fig.tight_layout()
    fig.savefig(FIGURES / "exp3_under_overfitting.png", dpi=150)
    save(rows, "exp3_curves")


def exp4():
    """Metrics, calibration, and choice of threshold + final model from out-of-fold predictions."""
    X, y = load_train()
    best = json.loads((RESULTS / "best_params.json").read_text())
    grid = np.round(np.arange(0.02, 0.91, 0.01), 2)
    rows = []
    for label, pred in {"Baseline: flag nobody": np.zeros(len(y)), "Baseline: flag everybody": np.ones(len(y)),
                        "Baseline: passed < half of units": (X.s1_approved < 0.5 * X.s1_enrolled).astype(int)}.items():
        rows.append({"model": label, "rule": "fixed", "auc": roc_auc_score(y, pred), **metrics(y, pred, 0.5)})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    chosen = {}
    for name, params in best.items():
        # Out-of-fold: every student is scored by a model that never saw that student.
        p = cross_val_predict(calibrated(make_pipeline(name, params)), X, y, cv=cv(),
                              method="predict_proba", n_jobs=JOBS)[:, 1]
        costs = [metrics(y, p, t)["cost_per_student"] for t in grid]
        t = float(grid[int(np.argmin(costs))])
        chosen[name] = {"threshold": t, "cost": min(costs)}
        extra = {"auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p)}
        rows.append({"model": name, "rule": "0.50", **extra, **metrics(y, p, 0.5)})
        rows.append({"model": name, "rule": "min cost", **extra, **metrics(y, p, t)})
        a1.plot(grid, costs, label=name)
        bins = pd.qcut(p, 10, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": y.to_numpy()}).groupby(bins, observed=True).mean()
        a2.plot(g.p, g.y, "o-", ms=3, label=name)
    a1.set(xlabel="threshold", ylabel=f"cost per student (FN={COST_FN}, FP={COST_FP})", title="Choosing the threshold")
    a2.plot([0, 1], [0, 1], "k--", lw=1)
    a2.set(xlabel="predicted probability", ylabel="observed dropout rate", title="Calibration")
    a1.legend(fontsize=7)
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "exp4_threshold_calibration.png", dpi=150)
    save(rows, "exp4_metrics")
    winner = min(chosen, key=lambda m: chosen[m]["cost"])
    final = {"model": winner, "params": best[winner], "threshold": chosen[winner]["threshold"], "all": chosen}
    (RESULTS / "final_choice.json").write_text(json.dumps(final, indent=2))
    print("\nChosen:", winner, chosen[winner])


def figures():
    """Report figures: logistic regression coefficients (training data) and saved robustness results."""
    X, y = load_train()
    best = json.loads((RESULTS / "best_params.json").read_text())
    pipe = make_pipeline("Logistic Regression", best["Logistic Regression"]).fit(X, y)
    coef = pd.Series(pipe["clf"].coef_[0], index=pipe["prep"].get_feature_names_out())
    num = coef[coef.index.str.startswith("num__")].rename(lambda n: n[5:]).sort_values(key=abs, ascending=False)
    save([{"feature": k, "coefficient": v} for k, v in num.items()], "lr_coefficients")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    top = num.head(10)[::-1]
    ax.barh(top.index, top, color=["#c0504d" if v > 0 else "#4f81bd" for v in top])
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="coefficient per 1 std (positive = higher dropout risk)", title="Logistic Regression, numeric features")
    fig.tight_layout()
    fig.savefig(FIGURES / "lr_coefficients.png", dpi=150)

    r = pd.read_csv(RESULTS / "exp5_robustness.csv")
    r = r[~r.scenario.str.startswith("subgroup")][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    pos = np.arange(len(r))
    ax.barh(pos + 0.2, r.auc, 0.4, label="ROC-AUC")
    ax.barh(pos - 0.2, r.cost_per_student, 0.4, label="cost per student")
    ax.set_yticks(pos, r.scenario)
    ax.set(xlim=(0, 1), title="Damaged copies of the test set")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "exp5_robustness.png", dpi=150)


if __name__ == "__main__":
    {"0": exp0, "1": exp1, "2": exp2, "3": exp3, "4": exp4, "eda": eda, "figures": figures}[sys.argv[1]]()
