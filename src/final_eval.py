"""FINAL step: train the frozen choice, use the test set, run experiment 5, save the model.

Do not change the model or threshold after looking at these results.
Usage: python -m src.final_eval
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, brier_score_loss, roc_auc_score

from src.config import FEATURES, FIGURES, MODELS, RESULTS, SEED
from src.data import load_split
from src.experiments import metrics, save
from src.models import calibrated, make_pipeline

CONTINUOUS = ["prev_qualification_grade", "admission_grade", "age", "s1_enrolled", "s1_evaluations",
              "s1_approved", "s1_grade", "unemployment", "inflation", "gdp"]


def bootstrap_ci(y, p, t, n=1000):
    """95% intervals from resampling the test students."""
    rng, y, rows = np.random.default_rng(SEED), y.to_numpy(), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        m = metrics(y[i], p[i], t)
        rows.append({"auc": roc_auc_score(y[i], p[i]), **{k: m[k] for k in ("precision", "recall", "f1", "cost_per_student")}})
    return pd.DataFrame(rows).quantile([0.025, 0.975]).T.set_axis(["low", "high"], axis=1).rename_axis("metric").reset_index()


def robustness(model, X, y, t, train_std):
    """Experiment 5: damage COPIES of the test data; model and threshold stay the same."""
    def row(label, X2, y2=y):
        p = model.predict_proba(X2[FEATURES])[:, 1]
        return {"scenario": label, "n": len(y2), "dropout_rate": y2.mean(), "flagged": (p >= t).mean(),
                "auc": roc_auc_score(y2, p), "brier": brier_score_loss(y2, p), **metrics(y2, p, t)}
    rng = np.random.default_rng(SEED)
    rows = [row("clean", X)]
    for rate in (0.1, 0.3, 0.5):
        rows.append(row(f"{rate:.0%} of values missing", X[FEATURES].astype(float).mask(rng.random((len(X), len(FEATURES))) < rate)))
    c = X.astype(float)
    c[["s1_approved", "s1_grade", "s1_evaluations"]] = np.nan
    rows.append(row("semester 1 results all missing", c))
    for s in (0.25, 0.5, 1.0):
        c = X.astype(float)
        c[CONTINUOUS] += rng.normal(size=(len(X), len(CONTINUOUS))) * s * train_std[CONTINUOUS].to_numpy()
        rows.append(row(f"noise = {s} std", c))
    c = X.astype(float)
    c["s1_approved"] = (c["s1_approved"] - 2).clip(lower=0)
    rows.append(row("shift: 2 fewer units passed", c))
    rows.append(row("shift: new unknown course code", X.assign(course=1)))
    for label, mask in {"subgroup: age 25+": X.age >= 25, "subgroup: age < 25": X.age < 25}.items():
        rows.append(row(label, X[mask], y[mask]))
    return rows


def main():
    choice = json.loads((RESULTS / "final_choice.json").read_text())
    best = json.loads((RESULTS / "best_params.json").read_text())
    X_train, X_test, y_train, y_test = load_split()

    rows, fitted, probs = [], {}, {}
    for name in best:
        fitted[name] = calibrated(make_pipeline(name, best[name])).fit(X_train[FEATURES], y_train)
        p = probs[name] = fitted[name].predict_proba(X_test[FEATURES])[:, 1]
        rows.append({"model": name, "auc": roc_auc_score(y_test, p), "brier": brier_score_loss(y_test, p),
                     **metrics(y_test, p, choice["all"][name]["threshold"])})
    for name, flag in {"Baseline: flag everybody": np.ones(len(y_test)), "Baseline: flag nobody": np.zeros(len(y_test))}.items():
        rows.append({"model": name, "auc": 0.5, **metrics(y_test, flag, 0.5)})
    save(rows, "final_test_all_models")

    model, p, t = fitted[choice["model"]], probs[choice["model"]], choice["threshold"]
    save(bootstrap_ci(y_test, p, t), "final_test_ci")
    ConfusionMatrixDisplay.from_predictions(y_test, (p >= t).astype(int), display_labels=["no dropout", "dropout"], cmap="Blues")
    plt.title(f"{choice['model']}, threshold {t}")
    plt.tight_layout()
    plt.savefig(FIGURES / "final_confusion_matrix.png", dpi=150)

    # Error analysis: where does the model fail?
    d = X_test.assign(y=y_test, p=p, flag=p >= t)
    groups = {"gender": d.gender.map({0: "female", 1: "male"}), "age": np.where(d.age >= 25, "25+", "<25"),
              "attendance": d.daytime.map({0: "evening", 1: "daytime"}),
              "units passed": np.select([d.s1_enrolled == 0, d.s1_approved == 0, d.s1_approved < d.s1_enrolled],
                                        ["not enrolled in any", "none", "some"], "all")}
    out = []
    for g, values in groups.items():
        for v, s in d.groupby(values):
            out.append({"group": g, "value": v, "n": len(s), "dropouts": s.y.sum(),
                        "recall": s.flag[s.y == 1].mean(), "false_alarm_rate": s.flag[s.y == 0].mean()})
    save(out, "error_by_group")
    cols = ["p", "age", "course", "scholarship", "s1_enrolled", "s1_evaluations", "s1_approved", "s1_grade"]
    save(d[(d.y == 1) & ~d.flag].sort_values("p")[cols].head(8), "error_worst_missed_dropouts")
    save(d[(d.y == 0) & d.flag].sort_values("p", ascending=False)[cols].head(8), "error_worst_false_alarms")

    save(robustness(model, X_test, y_test, t, X_train.std()), "exp5_robustness")

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": choice["model"], "threshold": t, "features": FEATURES,
                 "defaults": X_train[FEATURES].median().to_dict(),
                 "codes": {c: sorted(X_train[c].unique().tolist()) for c in ("marital_status", "application_mode", "course", "prev_qualification")},
                 "ranges": {c: (float(X_train[c].min()), float(X_train[c].max())) for c in FEATURES}},
                MODELS / "final_model.joblib")


if __name__ == "__main__":
    main()
