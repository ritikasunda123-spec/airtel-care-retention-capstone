"""Churn model, leakage check, model comparison, imbalance, threshold and scores."""
import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d",
           "autopay", "tickets_90d", "avg_resolution_hours",
           "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
LEAK_COLS = ["retention_offer_declined", "cancellation_reason"]
CONTACT_COST = 500
RETAIN_VALUE = 0.35 * 4800


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def lr_model(**kwargs):
    return LogisticRegression(random_state=SEED, max_iter=1000, **kwargs)


def score_at_threshold(y_true, probs, threshold):
    pred = (probs >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    net = tp * RETAIN_VALUE - (tp + fp) * CONTACT_COST
    return {"threshold": round(threshold, 2), "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1, "net_value_inr": net}


def main():
    df = pd.read_csv("outputs/subscriber_features.csv")
    for col in ("tickets_90d", "high_priority_tickets"):
        df[col] = df[col].fillna(0)
    candidates = NUMERIC + ["line", "contract"]
    X = pd.get_dummies(df[candidates], columns=["line", "contract"], drop_first=True).astype(float)
    y = df["churned"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    baseline = {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(accuracy_score(y_test, np.zeros(len(y_test), dtype=int))),
        "lazy_recall": float(recall_score(y_test, np.zeros(len(y_test), dtype=int))),
    }

    leak_features = {}
    for col in LEAK_COLS:
        if col == "cancellation_reason":
            leak_features[col] = (df[col].fillna("").astype(str).str.strip() != "").astype(float)
        else:
            leak_features[col] = df[col].astype(float)
    scan_rows = []
    for col in NUMERIC + LEAK_COLS:
        values = leak_features[col] if col in LEAK_COLS else df[col].fillna(df[col].median())
        auc = roc_auc_score(y, values.astype(float))
        auc = max(auc, 1 - auc)
        scan_rows.append({"feature": col, "single_feature_auc": auc,
                          "flagged": bool(auc >= 0.90)})
    pd.DataFrame(scan_rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
        "outputs/leakage_scan.csv", index=False)

    X_clean_train = X_train.copy()
    X_clean_test = X_test.copy()
    X_leak_train = X_train.copy()
    X_leak_test = X_test.copy()
    for col in LEAK_COLS:
        X_leak_train[col] = leak_features[col].loc[X_train.index]
        X_leak_test[col] = leak_features[col].loc[X_test.index]
    leak_comparison = []
    for variant, xtr, xte in (("clean", X_clean_train, X_clean_test),
                              ("with_leaks", X_leak_train, X_leak_test)):
        model = pipeline(lr_model()).fit(xtr, y_train)
        coefs = np.abs(model.named_steps["logisticregression"].coef_[0])
        order = np.argsort(coefs)[::-1]
        leak_comparison.append({
            "variant": variant,
            "test_auc": roc_auc_score(y_test, model.predict_proba(xte)[:, 1]),
            "largest_abs_coefficient": float(coefs[order[0]]),
            "median_abs_other_coefficients": float(np.median(coefs[order[1:]])),
        })
    pd.DataFrame(leak_comparison, columns=["variant", "test_auc",
                                          "largest_abs_coefficient",
                                          "median_abs_other_coefficients"]).to_csv(
        "outputs/leakage_model_comparison.csv", index=False)

    models = {
        "lr": lr_model(),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED),
    }
    comp_rows = []
    for name, clf in models.items():
        res = cross_validate(pipeline(clf), X_train, y_train, cv=cv,
                             scoring=("f1", "roc_auc", "accuracy"),
                             return_train_score=True)
        f1_mean, f1_std = res["test_f1"].mean(), res["test_f1"].std(ddof=1)
        auc_mean, auc_std = res["test_roc_auc"].mean(), res["test_roc_auc"].std(ddof=1)
        comp_rows.append({
            "model": name,
            "cv_f1_mean": f1_mean, "cv_f1_std": f1_std,
            "cv_auc_mean": auc_mean, "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std, "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": res["test_accuracy"].mean(),
            "train_accuracy_mean": res["train_accuracy"].mean(),
            "fit_seconds_mean": res["fit_time"].mean(),
        })
    pd.DataFrame(comp_rows).to_csv("outputs/model_comparison.csv", index=False)

    preproc = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train, y_train)
    Xtr_scaled = preproc.transform(X_train)
    Xte_scaled = preproc.transform(X_test)
    lr_none = lr_model().fit(Xtr_scaled, y_train)
    lr_balanced = lr_model(class_weight="balanced").fit(Xtr_scaled, y_train)
    X_smote, y_smote = SMOTE(random_state=SEED).fit_resample(Xtr_scaled, y_train)
    lr_smote = lr_model().fit(X_smote, y_smote)
    baseline["smote_train_rows"] = len(y_smote)
    baseline["smote_train_churners"] = int(y_smote.sum())
    imb_rows = []
    for strategy, model in (("none", lr_none), ("class_weight_balanced", lr_balanced), ("smote", lr_smote)):
        pred = model.predict(Xte_scaled)
        probs = model.predict_proba(Xte_scaled)[:, 1]
        imb_rows.append({
            "strategy": strategy,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, probs),
        })
    pd.DataFrame(imb_rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).to_csv(
        "outputs/imbalance_comparison.csv", index=False)
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)

    plain = pipeline(lr_model()).fit(X_train, y_train)
    test_probs = plain.predict_proba(X_test)[:, 1]
    table = [score_at_threshold(y_test.to_numpy(), test_probs, t)
             for t in np.round(np.arange(0.10, 0.71, 0.05), 2)]
    pd.DataFrame(table, columns=["threshold", "tp", "fp", "fn", "precision",
                                 "recall", "f1", "net_value_inr"]).to_csv(
        "outputs/threshold_table.csv", index=False)
    best_net = max(table, key=lambda r: r["net_value_inr"])
    f1_best = max(table, key=lambda r: (round(r["f1"], 12), -r["threshold"]))
    chosen = {
        "threshold": best_net["threshold"],
        "net_value_inr": best_net["net_value_inr"],
        "f1_optimal_threshold": f1_best["threshold"],
        "net_value_at_f1_optimal_inr": f1_best["net_value_inr"],
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": plain.named_steps["logisticregression"].coef_[0],
    }).to_csv("outputs/lr_coefficients.csv", index=False)

    oof_probs = cross_val_predict(pipeline(lr_model()), X, y, cv=cv,
                                  method="predict_proba")[:, 1]
    oof_probs = np.round(oof_probs, 4)
    T = chosen["threshold"]
    bands = np.where(oof_probs >= T, "High",
                     np.where(oof_probs >= T / 2, "Medium", "Low"))
    pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_probs,
        "risk_band": bands,
    }).to_csv("outputs/churn_scores.csv", index=False)
    summary = {
        "oof_roc_auc": roc_auc_score(y, oof_probs),
        "threshold": T,
        "rows_per_band": {b: int((bands == b).sum()) for b in ("High", "Medium", "Low")},
        "churn_rate_per_band": {b: float(y.to_numpy()[bands == b].mean()) for b in ("High", "Medium", "Low")},
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(baseline, indent=2))
    print(json.dumps(chosen, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
