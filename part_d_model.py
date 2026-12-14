import json
import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main():
    os.makedirs("outputs", exist_ok=True)

    # Read outputs/subscriber_features.csv in exact file order (do not sort or shuffle)
    df = pd.read_csv("outputs/subscriber_features.csv")

    # Fill empty ticket counts with 0 before anything else
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    numeric_candidates = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]
    categorical_candidates = ["line", "contract"]
    candidates = numeric_candidates + categorical_candidates

    y = df["churned"].astype(int)
    X = pd.get_dummies(df[candidates], columns=categorical_candidates, drop_first=True).astype(float)

    # Stratified 80/20 split with random_state=42
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Task 1: Split and Baseline ---
    lazy_pred = np.zeros(len(y_test), dtype=int)
    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": round(float(recall_score(y_test, lazy_pred, zero_division=0)), 4),
    }

    # --- Task 2: Hunt for Leakage ---
    scan_rows = []
    for col in numeric_candidates:
        vals = df[col].copy()
        if col == "avg_resolution_hours":
            vals = vals.fillna(vals.median())
        auc_raw = float(roc_auc_score(y, vals))
        auc_dir_free = max(auc_raw, 1.0 - auc_raw)
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(auc_dir_free, 4),
            "flagged": bool(auc_dir_free >= 0.90),
        })

    # Two leakage candidates: retention_offer_declined and cancellation_reason ("is not empty" -> 0/1)
    ret_vals = df["retention_offer_declined"].fillna(0).astype(float)
    auc_ret = float(roc_auc_score(y, ret_vals))
    auc_ret_df = max(auc_ret, 1.0 - auc_ret)
    scan_rows.append({
        "feature": "retention_offer_declined",
        "single_feature_auc": round(auc_ret_df, 4),
        "flagged": bool(auc_ret_df >= 0.90),
    })

    cancel_indicator = (
        df["cancellation_reason"].notna() & (df["cancellation_reason"].astype(str).str.strip() != "")
    ).astype(float)
    auc_can = float(roc_auc_score(y, cancel_indicator))
    auc_can_df = max(auc_can, 1.0 - auc_can)
    scan_rows.append({
        "feature": "cancellation_reason",
        "single_feature_auc": round(auc_can_df, 4),
        "flagged": bool(auc_can_df >= 0.90),
    })

    leakage_scan_df = pd.DataFrame(scan_rows)
    leakage_scan_df.to_csv("outputs/leakage_scan.csv", index=False)

    # Compare clean LR vs LR with leaks
    pipe_clean = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=42, max_iter=1000),
    )
    pipe_clean.fit(X_train, y_train)
    clean_probs = pipe_clean.predict_proba(X_test)[:, 1]
    clean_coefs = np.abs(pipe_clean.named_steps["logisticregression"].coef_[0])
    clean_largest = float(np.max(clean_coefs))
    clean_other_med = float(np.median(np.delete(clean_coefs, np.argmax(clean_coefs))))

    df_leaks = df[candidates].copy()
    df_leaks["retention_offer_declined"] = ret_vals
    df_leaks["cancellation_reason_present"] = cancel_indicator
    X_leaks = pd.get_dummies(df_leaks, columns=categorical_candidates, drop_first=True).astype(float)
    X_train_l, X_test_l, _, _ = train_test_split(
        X_leaks, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe_leaks = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=42, max_iter=1000),
    )
    pipe_leaks.fit(X_train_l, y_train)
    leaks_probs = pipe_leaks.predict_proba(X_test_l)[:, 1]
    leaks_coefs = np.abs(pipe_leaks.named_steps["logisticregression"].coef_[0])
    leaks_largest = float(np.max(leaks_coefs))
    leaks_other_med = float(np.median(np.delete(leaks_coefs, np.argmax(leaks_coefs))))

    leakage_comp_df = pd.DataFrame([
        {
            "variant": "clean",
            "test_auc": round(float(roc_auc_score(y_test, clean_probs)), 4),
            "largest_abs_coefficient": round(clean_largest, 4),
            "median_abs_other_coefficients": round(clean_other_med, 4),
        },
        {
            "variant": "with_leaks",
            "test_auc": round(float(roc_auc_score(y_test, leaks_probs)), 4),
            "largest_abs_coefficient": round(leaks_largest, 4),
            "median_abs_other_coefficients": round(leaks_other_med, 4),
        },
    ])
    leakage_comp_df.to_csv("outputs/leakage_model_comparison.csv", index=False)

    # --- Task 3: Compare 16 Models with 5-Fold Stratified CV ---
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = [
        ("lr", LogisticRegression(random_state=42, max_iter=1000)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]

    model_rows = []
    for name, est in models:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        acc_mean = float(np.mean(res["test_accuracy"]))
        tr_acc_mean = float(np.mean(res["train_accuracy"]))
        fit_sec_mean = float(np.mean(res["fit_time"]))

        model_rows.append({
            "model": name,
            "cv_f1_mean": round(f1_mean, 4),
            "cv_f1_std": round(f1_std, 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
            "cv_accuracy_mean": round(acc_mean, 4),
            "train_accuracy_mean": round(tr_acc_mean, 4),
            "fit_seconds_mean": round(fit_sec_mean, 6),
        })

    model_comp_df = pd.DataFrame(model_rows)
    model_comp_df.to_csv("outputs/model_comparison.csv", index=False)

    # --- Task 4: Handle Class Imbalance Three Ways ---
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_scaled = scaler.transform(imputer.transform(X_test))

    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

    split_baseline["smote_train_rows"] = int(len(X_train_smote))
    split_baseline["smote_train_churners"] = int(np.sum(y_train_smote))
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    imbalance_variants = [
        ("none", LogisticRegression(random_state=42, max_iter=1000), X_train_scaled, y_train),
        ("class_weight_balanced", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000), X_train_scaled, y_train),
        ("smote", LogisticRegression(random_state=42, max_iter=1000), X_train_smote, y_train_smote),
    ]

    imb_rows = []
    for strat_name, clf, X_tr, y_tr in imbalance_variants:
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_test_scaled)[:, 1]
        preds = (probs >= 0.5).astype(int)
        imb_rows.append({
            "strategy": strat_name,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })

    imb_df = pd.DataFrame(imb_rows)
    imb_df.to_csv("outputs/imbalance_comparison.csv", index=False)

    # --- Task 5: Choose Outreach Threshold by Money ---
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    y_test_arr = y_test.to_numpy(dtype=int)
    thresh_rows = []
    for t in thresholds:
        preds = (clean_probs >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_test_arr == 1)))
        fp = int(np.sum((preds == 1) & (y_test_arr == 0)))
        fn = int(np.sum((preds == 0) & (y_test_arr == 1)))
        prec = float(precision_score(y_test_arr, preds, zero_division=0))
        rec = float(recall_score(y_test_arr, preds, zero_division=0))
        f1_val = float(f1_score(y_test_arr, preds, zero_division=0))
        net_val = float(tp * 0.35 * 4800.0 - (tp + fp) * 500.0)
        thresh_rows.append({
            "threshold": t,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1_val, 4),
            "net_value_inr": round(net_val, 2),
        })

    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv("outputs/threshold_table.csv", index=False)

    best_net_idx = int(thresh_df["net_value_inr"].idxmax())
    chosen_t = float(thresh_df.loc[best_net_idx, "threshold"])
    chosen_net = float(thresh_df.loc[best_net_idx, "net_value_inr"])

    # F1 maximum; on a tie take the lower threshold
    max_f1 = float(thresh_df["f1"].max())
    f1_opt_row = thresh_df[np.isclose(thresh_df["f1"], max_f1, atol=1e-9)].iloc[0]
    f1_opt_t = float(f1_opt_row["threshold"])
    net_at_f1_opt = float(f1_opt_row["net_value_inr"])

    chosen_dict = {
        "threshold": chosen_t,
        "net_value_inr": chosen_net,
        "f1_optimal_threshold": f1_opt_t,
        "net_value_at_f1_optimal_inr": net_at_f1_opt,
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_dict, f, indent=2)

    # --- Task 6: Read Model Coefficients and Score All Subscribers Out-of-Fold ---
    coef_vals = pipe_clean.named_steps["logisticregression"].coef_[0]
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": [round(float(c), 4) for c in coef_vals],
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    oof_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(random_state=42, max_iter=1000),
    )
    oof_probs_raw = cross_val_predict(oof_pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs_rounded = np.round(oof_probs_raw, 4)

    def assign_band(p):
        if p >= chosen_t:
            return "High"
        if p >= (chosen_t / 2.0):
            return "Medium"
        return "Low"

    bands = [assign_band(p) for p in oof_probs_rounded]
    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_probs_rounded,
        "risk_band": bands,
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    scores_eval = scores_df.copy()
    scores_eval["churned"] = y.to_numpy(dtype=int)
    rows_per_band = {}
    churn_rate_per_band = {}
    for band_name in ["High", "Medium", "Low"]:
        sub_b = scores_eval[scores_eval["risk_band"] == band_name]
        rows_per_band[band_name] = int(len(sub_b))
        churn_rate_per_band[band_name] = round(float(sub_b["churned"].mean()), 4) if len(sub_b) > 0 else 0.0

    scores_summary = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof_probs_rounded)), 4),
        "threshold": chosen_t,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(scores_summary, f, indent=2)

    print("Part D complete.")
    print("\nSplit & Baseline:\n", json.dumps(split_baseline, indent=2))
    print("\nLeakage Scan:\n", leakage_scan_df.to_string(index=False))
    print("\nLeakage Model Comparison:\n", leakage_comp_df.to_string(index=False))
    print("\nModel Comparison:\n", model_comp_df.to_string(index=False))
    print("\nImbalance Comparison:\n", imb_df.to_string(index=False))
    print("\nThreshold Table:\n", thresh_df.to_string(index=False))
    print("\nChosen Threshold:\n", json.dumps(chosen_dict, indent=2))
    print("\nLR Coefficients:\n", coef_df.to_string(index=False))
    print("\nChurn Scores Summary:\n", json.dumps(scores_summary, indent=2))


if __name__ == "__main__":
    main()