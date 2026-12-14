import json
import os
import numpy as np
import pandas as pd
from scipy import stats


def main():
    os.makedirs("outputs", exist_ok=True)

    tickets_df = pd.read_csv("data/clean/tickets.csv")
    closed = tickets_df[tickets_df["resolution_hours"].notna()].copy().reset_index(drop=True)
    vals = closed["resolution_hours"].to_numpy(dtype=float)
    n = len(vals)

    # --- Task 1: Descriptives and Outliers ---
    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    std_sample = float(np.std(vals, ddof=1))
    std_pop = float(np.std(vals, ddof=0))
    skew_val = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1

    desc_rows = [
        {"metric": "n", "value": int(n)},
        {"metric": "mean", "value": round(mean_val, 4)},
        {"metric": "median", "value": round(median_val, 4)},
        {"metric": "std_sample", "value": round(std_sample, 4)},
        {"metric": "std_population", "value": round(std_pop, 4)},
        {"metric": "skew", "value": round(skew_val, 4)},
        {"metric": "q1", "value": round(q1, 4)},
        {"metric": "q3", "value": round(q3, 4)},
    ]
    pd.DataFrame(desc_rows).to_csv("outputs/descriptives.csv", index=False)

    z_scores = np.abs((vals - mean_val) / std_pop)
    outlier_rows = [
        {"method": "iqr", "parameter": 1.0, "count": int(np.sum(vals > q3 + 1.0 * iqr))},
        {"method": "iqr", "parameter": 1.5, "count": int(np.sum(vals > q3 + 1.5 * iqr))},
        {"method": "iqr", "parameter": 3.0, "count": int(np.sum(vals > q3 + 3.0 * iqr))},
        {"method": "z_score", "parameter": 3, "count": int(np.sum(z_scores > 3.0))},
    ]
    pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)

    # --- Task 2: Sampling and Central Limit Theorem ---
    pop_city_shares = closed["city"].value_counts(normalize=True)

    def eval_sample(sample_df, method_name):
        s_mean = float(sample_df["resolution_hours"].mean())
        mean_err = abs(s_mean - mean_val)
        s_shares = sample_df["city"].value_counts(normalize=True).reindex(pop_city_shares.index, fill_value=0.0)
        tvd = 0.5 * float(np.abs(s_shares - pop_city_shares).sum())
        return {
            "method": method_name,
            "n": int(len(sample_df)),
            "mean_error": round(mean_err, 6),
            "city_tvd": round(tvd, 6),
        }

    srs_df = closed.sample(400, random_state=7)
    strat_df = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    conv_df = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = [
        eval_sample(srs_df, "srs"),
        eval_sample(strat_df, "stratified"),
        eval_sample(conv_df, "convenience"),
    ]
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    rng_clt = np.random.default_rng(42)
    sample_means = np.array([rng_clt.choice(vals, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_pop / np.sqrt(50))
    clt_dict = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(skew_val, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_dict, f, indent=2)

    # --- Task 3: Five Hypothesis Tests (alpha = 0.05) ---
    alpha = 0.05
    hyp_rows = []

    # T1: one-sample t-test against H0: mean = 24
    t1_df = n - 1
    t1_stat = float((mean_val - 24.0) / (std_sample / np.sqrt(n)))
    t1_p = float(2.0 * stats.t.sf(np.abs(t1_stat), df=t1_df))
    hyp_rows.append({
        "test_id": "T1",
        "description": "One-sample t-test: mean resolution time = 24 hours",
        "statistic": round(t1_stat, 4),
        "df": int(t1_df),
        "p_value": t1_p,
        "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0",
    })

    # T2: two-sample weekday vs weekend (Welch SE with n1 + n2 - 2 df)
    created_dt = pd.to_datetime(closed["created_at"])
    is_weekend = created_dt.dt.dayofweek >= 5
    wkday = closed.loc[~is_weekend, "resolution_hours"].to_numpy(dtype=float)
    wkend = closed.loc[is_weekend, "resolution_hours"].to_numpy(dtype=float)
    n1, n2 = len(wkday), len(wkend)
    s1_sq = float(np.var(wkday, ddof=1))
    s2_sq = float(np.var(wkend, ddof=1))
    t2_df = n1 + n2 - 2
    t2_stat = float((np.mean(wkday) - np.mean(wkend)) / np.sqrt(s1_sq / n1 + s2_sq / n2))
    t2_p = float(2.0 * stats.t.sf(np.abs(t2_stat), df=t2_df))
    hyp_rows.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution time",
        "statistic": round(t2_stat, 4),
        "df": int(t2_df),
        "p_value": t2_p,
        "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0",
    })

    # T3: paired t-test on agents hours_before - hours_after
    agents_df = pd.read_csv("data/agents.csv")
    diffs = (agents_df["hours_before"] - agents_df["hours_after"]).to_numpy(dtype=float)
    n_agents = len(diffs)
    t3_df = n_agents - 1
    t3_stat = float(np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(n_agents)))
    t3_p = float(2.0 * stats.t.sf(np.abs(t3_stat), df=t3_df))
    hyp_rows.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before vs hours_after",
        "statistic": round(t3_stat, 4),
        "df": int(t3_df),
        "p_value": t3_p,
        "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA across four metro cities
    metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    metro_groups = [closed.loc[closed["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in metros]
    f_stat, t4_p = stats.f_oneway(*metro_groups)
    t4_df = len(metros) - 1  # between-groups df = 3
    hyp_rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA: resolution time across four metro cities",
        "statistic": round(float(f_stat), 4),
        "df": int(t4_df),
        "p_value": float(t4_p),
        "decision": "reject_H0" if float(t4_p) < alpha else "fail_to_reject_H0",
    })

    # T5: chi-square test of independence (four metro cities vs channel)
    metro_closed = closed[closed["city"].isin(metros)]
    ct = pd.crosstab(metro_closed["city"], metro_closed["channel"])
    chi2_stat, t5_p, t5_df, _ = stats.chi2_contingency(ct)
    hyp_rows.append({
        "test_id": "T5",
        "description": "Chi-square test: four metro cities vs ticket channel",
        "statistic": round(float(chi2_stat), 4),
        "df": int(t5_df),
        "p_value": float(t5_p),
        "decision": "reject_H0" if float(t5_p) < alpha else "fail_to_reject_H0",
    })

    pd.DataFrame(hyp_rows).to_csv("outputs/hypothesis_tests.csv", index=False)

    # --- Task 4: Confidence Intervals & Simulated Error Rates ---
    ci_rows = []
    for city in metros:
        c_vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        cn = len(c_vals)
        cmean = float(np.mean(c_vals))
        cs = float(np.std(c_vals, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=cn - 1))
        margin = t_crit * cs / np.sqrt(cn)
        ci_rows.append({
            "city": city,
            "n": int(cn),
            "mean": round(cmean, 4),
            "ci_low": round(cmean - margin, 4),
            "ci_high": round(cmean + margin, 4),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    err_rows = []
    for true_mean, sample_size in scenarios:
        shifted_pop = vals - mean_val + float(true_mean)
        rng_sim = np.random.default_rng(11)
        samples = rng_sim.choice(shifted_pop, size=(2000, sample_size), replace=True)
        s_means = samples.mean(axis=1)
        s_stds = samples.std(axis=1, ddof=1)
        t_stats = np.abs((s_means - 24.0) / (s_stds / np.sqrt(sample_size)))
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rej_rate = float(np.mean(t_stats > t_crit))
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rej_rate, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)

    print("Part C stats complete.")
    print("\nDescriptives:\n", pd.DataFrame(desc_rows).to_string(index=False))
    print("\nOutliers:\n", pd.DataFrame(outlier_rows).to_string(index=False))
    print("\nSampling:\n", pd.DataFrame(sampling_rows).to_string(index=False))
    print("\nCLT:\n", json.dumps(clt_dict, indent=2))
    print("\nHypothesis tests:\n", pd.DataFrame(hyp_rows).to_string(index=False))
    print("\nConfidence intervals:\n", pd.DataFrame(ci_rows).to_string(index=False))
    print("\nError rates:\n", pd.DataFrame(err_rows).to_string(index=False))


if __name__ == "__main__":
    main()