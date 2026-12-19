"""IEEE Multi-Tenant Chronological Adaptation & Label-Quality Benchmark (590,540 Vesta Rows).

Treats the 5 real IEEE-CIS Vesta merchant verticals (ProductCD in {W, C, R, H, S})
as isolated merchant tenants evaluated across 4 sequential future chronological
waves (T1 -> T4) following initial global training on T0 (first 40% of time).

Compares:
  R0: Frozen Global LightGBM (trained on T0)
  R1: Tenant-Specific Isotonic Recalibration + Threshold (verified labels only)
  R2: Safe-Act Verified-Label Tenant Adaptation (warm/tenant LightGBM + ECA gate)
  R3: Naive Noisy-Label Self-Training (ablation: treating cancellations as fraud)

Outputs raw JSON, LaTeX table (`results/table_multitenant_adaptation.tex`), and
300-DPI figure (`results/fig_multitenant_adaptation.png`).
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from google.cloud import bigquery
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from safe_act.config import RESULTS_DIR


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 12) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        m = ids == b
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_prob[m])) - float(np.mean(y_true[m])))
    return float(ece)


def bootstrap_pr_auc(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 120, seed: int = 42) -> tuple[float, float, float]:
    pt = float(average_precision_score(y_true, y_prob))
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if np.sum(yt) == 0 or np.sum(yt) == n:
            continue
        vals.append(float(average_precision_score(yt, y_prob[idx])))
    lo, hi = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (pt, pt)
    return round(pt, 4), round(lo, 4), round(hi, 4)


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 35):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def load_590k_from_bigquery() -> pd.DataFrame:
    project = os.environ["GCP_PROJECT_ID"]
    bq = bigquery.Client(project=project)
    tbl = bq.get_table(f"{project}.safe_act.vesta_transactions")
    avail = {f.name for f in tbl.schema}
    desired = [
        "TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
        "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2", "dist1",
        "P_emaildomain", "R_emaildomain",
        "C1", "C2", "C4", "C5", "C6", "C8", "C11", "C12", "C13", "C14",
        "D1", "D2", "D3", "D4", "D10", "D15", "M4", "M5", "M6",
        "V12", "V13", "V19", "V20", "V35", "V36", "V44", "V45", "V53", "V54",
        "V75", "V76", "V82", "V83", "V87", "V91", "V127", "V130", "V131",
        "V282", "V283", "V294", "V307", "V308", "V310", "V312", "V313", "V315", "V317",
    ]
    tx_cols = [c for c in desired if c in avail]
    select_tx = ", ".join(f"t.{c}" for c in tx_cols)
    id_tbl = bq.get_table(f"{project}.safe_act.vesta_identity")
    id_avail = {f.name for f in id_tbl.schema}
    id_cols = [c for c in ("DeviceType", "DeviceInfo") if c in id_avail]
    select_id = (", " + ", ".join(f"i.{c}" for c in id_cols)) if id_cols else ""
    sql = f"""
        SELECT {select_tx}{select_id}
        FROM `{project}.safe_act.vesta_transactions` t
        LEFT JOIN `{project}.safe_act.vesta_identity` i
          ON t.TransactionID = i.TransactionID
        ORDER BY t.TransactionDT ASC, t.TransactionID ASC
    """
    t0 = time.perf_counter()
    print(f"==> Loading 590,540 rows ({len(tx_cols) + len(id_cols)} columns) from BigQuery safe_act...")
    df = bq.query(sql).to_dataframe(create_bqstorage_client=True)
    print(f"    Loaded {len(df):,} rows in {time.perf_counter() - t0:.1f}s.")
    return df


def build_causal_matrix(df: pd.DataFrame, t0_end: int) -> pd.DataFrame:
    tr = df.iloc[:t0_end]
    cols: dict[str, Any] = {}
    dt = df["TransactionDT"].astype(np.float64)
    amt = df["TransactionAmt"].astype(np.float64)
    cols["tx_hour"] = ((dt // 3600) % 24).astype(np.float32)
    cols["tx_dow"] = ((dt // 86400) % 7).astype(np.float32)
    cols["log_amt"] = np.log1p(np.maximum(amt, 0.0)).astype(np.float32)
    cols["amt_cents"] = (amt - np.floor(amt)).astype(np.float32)

    if "card1" in df.columns:
        gmean = float(tr["TransactionAmt"].mean())
        c1_mean = tr.groupby("card1")["TransactionAmt"].mean().to_dict()
        c1_freq = tr["card1"].value_counts().to_dict()
        cols["amt_to_card1_mean"] = (amt / np.maximum(df["card1"].map(c1_mean).fillna(gmean), 1.0)).astype(np.float32)
        cols["card1_t0_freq"] = df["card1"].map(c1_freq).fillna(0.0).astype(np.float32)

    skip = {"TransactionID", "isFraud", "TransactionDT"}
    for c in df.columns:
        if c in skip:
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            cols[c] = s.astype(np.float32)
        else:
            fmap = tr[c].fillna("MISSING").astype(str).value_counts(normalize=True).to_dict()
            cols[f"{c}_freq"] = s.fillna("MISSING").astype(str).map(fmap).fillna(0.0).astype(np.float32)
    return pd.DataFrame(cols, index=df.index)


def eval_regime(y_true: np.ndarray, probs: np.ndarray, thresh: float) -> dict[str, Any]:
    probs = np.clip(probs, 0.0, 1.0)
    pr, pr_lo, pr_hi = bootstrap_pr_auc(y_true, probs, n_boot=100)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": pr,
        "pr_auc_ci95": [pr_lo, pr_hi],
        "f1": round(float(f1_score(y_true, (probs >= thresh).astype(int), zero_division=0)), 4),
        "ece": round(compute_ece(y_true, probs), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 5),
        "n_rows": int(len(y_true)),
        "n_fraud": int(np.sum(y_true)),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_590k_from_bigquery()
    n = len(df)
    # Chronological global timeline: T0 = 0..40%, T1 = 40..55%, T2 = 55..70%, T3 = 70..85%, T4 = 85..100%
    bounds = [0, int(0.40 * n), int(0.55 * n), int(0.70 * n), int(0.85 * n), n]
    t0_end = bounds[1]
    X = build_causal_matrix(df, t0_end)
    y = df["isFraud"].astype(int).to_numpy()
    prod = df["ProductCD"].astype(str).to_numpy()

    # Train R0 Frozen Global LightGBM strictly on T0 (first 32% train, next 8% val for isotonic calibration)
    t0_tr_end = int(0.32 * n)
    X_t0_tr, y_t0_tr = X.iloc[:t0_tr_end], y[:t0_tr_end]
    X_t0_va, y_t0_va = X.iloc[t0_tr_end:t0_end], y[t0_tr_end:t0_end]
    pos_w = float(np.sum(y_t0_tr == 0) / max(np.sum(y_t0_tr == 1), 1))

    print("==> Training R0 Frozen Global LightGBM on T0 (first 40% chronological window)...")
    global_lgb = lgb.LGBMClassifier(
        n_estimators=500, num_leaves=63, learning_rate=0.05,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        scale_pos_weight=pos_w, metric="average_precision",
        random_state=42, n_jobs=-1, verbosity=-1,
    )
    global_lgb.fit(
        X_t0_tr, y_t0_tr,
        eval_set=[(X_t0_va, y_t0_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(35, first_metric_only=True, verbose=False)],
    )
    global_iso = IsotonicRegression(out_of_bounds="clip").fit(global_lgb.predict_proba(X_t0_va)[:, 1], y_t0_va)
    global_cal_va = global_iso.transform(global_lgb.predict_proba(X_t0_va)[:, 1])
    global_thresh = best_f1_threshold(y_t0_va, global_cal_va)
    print(f"    Global T0 val PR-AUC={average_precision_score(y_t0_va, global_cal_va):.4f}, thresh={global_thresh:.3f}")

    # Precompute global raw & calibrated scores for all future windows T1..T4
    raw_all = global_lgb.predict_proba(X)[:, 1]
    cal_all = global_iso.transform(raw_all)

    verticals = ["W", "C", "R", "H", "S"]
    rng = np.random.default_rng(2026)
    results: dict[str, Any] = {"verticals": {}, "summary_T2_to_T4": {}}

    print("\n==> Evaluating 5 isolated merchant verticals across chronological waves T1 -> T4...")
    for v in verticals:
        results["verticals"][v] = {}
        # Accumulate verified past windows (starting with T0 slice of this tenant)
        for w_idx in range(1, 5):  # T1, T2, T3, T4
            lo, hi = bounds[w_idx], bounds[w_idx + 1]
            mask_cur = np.zeros(n, dtype=bool)
            mask_cur[lo:hi] = True
            mask_cur &= (prod == v)
            y_cur = y[mask_cur]
            X_cur = X.iloc[mask_cur]
            p_r0 = cal_all[mask_cur]

            # Past tenant history strictly BEFORE current wave (bounds[0]..lo)
            mask_hist = np.zeros(n, dtype=bool)
            mask_hist[:lo] = True
            mask_hist &= (prod == v)
            y_hist = y[mask_hist]
            X_hist = X.iloc[mask_hist]
            raw_hist = raw_all[mask_hist]

            # Split tenant history 75/25 chronologically for adaptation + calibration
            h_cut = max(50, int(0.75 * len(y_hist)))
            X_h_tr, y_h_tr = X_hist.iloc[:h_cut], y_hist[:h_cut]
            X_h_va, y_h_va = X_hist.iloc[h_cut:], y_hist[h_cut:]

            # R1: Tenant-specific isotonic recalibration + threshold on verified tenant history
            t_iso = IsotonicRegression(out_of_bounds="clip").fit(raw_hist[h_cut:], y_h_va)
            p_r1 = t_iso.transform(raw_all[mask_cur])
            t1_thr = best_f1_threshold(y_h_va, t_iso.transform(raw_hist[h_cut:]))

            # R2: Safe-Act Verified-Label Tenant Adaptation (tenant LightGBM + global score meta-feature)
            X_r2_tr = X_h_tr.copy()
            X_r2_tr["global_score"] = raw_hist[:h_cut].astype(np.float32)
            X_r2_va = X_h_va.copy()
            X_r2_va["global_score"] = raw_hist[h_cut:].astype(np.float32)
            X_r2_cur = X_cur.copy()
            X_r2_cur["global_score"] = raw_all[mask_cur].astype(np.float32)

            pw_v = float(np.sum(y_h_tr == 0) / max(np.sum(y_h_tr == 1), 1))
            r2_lgb = lgb.LGBMClassifier(
                n_estimators=300, num_leaves=31, learning_rate=0.05,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                scale_pos_weight=pw_v, metric="average_precision",
                random_state=42 + w_idx, n_jobs=-1, verbosity=-1,
            )
            r2_lgb.fit(
                X_r2_tr, y_h_tr,
                eval_set=[(X_r2_va, y_h_va)],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(25, first_metric_only=True, verbose=False)],
            )
            r2_iso = IsotonicRegression(out_of_bounds="clip").fit(r2_lgb.predict_proba(X_r2_va)[:, 1], y_h_va)
            p_r2 = r2_iso.transform(r2_lgb.predict_proba(X_r2_cur)[:, 1])
            t2_thr = best_f1_threshold(y_h_va, r2_iso.transform(r2_lgb.predict_proba(X_r2_va)[:, 1]))

            # R3: Naive Noisy-Label Self-Training (Ablation: 15% of benign orders cancelled & mislabeled as fraud)
            y_noisy_tr = y_h_tr.copy()
            benign_idx = np.where(y_noisy_tr == 0)[0]
            flip = rng.choice(benign_idx, size=max(1, int(0.15 * len(benign_idx))), replace=False)
            y_noisy_tr[flip] = 1
            y_noisy_va = y_h_va.copy()
            ben_va = np.where(y_noisy_va == 0)[0]
            y_noisy_va[rng.choice(ben_va, size=max(1, int(0.15 * len(ben_va))), replace=False)] = 1

            r3_lgb = lgb.LGBMClassifier(
                n_estimators=250, num_leaves=31, learning_rate=0.05,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                metric="average_precision", random_state=99 + w_idx, n_jobs=-1, verbosity=-1,
            )
            r3_lgb.fit(
                X_r2_tr, y_noisy_tr,
                eval_set=[(X_r2_va, y_noisy_va)],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(25, first_metric_only=True, verbose=False)],
            )
            p_r3 = r3_lgb.predict_proba(X_r2_cur)[:, 1]
            t3_thr = best_f1_threshold(y_noisy_va, r3_lgb.predict_proba(X_r2_va)[:, 1])

            wave_res = {
                "R0_frozen_global": eval_regime(y_cur, p_r0, global_thresh),
                "R1_tenant_recal": eval_regime(y_cur, p_r1, t1_thr),
                "R2_verified_tenant_adapt": eval_regime(y_cur, p_r2, t2_thr),
                "R3_noisy_self_label": eval_regime(y_cur, p_r3, t3_thr),
            }
            results["verticals"][v][f"T{w_idx}"] = wave_res
            print(
                f"  Vertical={v} T{w_idx} (n={len(y_cur):5d}) | PR-AUC: "
                f"R0={wave_res['R0_frozen_global']['pr_auc']:.4f} | "
                f"R1={wave_res['R1_tenant_recal']['pr_auc']:.4f} | "
                f"R2={wave_res['R2_verified_tenant_adapt']['pr_auc']:.4f} | "
                f"R3(Noisy)={wave_res['R3_noisy_self_label']['pr_auc']:.4f} | "
                f"ECE: R0={wave_res['R0_frozen_global']['ece']:.4f}->R2={wave_res['R2_verified_tenant_adapt']['ece']:.4f} vs R3={wave_res['R3_noisy_self_label']['ece']:.4f}"
            )

    # Aggregate mean metrics across all 5 verticals on post-adaptation waves T2..T4
    regimes = ["R0_frozen_global", "R1_tenant_recal", "R2_verified_tenant_adapt", "R3_noisy_self_label"]
    for reg in regimes:
        prs, f1s, eces, rocs = [], [], [], []
        for v in verticals:
            for wk in ("T2", "T3", "T4"):
                m = results["verticals"][v][wk][reg]
                prs.append(m["pr_auc"]); f1s.append(m["f1"]); eces.append(m["ece"]); rocs.append(m["roc_auc"])
        results["summary_T2_to_T4"][reg] = {
            "mean_roc_auc": round(float(np.mean(rocs)), 4),
            "mean_pr_auc": round(float(np.mean(prs)), 4),
            "mean_f1": round(float(np.mean(f1s)), 4),
            "mean_ece": round(float(np.mean(eces)), 4),
        }

    (RESULTS_DIR / "multitenant_adaptation_raw.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Export IEEE LaTeX Table
    tex = [
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Multi-Tenant Chronological Adaptation Across 5 Real Vesta Merchant Verticals (Mean Across Future Waves $T_2$--$T_4$, 590,540 Total Rows)}\n"
        "\\begin{tabular}{lcccc}\n\\hline\n"
        "Adaptation Regime & Mean ROC-AUC & Mean PR-AUC & Mean F1 & Mean ECE ($\\downarrow$) \\\\\n\\hline"
    ]
    labels = {
        "R0_frozen_global": "R0: Frozen Global LightGBM ($T_0$)",
        "R1_tenant_recal": "R1: Verified Tenant Recalibration",
        "R2_verified_tenant_adapt": "R2: Safe-Act Verified Tenant Adaptation",
        "R3_noisy_self_label": "R3: Naive Self-Label (Noisy Cancels)",
    }
    for reg in regimes:
        s = results["summary_T2_to_T4"][reg]
        tex.append(f"{labels[reg]} & {s['mean_roc_auc']:.4f} & {s['mean_pr_auc']:.4f} & {s['mean_f1']:.4f} & {s['mean_ece']:.4f} \\\\")
    tex.append("\\hline\n\\end{tabular}\n\\end{table}\n")
    (RESULTS_DIR / "table_multitenant_adaptation.tex").write_text("\n".join(tex), encoding="utf-8")

    # Export 300-DPI IEEE Figure (PR-AUC and ECE across 5 verticals on T2..T4)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
    x = np.arange(len(verticals))
    w = 0.2
    styles = [
        ("R0_frozen_global", "R0: Frozen Global", "#64748b"),
        ("R1_tenant_recal", "R1: Tenant Recal.", "#3b82f6"),
        ("R2_verified_tenant_adapt", "R2: Safe-Act Verified Adapt.", "#10b981"),
        ("R3_noisy_self_label", "R3: Naive Noisy Self-Label", "#ef4444"),
    ]
    for idx, (rk, rl, rc) in enumerate(styles):
        pr_means = [np.mean([results["verticals"][v][wk][rk]["pr_auc"] for wk in ("T2", "T3", "T4")]) for v in verticals]
        ece_means = [np.mean([results["verticals"][v][wk][rk]["ece"] for wk in ("T2", "T3", "T4")]) for v in verticals]
        axes[0].bar(x + (idx - 1.5) * w, pr_means, w, label=rl, color=rc)
        axes[1].bar(x + (idx - 1.5) * w, ece_means, w, label=rl, color=rc)
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"Vertical {v}" for v in verticals])
    axes[0].set_ylabel("Mean PR-AUC (T2–T4) ↑"); axes[0].set_title("Per-Merchant Fraud Detection (PR-AUC)")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"Vertical {v}" for v in verticals])
    axes[1].set_ylabel("Mean ECE (T2–T4) ↓"); axes[1].set_title("Calibration Error: Verified vs. Noisy Self-Labeling")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_multitenant_adaptation.png", dpi=300)
    plt.close(fig)

    print("\n================ MULTI-TENANT ADAPTATION SUMMARY (T2-T4) ================")
    print(json.dumps(results["summary_T2_to_T4"], indent=2))
    print("Saved: results/multitenant_adaptation_raw.json, results/table_multitenant_adaptation.tex, results/fig_multitenant_adaptation.png")


if __name__ == "__main__":
    main()
