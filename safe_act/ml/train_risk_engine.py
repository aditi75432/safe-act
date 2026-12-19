"""Chronological 590,540-row ML Risk Engine training, calibration, and benchmark.

Feature overview & use cases:
- Loads the full real-world IEEE-CIS Fraud Detection (Vesta Corporation) corpus
  from Snappy Parquet (590,540 ledger transactions joined with 144,233 device
  identity records on TransactionID).
- Enforces a strictly chronological 60% Train / 20% Validation / 20% Future Test
  split ordered by (TransactionDT, TransactionID) so zero future card/device
  patterns leak into model training or probability calibration.
- Engineers strictly causal features (temporal cycles, log amount, training-only
  card1 mean/frequency encodings, email match, and dual-zone availability).
- Benchmarks four models (Logistic Regression, Random Forest, XGBoost, LightGBM),
  fits Isotonic Regression probability calibration strictly on Validation, and
  reports ROC-AUC, PR-AUC, Recall@1%FPR, F1, Brier Score, Expected Calibration
  Error (ECE), and dollar-weighted fraud prevention on all 118,108 unseen future
  transactions.
- Exports:
  1. artifacts/lgbm_risk_model.joblib       (calibrated primary risk scorer)
  2. artifacts/ml_benchmark_results.json    (IEEE Table I + Dashboard metrics)
  3. artifacts/future_test_cases.json       (120 real unseen dual-zone cases with
                                             SHA-256 ledger & device digests)
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from safe_act.config import ARTIFACTS_DIR, get_logger, get_settings, log_event

logger = get_logger("safe_act.ml.train_risk_engine")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float:
    """Return maximum achievable recall where false positive rate <= max_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = np.where(fpr <= max_fpr)[0]
    return float(tpr[idx[-1]]) if len(idx) > 0 else 0.0


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find threshold maximizing F1 on Validation set."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 35):
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_t = float(score), float(t)
    return best_t


def evaluate_predictions(
    y_true: np.ndarray,
    amt: np.ndarray,
    raw_prob: np.ndarray,
    cal_prob: np.ndarray,
    opt_thresh: float,
    escalate_thresh: float,
) -> dict[str, Any]:
    """Compute full classification, calibration, and dollar-weighted utility metrics."""
    y_pred_opt = (cal_prob >= opt_thresh).astype(int)
    y_pred_esc = (cal_prob >= escalate_thresh).astype(int)

    total_fraud_usd = float(np.sum(amt[y_true == 1]))
    total_legit_usd = float(np.sum(amt[y_true == 0]))
    prevented_usd_opt = float(np.sum(amt[(y_true == 1) & (y_pred_opt == 1)]))
    disrupted_legit_usd_opt = float(np.sum(amt[(y_true == 0) & (y_pred_opt == 1)]))
    escalated_fraud_usd = float(np.sum(amt[(y_true == 1) & (y_pred_esc == 1)]))
    escalated_rate_pct = float(100.0 * np.mean(y_pred_esc))

    return {
        "roc_auc": round(float(roc_auc_score(y_true, cal_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, cal_prob)), 5),
        "recall_at_1pct_fpr": round(recall_at_fpr(y_true, cal_prob, 0.01), 5),
        "recall_at_5pct_fpr": round(recall_at_fpr(y_true, cal_prob, 0.05), 5),
        "f1_at_val_opt_thresh": round(float(f1_score(y_true, y_pred_opt, zero_division=0)), 5),
        "val_opt_threshold": round(opt_thresh, 4),
        "brier_raw": round(float(brier_score_loss(y_true, np.clip(raw_prob, 0.0, 1.0))), 5),
        "brier_calibrated": round(float(brier_score_loss(y_true, np.clip(cal_prob, 0.0, 1.0))), 5),
        "ece_raw": round(compute_ece(y_true, np.clip(raw_prob, 0.0, 1.0)), 5),
        "ece_calibrated": round(compute_ece(y_true, np.clip(cal_prob, 0.0, 1.0)), 5),
        "total_fraud_usd": round(total_fraud_usd, 2),
        "prevented_fraud_usd_opt": round(prevented_usd_opt, 2),
        "prevented_fraud_usd_pct": round(100.0 * prevented_usd_opt / max(total_fraud_usd, 1.0), 2),
        "disrupted_legit_usd_opt": round(disrupted_legit_usd_opt, 2),
        "disrupted_legit_usd_pct": round(100.0 * disrupted_legit_usd_opt / max(total_legit_usd, 1.0), 3),
        "agent_escalated_tx_pct": round(escalated_rate_pct, 3),
        "agent_escalated_fraud_usd_pct": round(100.0 * escalated_fraud_usd / max(total_fraud_usd, 1.0), 2),
    }


def sha256_record(obj: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a telemetry evidence dictionary."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_vesta_corpus(tx_path: str, id_path: str) -> pd.DataFrame:
    """Load and join all 590,540 Vesta transactions with 144,233 identity rows via DuckDB."""
    t0 = time.perf_counter()
    con = duckdb.connect()

    # Inspect schema dynamically so column naming differences never raise KeyError.
    tx_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{tx_path}')").fetchall()]
    id_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{id_path}')").fetchall()]

    # Select high-signal ledger & device features (keeps RAM <1.5 GB and training ~2 min).
    core_tx = [
        c for c in tx_cols
        if c in {"TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
                 "addr1", "addr2", "dist1", "dist2", "P_emaildomain", "R_emaildomain"}
        or c.startswith(("card", "C", "D", "M"))
    ]
    # Add representative Vesta engineered V-features spanning all correlation blocks.
    v_cols = [c for c in tx_cols if c.startswith("V")][:80]
    selected_tx = core_tx + [c for c in v_cols if c not in core_tx]
    selected_id = [c for c in id_cols if c != "TransactionID"]

    tx_select = ", ".join(f't."{c}"' for c in selected_tx)
    id_select = ", ".join(f'i."{c}"' for c in selected_id)

    query = f"""
        SELECT
            {tx_select},
            {id_select},
            CASE WHEN i."TransactionID" IS NOT NULL THEN 1 ELSE 0 END AS has_device_zone
        FROM read_parquet('{tx_path}') t
        LEFT JOIN read_parquet('{id_path}') i
          ON t."TransactionID" = i."TransactionID"
        ORDER BY t."TransactionDT" ASC, t."TransactionID" ASC
    """
    df = con.execute(query).df()
    log_event(
        logger,
        "vesta_corpus_loaded",
        rows=len(df),
        cols=len(df.columns),
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    return df


def build_causal_features(
    df: pd.DataFrame, train_end: int
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Build strictly leak-free features using statistics fitted ONLY on rows[:train_end]."""
    cols_dict: dict[str, Any] = {}
    train_slice = df.iloc[:train_end]

    dt = df["TransactionDT"].astype(np.float64)
    amt = df["TransactionAmt"].astype(np.float64)
    cols_dict["tx_hour"] = ((dt // 3600) % 24).astype(np.float32)
    cols_dict["tx_dow"] = ((dt // 86400) % 7).astype(np.float32)
    cols_dict["log_amt"] = np.log1p(np.maximum(amt, 0.0)).astype(np.float32)
    cols_dict["amt_cents"] = (amt - np.floor(amt)).astype(np.float32)
    cols_dict["has_device_zone"] = df["has_device_zone"].astype(np.float32)

    p_mail = df["P_emaildomain"].fillna("MISSING").astype(str)
    r_mail = df["R_emaildomain"].fillna("MISSING").astype(str)
    cols_dict["email_domain_match"] = ((p_mail == r_mail) & (p_mail != "MISSING")).astype(np.float32)

    global_amt_mean = float(train_slice["TransactionAmt"].mean())
    card1_mean = train_slice.groupby("card1")["TransactionAmt"].mean().to_dict()
    card1_freq = train_slice["card1"].value_counts().to_dict()

    c1_mapped_mean = df["card1"].map(card1_mean).fillna(global_amt_mean).astype(np.float64)
    cols_dict["amt_to_card1_mean"] = (amt / np.maximum(c1_mapped_mean, 1.0)).astype(np.float32)
    cols_dict["card1_train_freq"] = df["card1"].map(card1_freq).fillna(0.0).astype(np.float32)

    skip_cols = {"TransactionID", "isFraud", "TransactionDT", "has_device_zone"}
    cat_encoders: dict[str, dict[str, float]] = {}

    for col in df.columns:
        if col in skip_cols:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            cols_dict[col] = series.astype(np.float32)
        else:
            tr_vals = train_slice[col].fillna("MISSING").astype(str)
            freq_map = (tr_vals.value_counts(normalize=True)).to_dict()
            cat_encoders[col] = {str(k): float(v) for k, v in freq_map.items()}
            cols_dict[f"{col}_freq"] = series.fillna("MISSING").astype(str).map(freq_map).fillna(0.0).astype(np.float32)

    feat = pd.DataFrame(cols_dict, index=df.index)

    feature_names = list(feat.columns)
    artifacts_meta = {
        "global_amt_mean": global_amt_mean,
        "card1_mean": {str(k): float(v) for k, v in list(card1_mean.items())[:50000]},
        "card1_freq": {str(k): int(v) for k, v in list(card1_freq.items())[:50000]},
        "cat_encoders": cat_encoders,
    }
    return feat, feature_names, artifacts_meta


def curate_future_test_cases(
    df_test: pd.DataFrame, cal_probs: np.ndarray, n_fraud: int = 60, n_benign: int = 60
) -> list[dict[str, Any]]:
    """Export 120 real unseen future-test dual-zone transactions for live demos & IEEE evals."""
    test_view = df_test.copy()
    test_view["ml_risk_score"] = cal_probs

    # Prioritize dual-zone records so both `ledger` and `device` zones carry authentic Vesta signals.
    dual = test_view[test_view["has_device_zone"] == 1].copy()
    fraud_pool = dual[dual["isFraud"] == 1].sort_values("ml_risk_score", ascending=False)
    benign_pool = dual[dual["isFraud"] == 0].sort_values("ml_risk_score", ascending=False)

    # Take top high-risk frauds + mid-band ambiguous frauds, and high-value benign cases (hard negatives).
    selected_fraud = pd.concat([fraud_pool.head(n_fraud // 2), fraud_pool.iloc[len(fraud_pool)//3 : len(fraud_pool)//3 + (n_fraud - n_fraud // 2)]])
    selected_benign = pd.concat([benign_pool.head(n_benign // 2), benign_pool.tail(n_benign - n_benign // 2)])
    selected = pd.concat([selected_fraud, selected_benign]).drop_duplicates(subset=["TransactionID"])

    cases: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        tx_id = int(row["TransactionID"])
        ledger_payload = {
            "transaction_id": tx_id,
            "transaction_dt": int(row["TransactionDT"]),
            "amount_usd": round(float(row["TransactionAmt"]), 2),
            "product_cd": str(row.get("ProductCD", "W")),
            "card1": None if pd.isna(row.get("card1")) else int(row["card1"]),
            "card4": str(row.get("card4", "unknown")),
            "card6": str(row.get("card6", "unknown")),
            "addr1": None if pd.isna(row.get("addr1")) else float(row["addr1"]),
            "p_emaildomain": str(row.get("P_emaildomain", "unknown")),
            "r_emaildomain": str(row.get("R_emaildomain", "unknown")),
            "c1_velocity": None if pd.isna(row.get("C1")) else float(row["C1"]),
            "d1_days_since_card": None if pd.isna(row.get("D1")) else float(row["D1"]),
            "ml_risk_score": round(float(row["ml_risk_score"]), 4),
        }
        device_payload = {
            "transaction_id": tx_id,
            "has_device_zone": int(row["has_device_zone"]),
            "device_type": str(row.get("DeviceType", "unknown")),
            "device_info": str(row.get("DeviceInfo", "unknown")),
            "id_01": None if pd.isna(row.get("id_01")) else float(row["id_01"]),
            "id_02": None if pd.isna(row.get("id_02")) else float(row["id_02"]),
            "id_30_os": str(row.get("id_30", "unknown")),
            "id_31_browser": str(row.get("id_31", "unknown")),
            "id_38_match": str(row.get("id_38", "unknown")),
        }
        cases.append({
            "transaction_id": tx_id,
            "is_fraud_gt": int(row["isFraud"]),
            "ml_risk_score": round(float(row["ml_risk_score"]), 4),
            "amount_usd": round(float(row["TransactionAmt"]), 2),
            "ledger_evidence": ledger_payload,
            "ledger_digest": sha256_record(ledger_payload),
            "device_evidence": device_payload,
            "device_digest": sha256_record(device_payload),
        })
    return cases


def main() -> None:
    """Execute full 590,540-row training, Isotonic calibration, and Future-Test evaluation."""
    settings = get_settings()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    df = load_vesta_corpus(settings.vesta_tx_parquet, settings.vesta_id_parquet)
    n_total = len(df)
    train_end = int(0.60 * n_total)
    val_end = int(0.80 * n_total)

    X_all, feature_names, feat_meta = build_causal_features(df, train_end)
    y_all = df["isFraud"].to_numpy(dtype=np.int32)
    amt_all = df["TransactionAmt"].to_numpy(dtype=np.float64)

    X_train, y_train = X_all.iloc[:train_end], y_all[:train_end]
    X_val, y_val, amt_val = X_all.iloc[train_end:val_end], y_all[train_end:val_end], amt_all[train_end:val_end]
    X_test, y_test, amt_test = X_all.iloc[val_end:], y_all[val_end:], amt_all[val_end:]

    pos_weight = float(np.sum(y_train == 0) / max(np.sum(y_train == 1), 1))
    log_event(
        logger,
        "chronological_split_locked",
        train_rows=len(X_train),
        val_rows=len(X_val),
        test_rows=len(X_test),
        num_features=len(feature_names),
        scale_pos_weight=round(pos_weight, 2),
    )

    benchmark: dict[str, Any] = {
        "dataset": "IEEE-CIS Fraud Detection (Vesta Corporation)",
        "total_rows": n_total,
        "num_features": len(feature_names),
        "split": {
            "train_rows": len(X_train),
            "train_fraud": int(np.sum(y_train)),
            "val_rows": len(X_val),
            "val_fraud": int(np.sum(y_val)),
            "future_test_rows": len(X_test),
            "future_test_fraud": int(np.sum(y_test)),
        },
        "models": {},
    }

    # --- Model 1: Logistic Regression (Linear Baseline) ---
    t0 = time.perf_counter()
    lr = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=150, C=0.5, class_weight="balanced")),
    ])
    lr.fit(X_train, y_train)
    lr_val_raw = lr.predict_proba(X_val)[:, 1]
    lr_test_raw = lr.predict_proba(X_test)[:, 1]
    lr_iso = IsotonicRegression(out_of_bounds="clip").fit(lr_val_raw, y_val)
    lr_val_cal, lr_test_cal = lr_iso.predict(lr_val_raw), lr_iso.predict(lr_test_raw)
    lr_t = find_optimal_f1_threshold(y_val, lr_val_cal)
    benchmark["models"]["logistic_regression"] = {
        "train_time_s": round(time.perf_counter() - t0, 2),
        "val": evaluate_predictions(y_val, amt_val, lr_val_raw, lr_val_cal, lr_t, settings.ml_escalate_threshold),
        "future_test": evaluate_predictions(y_test, amt_test, lr_test_raw, lr_test_cal, lr_t, settings.ml_escalate_threshold),
    }
    log_event(logger, "model_done", model="logistic_regression", **benchmark["models"]["logistic_regression"]["future_test"])

    # --- Model 2: Random Forest (Bagged Tree Baseline) ---
    t0 = time.perf_counter()
    rf_imp = SimpleImputer(strategy="median")
    X_tr_imp = rf_imp.fit_transform(X_train)
    X_va_imp = rf_imp.transform(X_val)
    X_te_imp = rf_imp.transform(X_test)
    rf = RandomForestClassifier(
        n_estimators=120, max_depth=14, min_samples_leaf=20,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42,
    )
    rf.fit(X_tr_imp, y_train)
    rf_val_raw = rf.predict_proba(X_va_imp)[:, 1]
    rf_test_raw = rf.predict_proba(X_te_imp)[:, 1]
    rf_iso = IsotonicRegression(out_of_bounds="clip").fit(rf_val_raw, y_val)
    rf_val_cal, rf_test_cal = rf_iso.predict(rf_val_raw), rf_iso.predict(rf_test_raw)
    rf_t = find_optimal_f1_threshold(y_val, rf_val_cal)
    benchmark["models"]["random_forest"] = {
        "train_time_s": round(time.perf_counter() - t0, 2),
        "val": evaluate_predictions(y_val, amt_val, rf_val_raw, rf_val_cal, rf_t, settings.ml_escalate_threshold),
        "future_test": evaluate_predictions(y_test, amt_test, rf_test_raw, rf_test_cal, rf_t, settings.ml_escalate_threshold),
    }
    del X_tr_imp, X_va_imp, X_te_imp
    log_event(logger, "model_done", model="random_forest", **benchmark["models"]["random_forest"]["future_test"])

    # --- Model 3: XGBoost (Hist Gradient Boosting + Isotonic Calibration) ---
    t0 = time.perf_counter()
    xgb_clf = xgb.XGBClassifier(
        n_estimators=500, max_depth=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.75, scale_pos_weight=pos_weight,
        tree_method="hist", eval_metric="aucpr", early_stopping_rounds=30,
        n_jobs=-1, random_state=42,
    )
    xgb_clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_val_raw = xgb_clf.predict_proba(X_val)[:, 1]
    xgb_test_raw = xgb_clf.predict_proba(X_test)[:, 1]
    xgb_iso = IsotonicRegression(out_of_bounds="clip").fit(xgb_val_raw, y_val)
    xgb_val_cal, xgb_test_cal = xgb_iso.predict(xgb_val_raw), xgb_iso.predict(xgb_test_raw)
    xgb_t = find_optimal_f1_threshold(y_val, xgb_val_cal)
    benchmark["models"]["xgboost_calibrated"] = {
        "train_time_s": round(time.perf_counter() - t0, 2),
        "best_iteration": int(xgb_clf.best_iteration),
        "val": evaluate_predictions(y_val, amt_val, xgb_val_raw, xgb_val_cal, xgb_t, settings.ml_escalate_threshold),
        "future_test": evaluate_predictions(y_test, amt_test, xgb_test_raw, xgb_test_cal, xgb_t, settings.ml_escalate_threshold),
    }
    log_event(logger, "model_done", model="xgboost_calibrated", **benchmark["models"]["xgboost_calibrated"]["future_test"])

    # --- Model 4: Primary Calibrated LightGBM ---
    t0 = time.perf_counter()
    lgbm = lgb.LGBMClassifier(
        n_estimators=700, num_leaves=63, learning_rate=0.05,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        scale_pos_weight=pos_weight, metric="average_precision",
        random_state=42, n_jobs=-1, verbosity=-1,
    )
    lgbm.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(45, first_metric_only=True, verbose=False)],
    )
    lgb_val_raw = lgbm.predict_proba(X_val)[:, 1]
    lgb_test_raw = lgbm.predict_proba(X_test)[:, 1]
    lgb_iso = IsotonicRegression(out_of_bounds="clip").fit(lgb_val_raw, y_val)
    lgb_val_cal, lgb_test_cal = lgb_iso.predict(lgb_val_raw), lgb_iso.predict(lgb_test_raw)
    lgb_t = find_optimal_f1_threshold(y_val, lgb_val_cal)
    benchmark["models"]["lightgbm_calibrated"] = {
        "train_time_s": round(time.perf_counter() - t0, 2),
        "best_iteration": int(lgbm.best_iteration_),
        "val": evaluate_predictions(y_val, amt_val, lgb_val_raw, lgb_val_cal, lgb_t, settings.ml_escalate_threshold),
        "future_test": evaluate_predictions(y_test, amt_test, lgb_test_raw, lgb_test_cal, lgb_t, settings.ml_escalate_threshold),
    }
    log_event(logger, "model_done", model="lightgbm_calibrated", **benchmark["models"]["lightgbm_calibrated"]["future_test"])

    # --- Save Calibrated Primary Model, Benchmark JSON, & Curated Future-Test Cases ---
    model_path = ARTIFACTS_DIR / "lgbm_risk_model.joblib"
    joblib.dump(
        {"model": lgbm, "calibrator": lgb_iso, "features": feature_names, "meta": feat_meta, "opt_threshold": lgb_t},
        model_path,
        compress=3,
    )

    metrics_path = ARTIFACTS_DIR / "ml_benchmark_results.json"
    metrics_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")

    from sklearn.metrics import precision_recall_curve

    def _downsample(x: np.ndarray, y: np.ndarray, k: int = 120) -> dict[str, list[float]]:
        idx = np.linspace(0, len(x) - 1, min(k, len(x))).astype(int)
        return {"x": [round(float(v), 5) for v in x[idx]], "y": [round(float(v), 5) for v in y[idx]]}

    def _cal_curve(yt: np.ndarray, yp: np.ndarray, n_bins: int = 12) -> dict[str, list[float]]:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        b_ids = np.digitize(yp, bins[1:-1], right=True)
        cx, cy = [], []
        for b in range(n_bins):
            m = b_ids == b
            if np.sum(m) >= 20:
                cx.append(round(float(np.mean(yp[m])), 5))
                cy.append(round(float(np.mean(yt[m])), 5))
        return {"pred": cx, "obs": cy}

    curves = {}
    for m_name, raw_p, cal_p in [
        ("logistic_regression", lr_test_raw, lr_test_cal),
        ("random_forest", rf_test_raw, rf_test_cal),
        ("xgboost_calibrated", xgb_test_raw, xgb_test_cal),
        ("lightgbm_calibrated", lgb_test_raw, lgb_test_cal),
    ]:
        fpr, tpr, _ = roc_curve(y_test, cal_p)
        prec, rec, _ = precision_recall_curve(y_test, cal_p)
        curves[m_name] = {
            "roc": _downsample(fpr, tpr),
            "pr": _downsample(rec, prec),
            "cal_raw": _cal_curve(y_test, np.clip(raw_p, 0.0, 1.0)),
            "cal_iso": _cal_curve(y_test, np.clip(cal_p, 0.0, 1.0)),
        }
    (ARTIFACTS_DIR / "ml_curves.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")

    # Select highest validation PR-AUC model for future_test_cases risk scores
    best_probs = lgb_test_cal if benchmark["models"]["lightgbm_calibrated"]["val"]["pr_auc"] >= benchmark["models"]["xgboost_calibrated"]["val"]["pr_auc"] else xgb_test_cal
    cases = curate_future_test_cases(df.iloc[val_end:], best_probs, n_fraud=60, n_benign=60)
    cases_path = ARTIFACTS_DIR / "future_test_cases.json"
    cases_path.write_text(json.dumps(cases, indent=2), encoding="utf-8")

    # Print crisp IEEE Table I preview
    print("\n================ IEEE TABLE I: 118,108 UNSEEN FUTURE TRANSACTIONS ================")
    rows = []
    for name, m in benchmark["models"].items():
        ft = m["future_test"]
        rows.append({
            "Model": name,
            "ROC-AUC": ft["roc_auc"],
            "PR-AUC": ft["pr_auc"],
            "Rec@1%FPR": ft["recall_at_1pct_fpr"],
            "F1": ft["f1_at_val_opt_thresh"],
            "ECE Raw->Cal": f"{ft['ece_raw']:.4f}->{ft['ece_calibrated']:.4f}",
            "Fraud $ Saved%": ft["prevented_fraud_usd_pct"],
            "Legit $ Disr%": ft["disrupted_legit_usd_pct"],
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nSaved: {model_path.name}, {metrics_path.name}, {cases_path.name} ({len(cases)} unseen dual-zone cases)")
    print(f"Total pipeline time: {round(time.perf_counter() - t_start, 1)}s")


if __name__ == "__main__":
    main()
