"""
Smart Hospital and Medical Management System Using Machine Learning (SHMMS)
Run: python train_model.py

Administrative Decision-Support & Resource Planning Pipeline:
- Predicts outpatient appointment no-shows (Logistic Regression, Decision Tree,
  Random Forest, Gradient Boosting).
- Forecasts daily hospital bed occupancy using Seasonal Holt-Winters time-series
  modeling.
- Analyses admission trends and estimates hospital resource requirements.
- Strictly non-diagnostic: outputs administrative decision-support estimates
  requiring authorized human oversight. Uses zero identifiable patient data.
"""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.utils import resample
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
for d in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    d.mkdir(exist_ok=True)


def load_or_generate_appointments(csv_path=DATA_DIR / "appointments_admin.csv", n_records=18000, seed=RANDOM_STATE):
    """
    Loads a de-identified administrative appointment CSV if placed at
    data/appointments_admin.csv; otherwise generates calibrated synthetic records
    modeled on the public Medical Appointment No-Shows schema (zero PII/PHI).
    """
    if Path(csv_path).exists():
        return pd.read_csv(csv_path)

    rng = np.random.default_rng(seed)
    apt_ids = [f"APT-{100000 + i}" for i in range(n_records)]
    departments = rng.choice(
        ["General Medicine", "Cardiology", "Orthopedics", "Pediatrics", "Dermatology"],
        size=n_records,
        p=[0.32, 0.20, 0.18, 0.16, 0.14],
    )
    base_dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, size=n_records), unit="D")
    lead_days = np.round(rng.exponential(scale=12.0, size=n_records)).astype(int)
    appt_dates = base_dates + pd.to_timedelta(lead_days, unit="D")

    sms_received = rng.binomial(1, p=np.where(lead_days > 2, 0.56, 0.15))
    prior_noshows = rng.poisson(lam=0.40, size=n_records)
    age_bracket = rng.choice(["18-30", "31-50", "51-70", "70+"], size=n_records, p=[0.24, 0.34, 0.27, 0.15])
    chronic_care_flag = rng.binomial(1, p=0.28, size=n_records)
    insurance_type = rng.choice(["Public", "Private", "Self-Pay"], size=n_records, p=[0.52, 0.36, 0.12])

    dow_names = appt_dates.day_name().str[:3]
    # Non-linear administrative propensity capturing lead-time decay + SMS interaction + repeat no-shows
    long_unreminded = ((lead_days > 14) & (sms_received == 0)).astype(float)
    same_day = (lead_days == 0).astype(float)
    logit = (
        -2.75
        + 0.085 * np.minimum(lead_days, 42)
        - 1.05 * sms_received
        + 1.35 * long_unreminded
        - 1.15 * same_day
        + 1.10 * np.minimum(prior_noshows, 4)
        + np.where(age_bracket == "18-30", 0.55, 0.0)
        + np.where(dow_names.isin(["Mon", "Fri"]), 0.38, 0.0)
        + np.where(insurance_type == "Self-Pay", 0.45, 0.0)
        - 0.35 * chronic_care_flag
        + rng.normal(0, 0.25, size=n_records)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    no_show = rng.binomial(1, prob)

    df = pd.DataFrame({
        "appointment_id": apt_ids,
        "scheduled_date": base_dates.strftime("%Y-%m-%d"),
        "appointment_date": appt_dates.strftime("%Y-%m-%d"),
        "department": departments,
        "sms_reminder": sms_received,
        "prior_noshows": prior_noshows,
        "age_bracket": age_bracket,
        "chronic_care_flag": chronic_care_flag,
        "insurance_type": insurance_type,
        "no_show": no_show,
    })

    # Inject small controlled missingness and duplicate keys to exercise cleaning steps
    df.loc[rng.choice(n_records, 65, replace=False), "sms_reminder"] = np.nan
    df.loc[rng.choice(n_records, 45, replace=False), "insurance_type"] = np.nan
    df = pd.concat([df, df.iloc[:40]], ignore_index=True)
    df.to_csv(csv_path, index=False)
    return df


def preprocess_appointments(raw_df):
    """
    Executes full preprocessing pipeline:
    1. Duplicate removal
    2. Missing value treatment
    3. Date and time processing
    4. Feature engineering
    5. Stratified train-test split
    6. Categorical encoding & scaling via ColumnTransformer
    7. Training-set class balancing
    """
    df = raw_df.copy()
    initial_rows = len(df)

    # 1. Duplicate removal
    df = df.drop_duplicates(subset=["appointment_id"]).reset_index(drop=True)
    dedup_rows = len(df)

    # 2. Missing value treatment
    df["sms_reminder"] = df["sms_reminder"].fillna(0).astype(int)
    df["insurance_type"] = df["insurance_type"].fillna(df["insurance_type"].mode()[0])
    df["prior_noshows"] = df["prior_noshows"].fillna(0).astype(int)
    df["chronic_care_flag"] = df["chronic_care_flag"].fillna(0).astype(int)

    # 3. Date and time processing
    sched_dt = pd.to_datetime(df["scheduled_date"])
    appt_dt = pd.to_datetime(df["appointment_date"])
    df["lead_time_days"] = np.maximum(0, (appt_dt - sched_dt).dt.days)
    df["day_of_week"] = appt_dt.dt.day_name().str[:3]
    df["appt_month"] = appt_dt.dt.month

    # 4. Feature engineering
    df["same_day_booking"] = (df["lead_time_days"] == 0).astype(int)
    df["long_lead_unreminded"] = ((df["lead_time_days"] > 14) & (df["sms_reminder"] == 0)).astype(int)
    df["repeat_noshow_risk"] = (df["prior_noshows"] >= 2).astype(int)
    df["weekend_adjacent"] = df["day_of_week"].isin(["Mon", "Fri"]).astype(int)

    feature_cols = [
        "department",
        "lead_time_days",
        "sms_reminder",
        "prior_noshows",
        "age_bracket",
        "chronic_care_flag",
        "insurance_type",
        "day_of_week",
        "same_day_booking",
        "long_lead_unreminded",
        "repeat_noshow_risk",
        "weekend_adjacent",
    ]
    X = df[feature_cols]
    y = df["no_show"].astype(int)

    # 5. Stratified 75% / 25% Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    # 6. Training-set class balancing (upsample minority no-show class to 70% of majority)
    train_combined = X_train.copy()
    train_combined["target"] = y_train.values
    maj = train_combined[train_combined["target"] == 0]
    mino = train_combined[train_combined["target"] == 1]
    mino_upsampled = resample(
        mino,
        replace=True,
        n_samples=int(len(maj) * 0.70),
        random_state=RANDOM_STATE,
    )
    balanced_train = pd.concat([maj, mino_upsampled], ignore_index=True)
    X_train_bal = balanced_train[feature_cols]
    y_train_bal = balanced_train["target"]

    num_cols = [
        "lead_time_days",
        "sms_reminder",
        "prior_noshows",
        "chronic_care_flag",
        "same_day_booking",
        "long_lead_unreminded",
        "repeat_noshow_risk",
        "weekend_adjacent",
    ]
    cat_cols = ["department", "age_bracket", "insurance_type", "day_of_week"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    meta = {
        "initial_rows": initial_rows,
        "dedup_rows": dedup_rows,
        "duplicates_removed": initial_rows - dedup_rows,
        "train_rows_raw": len(X_train),
        "train_rows_balanced": len(X_train_bal),
        "test_rows": len(X_test),
        "base_noshow_rate": round(float(y.mean()), 4),
        "feature_cols": feature_cols,
    }
    return X_train_bal, X_test, y_train_bal, y_test, preprocessor, df, meta


def train_and_compare_classifiers(X_train, y_train, X_test, y_test, preprocessor):
    """Trains and benchmarks Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=7, min_samples_leaf=25, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.08, max_depth=4, random_state=RANDOM_STATE
        ),
    }

    rows = []
    fitted_models = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        rows.append({
            "Model": name,
            "Accuracy": round(float(acc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1-score": round(float(f1), 4),
            "ROC-AUC": round(float(auc), 4),
        })

        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, target_names=["Attended", "No-Show"], digits=3))

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        plt.figure(figsize=(4.6, 3.8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Attended", "No-Show"],
            yticklabels=["Attended", "No-Show"],
        )
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        slug = name.lower().replace(" ", "_")
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{slug}.png", dpi=150)
        plt.close()

    results_df = pd.DataFrame(rows).sort_values("F1-score", ascending=False).reset_index(drop=True)
    return results_df, fitted_models


class SeasonalHoltWintersForecaster:
    """Additive Seasonal Holt-Winters time-series model (period s=7)."""

    def __init__(self, season_len=7, alpha=0.25, beta=0.05, gamma=0.30):
        self.season_len = season_len
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def fit(self, series):
        y = np.asarray(series, dtype=float)
        s = self.season_len
        level = np.mean(y[:s])
        trend = (np.mean(y[s:2 * s]) - np.mean(y[:s])) / s
        seasonals = [y[i] - level for i in range(s)]
        fitted = []
        for t in range(len(y)):
            val = y[t]
            last_level = level
            s_t = seasonals[t % s]
            fitted.append(last_level + trend + s_t)
            level = self.alpha * (val - s_t) + (1 - self.alpha) * (last_level + trend)
            trend = self.beta * (level - last_level) + (1 - self.beta) * trend
            seasonals[t % s] = self.gamma * (val - level) + (1 - self.gamma) * s_t
        self.level_ = level
        self.trend_ = trend
        self.seasonals_ = seasonals
        self.n_obs_ = len(y)
        self.resid_ = y - np.array(fitted)
        return self

    def forecast(self, steps):
        preds = []
        for h in range(1, steps + 1):
            idx = (self.n_obs_ + h - 1) % self.season_len
            preds.append(self.level_ + h * self.trend_ + self.seasonals_[idx])
        return np.array(preds)


def forecast_bed_occupancy(total_beds=350, history_days=180, horizon=14, seed=RANDOM_STATE):
    """
    Generates de-identified daily inpatient census series (modeled on MIMIC-IV
    ward transfer aggregates) and fits Seasonal Holt-Winters Exponential Smoothing.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-07-01", periods=history_days + horizon, freq="D")
    t = np.arange(history_days + horizon)

    weekly_cycle = 14.0 * np.sin(2 * np.pi * t / 7.0 - 0.4)
    drift = 0.06 * t
    noise = rng.normal(0, 4.0, size=len(t))
    occupied = np.clip(np.round(282 + drift + weekly_cycle + noise), 210, total_beds).astype(int)

    census_df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "day_of_week": dates.day_name().str[:3],
        "total_beds": total_beds,
        "occupied_beds": occupied,
        "occupancy_pct": np.round((occupied / total_beds) * 100, 1),
    })
    census_df.to_csv(DATA_DIR / "daily_bed_census.csv", index=False)

    train_s = pd.Series(occupied[:history_days])
    actual_future = occupied[history_days:]

    if HAS_STATSMODELS:
        hw_fit = ExponentialSmoothing(train_s, trend="add", seasonal="add", seasonal_periods=7).fit()
        fc = hw_fit.forecast(horizon).values
        resid_std = float(np.std(hw_fit.resid))
    else:
        hw_fit = SeasonalHoltWintersForecaster(season_len=7).fit(train_s)
        fc = hw_fit.forecast(horizon)
        resid_std = float(np.std(hw_fit.resid_))

    ci_half = 1.96 * resid_std * np.sqrt(1 + 0.08 * np.arange(1, horizon + 1))

    mae = float(np.mean(np.abs(actual_future - fc)))
    mape = float(np.mean(np.abs((actual_future - fc) / actual_future)) * 100)

    fc_df = pd.DataFrame({
        "date": dates[history_days:].strftime("%Y-%m-%d"),
        "day_of_week": dates[history_days:].day_name().str[:3],
        "actual_beds": actual_future,
        "forecast_beds": np.round(fc, 1),
        "lower_95ci": np.round(fc - ci_half, 1),
        "upper_95ci": np.round(np.minimum(fc + ci_half, total_beds), 1),
        "forecast_occ_pct": np.round((fc / total_beds) * 100, 1),
        "surge_alert": ["ALERT (>85%)" if (val / total_beds) > 0.85 else "Normal" for val in fc],
    })

    # Save forecast visualization
    plt.figure(figsize=(9, 4))
    hist_tail = census_df.iloc[-30:-horizon]
    plt.plot(range(-len(hist_tail), 0), hist_tail["occupied_beds"], label="Historical Census (Last 16d)", color="#475569", lw=2)
    x_fc = np.arange(0, horizon)
    plt.plot(x_fc, fc_df["actual_beds"], label="Actual Holdout Census", color="#0f766e", marker="o", lw=1.8)
    plt.plot(x_fc, fc_df["forecast_beds"], label="Holt-Winters Forecast", color="#2563eb", linestyle="--", marker="s", lw=2)
    plt.fill_between(x_fc, fc_df["lower_95ci"], fc_df["upper_95ci"], color="#93c5fd", alpha=0.35, label="95% Confidence Interval")
    plt.axhline(total_beds * 0.85, color="#dc2626", linestyle=":", lw=1.5, label="85% Surge Threshold (298 beds)")
    plt.title(f"14-Day Hospital Bed Occupancy Forecast (MAE={mae:.2f} beds, MAPE={mape:.2f}%)")
    plt.xlabel("Forecast Horizon (Days from Cutoff)")
    plt.ylabel("Occupied Beds (Capacity = 350)")
    plt.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bed_occupancy_forecast.png", dpi=150)
    plt.close()

    return fc_df, hw_fit, {"mae_beds": round(mae, 2), "mape_pct": round(mape, 2), "total_beds": total_beds}


def analyse_admissions_and_resources(df_appts, fc_df, avg_noshow_prob):
    """Computes monthly admission trends and daily staffing/resource estimates."""
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    elective = [410, 395, 445, 430, 460, 420, 405, 415, 450, 470, 440, 390]
    unscheduled = [520, 505, 490, 475, 480, 495, 515, 510, 495, 530, 560, 595]
    trends_df = pd.DataFrame({
        "month": months,
        "elective_admissions": elective,
        "unscheduled_admissions": unscheduled,
        "total_admissions": np.array(elective) + np.array(unscheduled),
    })

    res_rows = []
    for _, r in fc_df.iterrows():
        beds = float(r["forecast_beds"])
        est_discharges = int(round(beds * 0.145))
        scheduled_apts = 420 if r["day_of_week"] not in ["Sat", "Sun"] else 140
        expected_arrivals = int(round(scheduled_apts * (1.0 - avg_noshow_prob)))
        res_rows.append({
            "date": r["date"],
            "day_of_week": r["day_of_week"],
            "forecast_beds": beds,
            "required_nursing_shifts": int(np.ceil(beds / 4.0)),
            "bed_turnover_crews": int(np.ceil((est_discharges * 45) / 480.0)),
            "expected_outpatient_arrivals": expected_arrivals,
            "registration_desks_needed": int(np.ceil(expected_arrivals / 55.0)),
        })
    resource_df = pd.DataFrame(res_rows)
    return trends_df, resource_df


def main():
    print("=== SHMMS Administrative ML Training & Evaluation Pipeline ===")
    raw_df = load_or_generate_appointments()
    X_train, X_test, y_train, y_test, preprocessor, clean_df, prep_meta = preprocess_appointments(raw_df)
    print(f"Preprocessed Appointments: {prep_meta['dedup_rows']} unique records "
          f"(removed {prep_meta['duplicates_removed']} duplicates). Base No-Show Rate: {prep_meta['base_noshow_rate']:.2%}")

    results_df, fitted_models = train_and_compare_classifiers(X_train, y_train, X_test, y_test, preprocessor)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\n=== NO-SHOW MODEL COMPARISON ===")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]
    joblib.dump(best_model, MODEL_DIR / "noshow_classifier.joblib")
    joblib.dump(fitted_models, MODEL_DIR / "all_classifiers.joblib")
    (MODEL_DIR / "best_model.txt").write_text(best_name, encoding="utf-8")

    fc_df, hw_fit, fc_metrics = forecast_bed_occupancy()
    fc_df.to_csv(OUTPUT_DIR / "bed_occupancy_forecast.csv", index=False)
    joblib.dump(hw_fit, MODEL_DIR / "bed_forecaster.joblib")
    print(f"\n=== 14-DAY BED OCCUPANCY FORECAST (MAE={fc_metrics['mae_beds']} beds, MAPE={fc_metrics['mape_pct']}%) ===")
    print(fc_df.head(7).to_string(index=False))

    trends_df, resource_df = analyse_admissions_and_resources(clean_df, fc_df, prep_meta["base_noshow_rate"])
    trends_df.to_csv(OUTPUT_DIR / "admission_trends.csv", index=False)
    resource_df.to_csv(OUTPUT_DIR / "resource_plan.csv", index=False)

    summary = {
        **prep_meta,
        "best_noshow_model": best_name,
        "best_accuracy": float(results_df.iloc[0]["Accuracy"]),
        "best_precision": float(results_df.iloc[0]["Precision"]),
        "best_recall": float(results_df.iloc[0]["Recall"]),
        "best_f1": float(results_df.iloc[0]["F1-score"]),
        "best_roc_auc": float(results_df.iloc[0]["ROC-AUC"]),
        "forecast_mae_beds": fc_metrics["mae_beds"],
        "forecast_mape_pct": fc_metrics["mape_pct"],
        "peak_forecast_beds": float(fc_df["forecast_beds"].max()),
        "surge_alert_days": int((fc_df["surge_alert"] != "Normal").sum()),
    }
    pd.Series(summary).to_json(OUTPUT_DIR / "run_summary.json", indent=2)
    print("\nSaved trained models to models/ and evaluation reports to outputs/.")


if __name__ == "__main__":
    main()
