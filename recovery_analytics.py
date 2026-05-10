"""
Recovery & readiness analytics.

Implements:
  - HRV trend with rolling baseline and z-score status
  - Composite readiness score (HRV + sleep + resting HR)
  - Sleep quality metrics
  - Sleep → next-day performance correlation
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

# ── HRV ──────────────────────────────────────────────────────────────────────

def hrv_trend(hrv_df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Add rolling baseline, ±1 SD band, z-score, and traffic-light status.

    Status (vs personal baseline):
      High   — today's HRV > baseline + 0.5 SD  → ready for hard training
      Normal — within ±0.5 SD                    → train as planned
      Low    — today's HRV < baseline − 0.5 SD  → consider easy day
    """
    if hrv_df.empty:
        return hrv_df

    df = hrv_df.sort_values("date").copy()
    roll = df["hrv_sdnn_ms"].rolling(window, min_periods=3)
    df["hrv_7d_mean"] = roll.mean()
    df["hrv_7d_std"]  = roll.std().clip(lower=0.5)          # floor to avoid /0
    df["hrv_band_lo"] = df["hrv_7d_mean"] - df["hrv_7d_std"]
    df["hrv_band_hi"] = df["hrv_7d_mean"] + df["hrv_7d_std"]
    df["hrv_z"] = (df["hrv_sdnn_ms"] - df["hrv_7d_mean"]) / df["hrv_7d_std"]

    def _status(z):
        if pd.isna(z):
            return "Unknown"
        return "High" if z > 0.5 else ("Low" if z < -0.5 else "Normal")

    df["hrv_status"] = df["hrv_z"].apply(_status)
    df["hrv_color"]  = df["hrv_status"].map(
        {"High": "#22c55e", "Normal": "#f59e0b", "Low": "#ef4444", "Unknown": "#9ca3af"}
    )
    return df


# ── Readiness score (0 – 100) ─────────────────────────────────────────────────

def readiness_score(
    hrv_df: pd.DataFrame,
    sleep_df: pd.DataFrame,
    rhr_df: pd.DataFrame,
) -> pd.DataFrame:
    """Composite daily readiness.

    Component weights (when data is available):
      HRV    40 pts — today vs personal 7-day baseline
      Sleep  40 pts — total sleep hours vs 8 h target
      RHR    20 pts — today vs personal 25th-percentile baseline (lower = better)

    Missing components are omitted and the available points are re-scaled to 100.
    """
    if hrv_df.empty and sleep_df.empty and rhr_df.empty:
        return pd.DataFrame()

    # Build an anchor date index from whichever source has most data
    anchor = max(
        [hrv_df, rhr_df, sleep_df],
        key=lambda d: 0 if d.empty else len(d),
    )
    if anchor.empty:
        return pd.DataFrame()

    date_col = "sleep_date" if "sleep_date" in anchor.columns else "date"
    dates = pd.DataFrame({"date": anchor[date_col].unique()}).sort_values("date")

    # Merge components
    if not hrv_df.empty:
        hrv = hrv_trend(hrv_df)
        dates = dates.merge(
            hrv[["date", "hrv_sdnn_ms", "hrv_7d_mean", "hrv_7d_std"]],
            on="date", how="left",
        )
    else:
        for c in ("hrv_sdnn_ms", "hrv_7d_mean", "hrv_7d_std"):
            dates[c] = np.nan

    if not sleep_df.empty:
        dates = dates.merge(
            sleep_df[["sleep_date", "total_sleep_h", "deep_pct", "rem_pct"]].rename(
                columns={"sleep_date": "date"}
            ),
            on="date", how="left",
        )
    else:
        for c in ("total_sleep_h", "deep_pct", "rem_pct"):
            dates[c] = np.nan

    if not rhr_df.empty:
        dates = dates.merge(rhr_df, on="date", how="left")
        rhr_baseline = float(rhr_df["resting_hr_bpm"].quantile(0.25))
    else:
        dates["resting_hr_bpm"] = np.nan
        rhr_baseline = 60.0

    # Component scores
    has_hrv   = dates["hrv_7d_mean"].notna() & dates["hrv_sdnn_ms"].notna()
    has_sleep = dates["total_sleep_h"].notna()
    has_rhr   = dates["resting_hr_bpm"].notna()

    dates["hrv_score"]  = np.where(
        has_hrv,
        np.clip((dates["hrv_sdnn_ms"] / dates["hrv_7d_mean"]) * 40, 0, 40),
        np.nan,
    )
    dates["sleep_score"] = np.where(
        has_sleep,
        np.clip((dates["total_sleep_h"] / 8.0) * 40, 0, 40),
        np.nan,
    )
    dates["rhr_score"] = np.where(
        has_rhr,
        np.clip((rhr_baseline / dates["resting_hr_bpm"]) * 20, 0, 20),
        np.nan,
    )

    # Weighted composite (re-scale if components missing)
    weights = {"hrv_score": 40, "sleep_score": 40, "rhr_score": 20}

    def _row_readiness(row):
        total_w = sum(w for c, w in weights.items() if pd.notna(row[c]))
        if total_w == 0:
            return np.nan
        raw = sum(row[c] for c in weights if pd.notna(row[c]))
        return round(raw / total_w * 100, 1)

    dates["readiness"] = dates.apply(_row_readiness, axis=1)

    def _readiness_label(score):
        if pd.isna(score):
            return "Unknown"
        if score >= 75:
            return "High"
        if score >= 50:
            return "Moderate"
        return "Low"

    dates["readiness_label"] = dates["readiness"].apply(_readiness_label)
    dates["readiness_color"] = dates["readiness_label"].map(
        {"High": "#22c55e", "Moderate": "#f59e0b", "Low": "#ef4444", "Unknown": "#9ca3af"}
    )
    return dates


# ── Sleep → next-day performance correlation ──────────────────────────────────

def sleep_performance_correlation(sleep_df: pd.DataFrame, runs_df: pd.DataFrame) -> pd.DataFrame:
    """Join sleep night N with running metrics on day N+1."""
    if sleep_df.empty or runs_df.empty:
        return pd.DataFrame()

    sleep = sleep_df[["sleep_date", "total_sleep_h", "deep_pct", "rem_pct"]].copy()
    sleep["next_day"] = sleep["sleep_date"] + pd.Timedelta(days=1)

    runs = runs_df.copy()
    runs["next_day"] = runs["date"]

    merged = runs.merge(sleep, on="next_day", how="inner")
    return merged.dropna(subset=["total_sleep_h", "pace_min_per_km"])


def correlation_summary(df: pd.DataFrame, x_col: str, y_col: str) -> dict | None:
    """Pearson r + p-value between two columns."""
    clean = df[[x_col, y_col]].dropna()
    if len(clean) < 5:
        return None
    r, p = pearsonr(clean[x_col], clean[y_col])
    return {"r": r, "p": p, "n": len(clean)}
