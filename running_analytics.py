"""
Running analytics — sports-science formulas for training load, HR zones,
aerobic efficiency, and performance estimation.

Sources:
  - Banister et al. (1991): TRIMP / CTL/ATL/TSB model
  - Gabbett (2016): ACWR and injury risk
  - Daniels (2014): VDOT and race equivalence tables
  - Foster (1998): Training monotony and strain
"""

import numpy as np
import pandas as pd
from scipy.stats import linregress

# ── HR Zone definitions (5-zone, Coggan/Friel) ────────────────────────────────
# (name, lo_frac_of_hrmax, hi_frac_of_hrmax, hex_color, short description)
ZONE_DEFS = [
    ("Z1 Recovery",  0.00, 0.60, "#93c5fd", "Very easy, active recovery"),
    ("Z2 Easy",      0.60, 0.70, "#4ade80", "Aerobic base, conversational"),
    ("Z3 Tempo",     0.70, 0.80, "#fbbf24", "Aerobic capacity, comfortably hard"),
    ("Z4 Threshold", 0.80, 0.90, "#f97316", "Lactate threshold, race effort"),
    ("Z5 VO2max",    0.90, 1.10, "#ef4444", "VO2max / anaerobic, very hard"),
]

EFFORT_COLORS = {"Easy": "#4ade80", "Moderate": "#fbbf24", "Hard": "#ef4444", "Unknown": "#9ca3af"}

RACE_DISTANCES = [
    ("1500 m",       1.5),
    ("1 Mile",       1.60934),
    ("5 K",          5.0),
    ("10 K",         10.0),
    ("15 K",         15.0),
    ("Half Marathon", 21.0975),
    ("Marathon",     42.195),
]

VDOT_CATEGORIES = [
    (70, "Elite",         "#7c3aed"),
    (60, "Sub-Elite",     "#2563eb"),
    (50, "Advanced",      "#0891b2"),
    (40, "Intermediate",  "#16a34a"),
    (30, "Beginner",      "#ca8a04"),
    (0,  "Novice",        "#9ca3af"),
]


# ── HR Zones ──────────────────────────────────────────────────────────────────

def zone_boundaries(hr_max: float) -> list[tuple]:
    """Return list of (name, lo_bpm, hi_bpm, color, description)."""
    return [
        (name, lo * hr_max, hi * hr_max, color, desc)
        for name, lo, hi, color, desc in ZONE_DEFS
    ]


def assign_zone(hr_avg: float, hr_max: float) -> str:
    if pd.isna(hr_avg) or hr_avg <= 0 or hr_max <= 0:
        return "Unknown"
    for name, lo, hi, *_ in zone_boundaries(hr_max):
        if lo <= hr_avg < hi:
            return name
    return "Z5 VO2max"


def assign_effort(hr_avg, hr_max: float, pace=None, threshold_pace=None) -> str:
    """Classify effort as Easy / Moderate / Hard using HR when available."""
    if pd.notna(hr_avg) and hr_avg > 0 and hr_max > 0:
        frac = hr_avg / hr_max
        if frac < 0.75:
            return "Easy"
        if frac < 0.87:
            return "Moderate"
        return "Hard"
    if pace and threshold_pace and threshold_pace > 0:
        if pace > threshold_pace * 1.10:
            return "Easy"
        if pace > threshold_pace * 0.97:
            return "Moderate"
        return "Hard"
    return "Unknown"


# ── HR parameter auto-estimation ─────────────────────────────────────────────

def auto_hr_params(df_runs: pd.DataFrame, age: int | None = None) -> dict:
    """Estimate HRmax, HRrest, and threshold pace from run data."""
    params = {}

    hr_maxes = df_runs["hr_max"].dropna()
    hr_mins = df_runs["hr_min"].dropna()

    if not hr_maxes.empty:
        # 97th percentile of max-HR-per-workout is a reliable HRmax proxy
        params["hr_max"] = float(hr_maxes.quantile(0.97))
    elif age:
        params["hr_max"] = 208.0 - 0.7 * age  # Tanaka formula
    else:
        params["hr_max"] = 185.0

    if not hr_mins.empty:
        # Conservative lower bound of within-workout min HR ≈ near-resting
        params["hr_rest"] = float(hr_mins.quantile(0.05))
    else:
        params["hr_rest"] = 55.0

    # Threshold pace: mean pace of Z4 runs (80-90 % HRmax)
    z4_lo = params["hr_max"] * 0.80
    z4_hi = params["hr_max"] * 0.90
    hr_avgs = df_runs["hr_avg"].dropna()

    if not hr_avgs.empty:
        z4_mask = (df_runs["hr_avg"] >= z4_lo) & (df_runs["hr_avg"] < z4_hi)
        z4_paces = df_runs.loc[z4_mask, "pace_min_per_km"].dropna()
        if not z4_paces.empty:
            params["threshold_pace"] = float(z4_paces.mean())
        else:
            paces = df_runs["pace_min_per_km"].dropna()
            params["threshold_pace"] = float(paces.quantile(0.20)) if not paces.empty else 5.0
    else:
        paces = df_runs["pace_min_per_km"].dropna()
        params["threshold_pace"] = float(paces.quantile(0.20)) if not paces.empty else 5.0

    return params


# ── TRIMP ─────────────────────────────────────────────────────────────────────

def trimp_banister(
    duration_min: float,
    hr_avg: float,
    hr_rest: float,
    hr_max: float,
    gender: str = "male",
) -> float:
    """Banister (1991) TRIMP training impulse."""
    if pd.isna(hr_avg) or hr_max <= hr_rest or hr_avg < hr_rest:
        return np.nan
    hr_r = np.clip((hr_avg - hr_rest) / (hr_max - hr_rest), 0.0, 1.0)
    k = 1.92 if gender == "male" else 1.67
    y = 0.64 if gender == "male" else 0.86
    return duration_min * hr_r * y * np.exp(k * hr_r)


def trimp_pace_fallback(duration_min: float, pace: float, threshold_pace: float) -> float:
    """Load estimate when HR is unavailable — uses pace relative to threshold."""
    if pd.isna(pace) or pace <= 0 or threshold_pace <= 0:
        return duration_min * 0.5
    intensity = np.clip(threshold_pace / pace, 0.3, 1.8)
    return duration_min * intensity**2 * 0.5


# ── Performance Management Chart ─────────────────────────────────────────────

def compute_pmc(
    df_runs: pd.DataFrame,
    hr_rest: float,
    hr_max: float,
    gender: str,
    threshold_pace: float,
    ctl_tau: int = 42,
    atl_tau: int = 7,
) -> pd.DataFrame:
    """Build daily CTL / ATL / TSB / ACWR from full running history.

    CTL (42-day EWMA) = chronic fitness.
    ATL (7-day EWMA)  = acute fatigue.
    TSB = CTL − ATL   = form/freshness.
    ACWR = ATL / CTL  = injury-risk proxy (sweet spot 0.8 – 1.3).
    """
    if df_runs.empty:
        return pd.DataFrame()

    rows = []
    for _, r in df_runs.iterrows():
        hr = r.get("hr_avg")
        if pd.notna(hr) and hr > hr_rest:
            load = trimp_banister(r["duration_min"], hr, hr_rest, hr_max, gender)
        else:
            load = trimp_pace_fallback(
                r["duration_min"], r.get("pace_min_per_km", np.nan), threshold_pace
            )
        rows.append({
            "date": pd.Timestamp(r["date"]).normalize(),
            "load": float(load) if pd.notna(load) else 0.0,
        })

    daily = pd.DataFrame(rows).groupby("date")["load"].sum().reset_index()
    idx = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    daily = daily.set_index("date").reindex(idx, fill_value=0.0).reset_index()
    daily.columns = ["date", "load"]

    ctl = atl = 0.0
    ctls, atls = [], []
    for load in daily["load"]:
        ctl += (load - ctl) / ctl_tau
        atl += (load - atl) / atl_tau
        ctls.append(ctl)
        atls.append(atl)

    daily["ctl"] = ctls
    daily["atl"] = atls
    daily["tsb"] = daily["ctl"] - daily["atl"]
    daily["acwr"] = np.where(daily["ctl"] > 0.5, daily["atl"] / daily["ctl"], np.nan)
    return daily


def weekly_monotony(pmc: pd.DataFrame) -> pd.DataFrame:
    """Foster (1998) weekly monotony (mean/std of daily load) and strain."""
    df = pmc.copy()
    df["week"] = df["date"].dt.to_period("W")
    rows = []
    for week, g in df.groupby("week"):
        loads = g["load"].values
        m, s = loads.mean(), loads.std()
        mono = m / s if s > 1e-6 else np.nan
        rows.append({
            "week": week,
            "week_ts": week.start_time,
            "week_label": week.start_time.strftime("%b %d"),
            "total_load": float(loads.sum()),
            "monotony": float(mono) if pd.notna(mono) else np.nan,
            "strain": float(m * 7 * mono) if pd.notna(mono) else np.nan,
        })
    return pd.DataFrame(rows)


# ── VDOT / Jack Daniels ───────────────────────────────────────────────────────

def vdot_from_performance(distance_km: float, time_min: float) -> float:
    """Jack Daniels (2014) VDOT from any sustained running effort."""
    if distance_km <= 0 or time_min <= 5:
        return np.nan
    v = distance_km * 1000 / time_min
    pct = (
        0.8
        + 0.1894393 * np.exp(-0.012778 * time_min)
        + 0.2989558 * np.exp(-0.1932605 * time_min)
    )
    vo2 = -4.60 + 0.182258 * v + 0.000104 * v**2
    return vo2 / pct


def predict_race_time(vdot: float, distance_km: float) -> float:
    """Binary search for predicted race time (minutes) at a given VDOT."""
    if vdot <= 0 or distance_km <= 0:
        return np.nan
    lo, hi = 0.5, 1440.0
    for _ in range(64):
        mid = (lo + hi) / 2
        v = distance_km * 1000 / mid
        pct = (
            0.8
            + 0.1894393 * np.exp(-0.012778 * mid)
            + 0.2989558 * np.exp(-0.1932605 * mid)
        )
        est = (-4.60 + 0.182258 * v + 0.000104 * v**2) / pct
        lo, hi = (mid, hi) if est > vdot else (lo, mid)
    return (lo + hi) / 2


def race_predictions(vdot: float) -> pd.DataFrame:
    rows = []
    for label, dist in RACE_DISTANCES:
        t = predict_race_time(vdot, dist)
        if pd.isna(t):
            continue
        rows.append({
            "Distance": label,
            "km": dist,
            "_min": t,
            "Predicted Time": _fmt_race_time(t),
            "Pace /km": _fmt_pace(t / dist),
        })
    return pd.DataFrame(rows)[["Distance", "Predicted Time", "Pace /km"]]


def compute_vdot_series(df_runs: pd.DataFrame, min_km: float = 3.0) -> pd.DataFrame:
    """Per-run VDOT + rolling 90-day peak VDOT (fitness trend proxy)."""
    eligible = df_runs[
        (df_runs["distance_km"] >= min_km)
        & df_runs["pace_min_per_km"].notna()
        & df_runs["pace_min_per_km"].between(3.0, 10.0)
    ].copy().sort_values("start")

    if eligible.empty:
        return pd.DataFrame()

    eligible["vdot"] = eligible.apply(
        lambda r: vdot_from_performance(r["distance_km"], r["duration_min"]), axis=1
    )
    eligible = eligible[eligible["vdot"].between(20, 85)].copy()
    if eligible.empty:
        return pd.DataFrame()

    eligible = eligible.set_index("start")
    eligible["vdot_peak_90d"] = eligible["vdot"].rolling("90D", min_periods=1).max()
    eligible["vdot_peak_alltime"] = eligible["vdot"].expanding().max()
    return eligible.reset_index()


def fitness_category(vdot: float) -> tuple[str, str]:
    """Return (label, color) for a VDOT value."""
    for threshold, label, color in VDOT_CATEGORIES:
        if vdot >= threshold:
            return label, color
    return "Novice", "#9ca3af"


# ── Aerobic Efficiency Factor ─────────────────────────────────────────────────

def compute_ef(df_runs: pd.DataFrame, hr_max: float, threshold_pace: float) -> pd.DataFrame:
    """EF = speed (m/min) / avg HR. A rising trend signals improving aerobic fitness."""
    df = df_runs.copy()
    speed = df["distance_km"] * 1000 / df["duration_min"].replace(0, np.nan)
    df["ef"] = np.where(
        df["hr_avg"].notna() & (df["hr_avg"] > 60),
        speed / df["hr_avg"],
        np.nan,
    )
    df["effort"] = df.apply(
        lambda r: assign_effort(r["hr_avg"], hr_max, r.get("pace_min_per_km"), threshold_pace),
        axis=1,
    )
    return df


def ef_trend(df_ef: pd.DataFrame) -> dict | None:
    """Linear regression on EF over time. Returns slope, r², p-value, direction."""
    mask = df_ef["ef"].notna()
    if mask.sum() < 10:
        return None
    x = (df_ef["start"][mask] - df_ef["start"][mask].min()).dt.days.values.astype(float)
    y = df_ef["ef"][mask].values
    slope, intercept, r, p, _ = linregress(x, y)
    return {
        "slope": slope,
        "r2": r**2,
        "p": p,
        "direction": "Improving" if slope > 0 and p < 0.1 else ("Declining" if slope < 0 and p < 0.1 else "Stable"),
    }


# ── Weekly training stats ─────────────────────────────────────────────────────

def weekly_run_stats(df_runs: pd.DataFrame, hr_max: float, threshold_pace: float) -> pd.DataFrame:
    df = df_runs.copy()
    df["effort"] = df.apply(
        lambda r: assign_effort(r["hr_avg"], hr_max, r.get("pace_min_per_km"), threshold_pace),
        axis=1,
    )
    df["week"] = df["start"].dt.to_period("W")
    df["week_ts"] = df["week"].apply(lambda p: p.start_time)
    df["week_label"] = df["week_ts"].dt.strftime("%b %d")

    weekly = (
        df.groupby(["week", "week_ts", "week_label"])
        .agg(
            runs=("duration_min", "count"),
            total_km=("distance_km", "sum"),
            total_min=("duration_min", "sum"),
            avg_pace=("pace_min_per_km", "mean"),
            avg_hr=("hr_avg", "mean"),
            easy=("effort", lambda x: (x == "Easy").sum()),
            moderate=("effort", lambda x: (x == "Moderate").sum()),
            hard=("effort", lambda x: (x == "Hard").sum()),
        )
        .reset_index()
        .sort_values("week_ts")
    )
    weekly["km_ramp_pct"] = weekly["total_km"].pct_change() * 100
    return weekly


# ── Personal Records ──────────────────────────────────────────────────────────

def personal_records(df_runs: pd.DataFrame) -> dict:
    if df_runs.empty:
        return {}
    prs = {}

    # Longest run
    if df_runs["distance_km"].notna().any():
        r = df_runs.loc[df_runs["distance_km"].idxmax()]
        prs["longest"] = {"km": r["distance_km"], "date": r["start"].date(), "duration_min": r["duration_min"]}

    # Best pace (min distance 3 km to avoid sprint outliers)
    pace_df = df_runs[df_runs["distance_km"] >= 3].dropna(subset=["pace_min_per_km"])
    if not pace_df.empty:
        r = pace_df.loc[pace_df["pace_min_per_km"].idxmin()]
        prs["best_pace"] = {"pace": r["pace_min_per_km"], "km": r["distance_km"], "date": r["start"].date()}

    # Best by distance bracket
    for key, lo, hi in [("5K", 4.5, 5.5), ("10K", 9.0, 11.0), ("HM", 19.5, 22.5), ("Marathon", 40.0, 43.5)]:
        sub = df_runs[(df_runs["distance_km"] >= lo) & (df_runs["distance_km"] <= hi)].dropna(subset=["pace_min_per_km"])
        if not sub.empty:
            r = sub.loc[sub["pace_min_per_km"].idxmin()]
            prs[key] = {
                "time_min": r["duration_min"],
                "pace": r["pace_min_per_km"],
                "km": r["distance_km"],
                "date": r["start"].date(),
            }

    # Best single week
    df_runs = df_runs.copy()
    df_runs["_week"] = df_runs["start"].dt.to_period("W")
    wk = df_runs.groupby("_week")["distance_km"].sum()
    if not wk.empty:
        prs["best_week"] = {"km": float(wk.max()), "week": wk.idxmax().start_time.date()}

    # Max consecutive running days (streak)
    run_dates = sorted(df_runs["date"].dropna().unique())
    if run_dates:
        max_s = cur_s = 1
        for i in range(1, len(run_dates)):
            gap = (pd.Timestamp(run_dates[i]) - pd.Timestamp(run_dates[i - 1])).days
            cur_s = cur_s + 1 if gap == 1 else 1
            max_s = max(max_s, cur_s)
        prs["max_streak"] = max_s

    return prs


# ── Formatting helpers ────────────────────────────────────────────────────────

def _fmt_race_time(minutes: float) -> str:
    if pd.isna(minutes):
        return "—"
    h = int(minutes // 60)
    m = int(minutes % 60)
    s = int(round((minutes - int(minutes)) * 60))
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _fmt_pace(min_per_km: float) -> str:
    if pd.isna(min_per_km) or min_per_km <= 0:
        return "—"
    m, s = int(min_per_km), int((min_per_km % 1) * 60)
    return f"{m}:{s:02d} /km"
