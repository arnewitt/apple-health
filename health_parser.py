"""
Apple Health XML parser.

parse_all(source) → dict with keys:
  workouts     pd.DataFrame  — all workout sessions
  hrv          pd.DataFrame  — daily HRV SDNN (ms)
  resting_hr   pd.DataFrame  — daily resting heart rate (bpm)
  sleep        pd.DataFrame  — per-night sleep stage breakdown
  vo2max       pd.DataFrame  — Apple Watch VO2max estimates over time

parse_export(source) → pd.DataFrame  (workouts only, backward-compat)
"""

import io
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

# ── Workout type mapping ──────────────────────────────────────────────────────

WORKOUT_TYPE_MAP = {
    "HKWorkoutActivityTypeRunning": "Running",
    "HKWorkoutActivityTypeCycling": "Outdoor Cycling",
    "HKWorkoutActivityTypeIndoorCycling": "Indoor Cycling",
    "HKWorkoutActivityTypeTraditionalStrengthTraining": "Strength Training",
    "HKWorkoutActivityTypeFunctionalStrengthTraining": "Functional Strength",
    "HKWorkoutActivityTypeWalking": "Walking",
    "HKWorkoutActivityTypeHiking": "Hiking",
    "HKWorkoutActivityTypeSwimming": "Swimming",
    "HKWorkoutActivityTypeYoga": "Yoga",
    "HKWorkoutActivityTypePilates": "Pilates",
    "HKWorkoutActivityTypeElliptical": "Elliptical",
    "HKWorkoutActivityTypeStairClimbing": "Stair Climbing",
    "HKWorkoutActivityTypeRowing": "Rowing",
    "HKWorkoutActivityTypeCrossTraining": "Cross Training",
    "HKWorkoutActivityTypeMixedCardio": "Mixed Cardio",
    "HKWorkoutActivityTypeSoccer": "Soccer",
    "HKWorkoutActivityTypeTennis": "Tennis",
    "HKWorkoutActivityTypeBoxing": "Boxing",
    "HKWorkoutActivityTypeSnowboarding": "Snowboarding",
    "HKWorkoutActivityTypeSkiing": "Skiing",
    "HKWorkoutActivityTypeSkatingSports": "Skating",
    "HKWorkoutActivityTypeGolf": "Golf",
    "HKWorkoutActivityTypeSurfingSports": "Surfing",
    "HKWorkoutActivityTypeOther": "Other",
}

CYCLING_TYPES  = {"Outdoor Cycling", "Indoor Cycling"}
STRENGTH_TYPES = {"Strength Training", "Functional Strength"}

# Record types we extract from the Health export's <Record> elements
RECORD_TYPES = frozenset({
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
    "HKQuantityTypeIdentifierRestingHeartRate",
    "HKCategoryTypeIdentifierSleepAnalysis",
    "HKQuantityTypeIdentifierVO2Max",
})

# Sleep stage value → label
SLEEP_STAGE_MAP = {
    "HKCategoryValueSleepAnalysisAsleepCore":  "Core",
    "HKCategoryValueSleepAnalysisAsleepDeep":  "Deep",
    "HKCategoryValueSleepAnalysisAsleepREM":   "REM",
    "HKCategoryValueSleepAnalysisAsleep":      "Core",  # legacy (pre-watchOS 9)
    "HKCategoryValueSleepAnalysisAwake":       "Awake",
    "HKCategoryValueSleepAnalysisInBed":       "InBed",
}


# ── Low-level helpers ─────────────────────────────────────────────────────────

def _flt(val) -> float | None:
    try:
        return float(val) if val else None
    except (ValueError, TypeError):
        return None


def _to_km(val: float, unit: str) -> float:
    return val * 1.60934 if unit.lower().strip() in ("mi", "mile", "miles") else val


# ── WorkoutStatistics extraction ──────────────────────────────────────────────

def _get_distance_km(stats: dict, elem) -> float:
    for t in (
        "HKQuantityTypeIdentifierDistanceWalkingRunning",
        "HKQuantityTypeIdentifierDistanceCycling",
        "HKQuantityTypeIdentifierDistanceSwimming",
        "HKQuantityTypeIdentifierDistanceWheelchair",
    ):
        s = stats.get(t)
        if s is not None:
            v = _flt(s.get("sum"))
            if v and v > 0:
                return round(_to_km(v, s.get("unit", "km")), 3)

    raw = elem.get("totalDistance")
    if raw:
        v = _flt(raw)
        if v and v > 0:
            return round(_to_km(v, elem.get("totalDistanceUnit", "km")), 3)
    return 0.0


def _get_calories(stats: dict, elem) -> float:
    s = stats.get("HKQuantityTypeIdentifierActiveEnergyBurned")
    if s is not None:
        v = _flt(s.get("sum"))
        unit = s.get("unit", "kcal").lower()
        if v and v > 0:
            return round(v * 4.184 if "kj" in unit else v, 1)

    raw = elem.get("totalEnergyBurned")
    if raw:
        v = _flt(raw)
        unit = elem.get("totalEnergyBurnedUnit", "kcal").lower()
        if v and v > 0:
            return round(v * 4.184 if "kj" in unit else v, 1)
    return 0.0


def _get_elevation_m(stats: dict, elem) -> float | None:
    s = stats.get("HKQuantityTypeIdentifierElevationAscended")
    if s is not None:
        v = _flt(s.get("sum"))
        if v is not None:
            unit = s.get("unit", "m").lower()
            return round(v * 0.3048 if "ft" in unit else v, 1)
    for meta in elem.findall("MetadataEntry"):
        if meta.get("key") == "HKElevationAscended":
            v = _flt(meta.get("value"))
            if v is not None:
                return round(v, 1)
    return None


def _get_biomechanics(stats: dict, duration_min: float) -> dict:
    """Extract running-form metrics from WorkoutStatistics (watchOS 9+)."""
    def avg(key):
        s = stats.get(key)
        return _flt(s.get("average")) if s is not None else None

    def sumv(key):
        s = stats.get(key)
        return _flt(s.get("sum")) if s is not None else None

    step_count = sumv("HKQuantityTypeIdentifierStepCount")
    cadence = round(step_count / duration_min, 1) if step_count and duration_min > 0 else None

    return {
        "cadence_spm":  cadence,
        "gct_ms":       avg("HKQuantityTypeIdentifierRunningGroundContactTime"),
        "vo_cm":        avg("HKQuantityTypeIdentifierRunningVerticalOscillation"),
        "stride_m":     avg("HKQuantityTypeIdentifierRunningStrideLength"),
        "power_w":      avg("HKQuantityTypeIdentifierRunningPower"),
    }


# ── Workout element parser ────────────────────────────────────────────────────

def _parse_workout(elem) -> dict:
    raw_type = elem.get("workoutActivityType", "")
    activity = WORKOUT_TYPE_MAP.get(raw_type, raw_type.replace("HKWorkoutActivityType", ""))

    duration = float(elem.get("duration", 0) or 0)
    if elem.get("durationUnit", "min") == "s":
        duration /= 60.0

    stats: dict = {s.get("type", ""): s for s in elem.findall("WorkoutStatistics")}

    distance_km  = _get_distance_km(stats, elem)
    calories     = _get_calories(stats, elem)
    elevation_m  = _get_elevation_m(stats, elem)
    biomechanics = _get_biomechanics(stats, duration)

    hr = stats.get("HKQuantityTypeIdentifierHeartRate")
    hr_avg = _flt(hr.get("average")) if hr is not None else None
    hr_min = _flt(hr.get("minimum")) if hr is not None else None
    hr_max = _flt(hr.get("maximum")) if hr is not None else None

    return {
        "activity":    activity,
        "source":      elem.get("sourceName", ""),
        "start":       elem.get("startDate"),
        "end":         elem.get("endDate"),
        "duration_min": round(duration, 2),
        "distance_km": distance_km,
        "calories":    calories,
        "hr_avg":      hr_avg,
        "hr_min":      hr_min,
        "hr_max":      hr_max,
        "elevation_m": elevation_m,
        **biomechanics,
    }


# ── Record element parser ─────────────────────────────────────────────────────

def _parse_record(elem) -> dict | None:
    t = elem.get("type", "")
    if t not in RECORD_TYPES:
        return None
    return {
        "type":   t,
        "value":  elem.get("value"),
        "unit":   elem.get("unit", ""),
        "start":  elem.get("startDate"),
        "end":    elem.get("endDate"),
        "source": elem.get("sourceName", ""),
    }


# ── DataFrame builders ────────────────────────────────────────────────────────

def _build_workouts_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["start"] = pd.to_datetime(df["start"], utc=True).dt.tz_convert(None)
    df["end"]   = pd.to_datetime(df["end"],   utc=True).dt.tz_convert(None)
    df["date"]    = df["start"].dt.normalize()
    df["year"]    = df["start"].dt.year
    df["week"]    = df["start"].dt.to_period("W")
    df["month"]   = df["start"].dt.to_period("M")
    df["weekday"] = df["start"].dt.day_name()
    df["hour"]    = df["start"].dt.hour

    # Always initialise derived columns so they exist even when no matching rows
    df["pace_min_per_km"] = None
    df["speed_kmh"]       = None

    run = (df["activity"] == "Running") & (df["distance_km"] > 0.1) & (df["duration_min"] > 1)
    df.loc[run, "pace_min_per_km"] = (
        df.loc[run, "duration_min"] / df.loc[run, "distance_km"]
    )
    df["pace_min_per_km"] = pd.to_numeric(df["pace_min_per_km"], errors="coerce")
    df.loc[df["pace_min_per_km"] < 2.5,  "pace_min_per_km"] = None
    df.loc[df["pace_min_per_km"] > 15.0, "pace_min_per_km"] = None

    cycle = (
        df["activity"].isin(CYCLING_TYPES)
        & (df["distance_km"] > 0)
        & (df["duration_min"] > 0)
    )
    df.loc[cycle, "speed_kmh"] = (
        df.loc[cycle, "distance_km"] / (df.loc[cycle, "duration_min"] / 60)
    )
    df["speed_kmh"] = pd.to_numeric(df["speed_kmh"], errors="coerce")

    return df.sort_values("start").reset_index(drop=True)


def _build_health_records(rows: list[dict]) -> dict[str, pd.DataFrame]:
    empty = {k: pd.DataFrame() for k in ("hrv", "resting_hr", "sleep", "vo2max")}
    if not rows:
        return empty

    df = pd.DataFrame(rows)
    df["start"] = pd.to_datetime(df["start"], utc=True).dt.tz_convert(None)
    df["end"]   = pd.to_datetime(df["end"],   utc=True).dt.tz_convert(None)
    df["val"]   = pd.to_numeric(df["value"], errors="coerce")
    df["date"]  = df["start"].dt.normalize()

    def _daily_mean(mask, col):
        sub = df[mask].dropna(subset=["val"])
        if sub.empty:
            return pd.DataFrame(columns=["date", col])
        return sub.groupby("date")["val"].mean().reset_index().rename(columns={"val": col})

    hrv = _daily_mean(
        df["type"] == "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
        "hrv_sdnn_ms",
    )
    rhr = _daily_mean(
        df["type"] == "HKQuantityTypeIdentifierRestingHeartRate",
        "resting_hr_bpm",
    )
    vo2 = _daily_mean(
        df["type"] == "HKQuantityTypeIdentifierVO2Max",
        "vo2max_ml_kg_min",
    )

    sleep = _build_sleep(df[df["type"] == "HKCategoryTypeIdentifierSleepAnalysis"])

    return {"hrv": hrv, "resting_hr": rhr, "sleep": sleep, "vo2max": vo2}


def _build_sleep(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    df["stage"]        = df["value"].map(SLEEP_STAGE_MAP).fillna("Unknown")
    df["duration_min"] = (df["end"] - df["start"]).dt.total_seconds() / 60

    # Attribute sleep to the calendar date the person woke up (= end.date)
    df["sleep_date"] = df["end"].dt.normalize()

    valid = df[df["stage"].isin(["Core", "Deep", "REM", "Awake"])]
    if valid.empty:
        return pd.DataFrame()

    pivoted = (
        valid.groupby(["sleep_date", "stage"])["duration_min"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ["Core", "Deep", "REM", "Awake"]:
        if col not in pivoted.columns:
            pivoted[col] = 0.0

    pivoted["total_sleep_min"] = pivoted[["Core", "Deep", "REM"]].sum(axis=1)
    pivoted["total_sleep_h"]   = pivoted["total_sleep_min"] / 60
    denom = pivoted["total_sleep_min"].replace(0, float("nan"))
    pivoted["deep_pct"] = pivoted["Deep"] / denom * 100
    pivoted["rem_pct"]  = pivoted["REM"]  / denom * 100
    pivoted["core_pct"] = pivoted["Core"] / denom * 100

    return pivoted.sort_values("sleep_date").reset_index(drop=True)


# ── Source resolution ─────────────────────────────────────────────────────────

def _xml_bytes(source) -> bytes:
    if isinstance(source, (str, Path)):
        source = Path(source)
        if source.suffix == ".zip":
            with zipfile.ZipFile(source) as z:
                name = next(n for n in z.namelist() if n.endswith("export.xml"))
                return z.read(name)
        return source.read_bytes()

    raw = source.read() if hasattr(source, "read") else source
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = next(n for n in z.namelist() if n.endswith("export.xml"))
            return z.read(name)
    return raw


# ── Public API ────────────────────────────────────────────────────────────────

def parse_all(source) -> dict:
    """Full single-pass parse of an Apple Health export.

    Returns a dict with keys: workouts, hrv, resting_hr, sleep, vo2max.
    Accepts a file path (str/Path), BytesIO, or raw bytes — zip or xml.
    """
    xml_bytes = _xml_bytes(source)
    workout_rows: list[dict] = []
    record_rows:  list[dict] = []

    for _, elem in ET.iterparse(io.BytesIO(xml_bytes), events=("end",)):
        tag = elem.tag
        if tag == "Workout":
            workout_rows.append(_parse_workout(elem))
            elem.clear()
        elif tag == "Record":
            r = _parse_record(elem)
            if r:
                record_rows.append(r)
            elem.clear()

    return {
        "workouts": _build_workouts_df(workout_rows),
        **_build_health_records(record_rows),
    }


def parse_export(source) -> pd.DataFrame:
    """Backward-compatible wrapper — returns workouts DataFrame only."""
    return parse_all(source)["workouts"]
