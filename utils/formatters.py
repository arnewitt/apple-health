"""Shared display-formatting helpers used across all views."""

import numpy as np
import pandas as pd


def fmt_pace(v) -> str:
    """Decimal min/km → 'M:SS /km' string."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    m, s = int(v), int((v % 1) * 60)
    return f"{m}:{s:02d} /km"


def fmt_dur(mins: float) -> str:
    """Minutes → 'Xh Ym' or 'Ym' string."""
    if pd.isna(mins):
        return "—"
    h, m = int(mins // 60), int(mins % 60)
    return f"{h}h {m}m" if h else f"{m}m"


def fmt_dist(km: float) -> str:
    return f"{km:,.1f} km" if pd.notna(km) else "—"


def fmt_race_time(minutes: float) -> str:
    """Minutes → 'H:MM:SS' or 'MM:SS' string."""
    if pd.isna(minutes):
        return "—"
    h = int(minutes // 60)
    m = int(minutes % 60)
    s = int(round((minutes - int(minutes)) * 60))
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def week_label(period) -> str:
    return period.start_time.strftime("%b %d")
