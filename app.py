"""
Apple Health Dashboard — entry point.

Responsibilities: page config, sidebar (file loading + filters), tab routing.
All tab content lives in views/.
"""

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from health_parser import parse_all
from views import cycling, overview, running, strength
from views import recovery

st.set_page_config(
    page_title="Apple Health Dashboard",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Data loading (cached by file identity) ────────────────────────────────────

@st.cache_data(show_spinner="Parsing Apple Health export…")
def _load_uploaded(file_bytes: bytes, file_name: str) -> dict:
    return parse_all(io.BytesIO(file_bytes))


@st.cache_data(show_spinner="Parsing Apple Health export…")
def _load_path(path: str) -> dict:
    return parse_all(path)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Apple Health")

    file_path = st.text_input(
        "Local file path",
        placeholder="/path/to/export.zip",
        help="Paste the path to your export.zip or export.xml — best for large files (no upload limit).",
    )
    st.caption("or")
    uploaded = st.file_uploader(
        "Upload export.xml or export.zip",
        type=["xml", "zip"],
        help="iPhone → Health app → profile icon → Export All Health Data",
    )

    health_data: dict | None = None

    if file_path:
        p = Path(file_path.strip())
        if p.exists():
            health_data = _load_path(str(p))
        else:
            st.error(f"File not found: {file_path}")
    elif uploaded:
        health_data = _load_uploaded(uploaded.getvalue(), uploaded.name)

    df_all: pd.DataFrame | None = None
    if health_data is not None:
        df_all = health_data.get("workouts", pd.DataFrame())

    # Filters — only shown once data is loaded
    if df_all is not None and not df_all.empty:
        st.divider()
        min_d = df_all["date"].min().date()
        max_d = df_all["date"].max().date()
        date_range = st.date_input("Date range", value=(min_d, max_d),
                                   min_value=min_d, max_value=max_d)

        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            start_d = pd.Timestamp(date_range[0])
            end_d = pd.Timestamp(date_range[1])
        else:
            start_d, end_d = pd.Timestamp(min_d), pd.Timestamp(max_d)

        activity_opts = sorted(df_all["activity"].unique())
        selected = st.multiselect("Activity types", activity_opts, default=activity_opts)

        df = df_all[
            (df_all["date"] >= start_d)
            & (df_all["date"] <= end_d)
            & (df_all["activity"].isin(selected))
        ].copy()

        st.divider()
        st.caption(f"{len(df):,} workouts · {df['activity'].nunique()} activity types")


# ── No data state ─────────────────────────────────────────────────────────────

if health_data is None or df_all is None or df_all.empty:
    st.markdown("## Apple Health Dashboard")
    st.info(
        "**Upload your Apple Health export to get started.**\n\n"
        "On iPhone: open the **Health** app → tap your profile photo → "
        "scroll to the bottom → **Export All Health Data** → share the zip here.\n\n"
        "For large exports (> 1 GB), use the **Local file path** field in the sidebar.",
        icon="📱",
    )
    st.stop()


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_ov, tab_run, tab_cyc, tab_str, tab_rec = st.tabs(
    ["Overview", "Running", "Cycling", "Strength", "Recovery"]
)

with tab_ov:
    overview.render(df)

with tab_run:
    running.render(df, df_all)

with tab_cyc:
    cycling.render(df)

with tab_str:
    strength.render(df)

with tab_rec:
    hrv_df     = health_data.get("hrv",         pd.DataFrame())
    sleep_df   = health_data.get("sleep",        pd.DataFrame())
    rhr_df     = health_data.get("resting_hr",   pd.DataFrame())
    vo2max_df  = health_data.get("vo2max",       pd.DataFrame())
    runs_all   = df_all[df_all["activity"] == "Running"].copy()
    recovery.render(hrv_df, sleep_df, rhr_df, vo2max_df, runs_all)
