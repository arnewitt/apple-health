import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import pandas as pd

from health_parser import CYCLING_TYPES
from utils.formatters import fmt_dist, fmt_dur, week_label


def render(df):
    cycles = df[df["activity"].isin(CYCLING_TYPES)].copy()

    if cycles.empty:
        st.info("No cycling workouts in the selected range.")
        return

    st.subheader("Cycling")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rides", f"{len(cycles):,}")
    c2.metric("Total distance", fmt_dist(cycles["distance_km"].sum()))
    c3.metric("Total time", fmt_dur(cycles["duration_min"].sum()))
    avg_spd = cycles["speed_kmh"].dropna()
    c4.metric("Avg speed", f"{avg_spd.mean():.1f} km/h" if not avg_spd.empty else "—")
    elev = cycles["elevation_m"].dropna()
    c5.metric("Total elevation", f"{elev.sum():,.0f} m" if not elev.empty else "—")

    st.divider()

    weekly = (
        cycles.groupby("week")["distance_km"].sum().reset_index().sort_values("week")
    )
    weekly["week_label"] = weekly["week"].apply(week_label)
    weekly["rolling_avg"] = weekly["distance_km"].rolling(4, min_periods=1).mean()

    fig = go.Figure()
    fig.add_bar(x=weekly["week_label"], y=weekly["distance_km"],
                name="Weekly km", marker_color="#f59e0b", opacity=0.7)
    fig.add_scatter(x=weekly["week_label"], y=weekly["rolling_avg"],
                    name="4-week avg", line=dict(color="#b45309", width=2), mode="lines")
    fig.update_layout(title="Weekly cycling distance", xaxis_title="Week",
                      yaxis_title="km", xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    col_l, col_r = st.columns(2)

    with col_l:
        spd = cycles.dropna(subset=["speed_kmh"])
        spd = spd[spd["speed_kmh"].between(5, 80)]
        if not spd.empty:
            fig_spd = px.scatter(
                spd, x="start", y="speed_kmh", color="activity",
                title="Speed over time",
                labels={"start": "Date", "speed_kmh": "Speed (km/h)", "activity": "Type"},
                trendline="lowess",
                color_discrete_sequence=["#f59e0b", "#d97706"],
            )
            st.plotly_chart(fig_spd, use_container_width=True)

    with col_r:
        elev_df = cycles.dropna(subset=["elevation_m"])
        if not elev_df.empty:
            fig_elev = px.bar(
                elev_df.sort_values("start"), x="start", y="elevation_m",
                title="Elevation gained per ride",
                labels={"start": "Date", "elevation_m": "Elevation (m)"},
                color_discrete_sequence=["#10b981"],
            )
            st.plotly_chart(fig_elev, use_container_width=True)

    st.subheader("Longest rides")
    top = cycles.nlargest(10, "distance_km").copy()
    top["Date"] = top["start"].dt.strftime("%Y-%m-%d")
    top["Distance"] = top["distance_km"].apply(fmt_dist)
    top["Duration"] = top["duration_min"].apply(fmt_dur)
    top["Speed"] = top["speed_kmh"].apply(lambda x: f"{x:.1f} km/h" if pd.notna(x) else "—")
    top["Elevation"] = top["elevation_m"].apply(lambda x: f"{x:.0f} m" if pd.notna(x) else "—")
    top["Avg HR"] = top["hr_avg"].apply(lambda x: f"{x:.0f} bpm" if pd.notna(x) else "—")
    st.dataframe(
        top[["Date", "activity", "Distance", "Duration", "Speed", "Elevation", "Avg HR"]].rename(
            columns={"activity": "Type"}
        ),
        use_container_width=True, hide_index=True,
    )
