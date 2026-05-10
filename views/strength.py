import plotly.express as px
import streamlit as st
import pandas as pd

from health_parser import STRENGTH_TYPES
from utils.formatters import fmt_dur, week_label


def render(df):
    strength = df[df["activity"].isin(STRENGTH_TYPES)].copy()

    if strength.empty:
        st.info("No strength training workouts in the selected range.")
        return

    st.subheader("Strength Training")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sessions", f"{len(strength):,}")
    c2.metric("Total time", fmt_dur(strength["duration_min"].sum()))
    c3.metric("Avg duration", fmt_dur(strength["duration_min"].mean()))
    cal = strength["calories"]
    c4.metric("Total calories", f"{cal.sum():,.0f} kcal" if cal.sum() > 0 else "—")

    st.divider()

    weekly = (
        strength.groupby("week")
        .agg(sessions=("duration_min", "count"), total_min=("duration_min", "sum"))
        .reset_index()
        .sort_values("week")
    )
    weekly["week_label"] = weekly["week"].apply(week_label)

    col_l, col_r = st.columns(2)

    with col_l:
        fig = px.bar(weekly, x="week_label", y="sessions",
                     title="Sessions per week",
                     labels={"week_label": "Week", "sessions": "Sessions"},
                     color_discrete_sequence=["#10b981"])
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        fig_vol = px.bar(weekly, x="week_label", y="total_min",
                         title="Weekly volume (minutes)",
                         labels={"week_label": "Week", "total_min": "Minutes"},
                         color_discrete_sequence=["#059669"])
        fig_vol.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_vol, use_container_width=True)

    col_l2, col_r2 = st.columns(2)

    with col_l2:
        fig_dur = px.scatter(
            strength, x="start", y="duration_min", color="activity",
            title="Session duration over time",
            labels={"start": "Date", "duration_min": "Duration (min)", "activity": "Type"},
            trendline="lowess",
            color_discrete_sequence=["#10b981", "#6ee7b7"],
        )
        st.plotly_chart(fig_dur, use_container_width=True)

    with col_r2:
        fig_tod = px.histogram(
            strength, x="hour", nbins=24,
            title="Session start time",
            labels={"hour": "Hour of day"},
            color_discrete_sequence=["#10b981"],
        )
        fig_tod.update_layout(bargap=0.05, xaxis=dict(tickmode="linear", dtick=2))
        st.plotly_chart(fig_tod, use_container_width=True)

    cal_df = strength[strength["calories"] > 0]
    if not cal_df.empty:
        fig_cal = px.scatter(
            cal_df, x="start", y="calories",
            title="Calories burned per session",
            labels={"start": "Date", "calories": "kcal"},
            trendline="lowess", trendline_color_override="#059669",
            color_discrete_sequence=["#10b981"],
        )
        st.plotly_chart(fig_cal, use_container_width=True)
