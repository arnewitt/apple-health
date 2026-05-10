import plotly.express as px
import streamlit as st

from utils.formatters import fmt_dist, fmt_dur, week_label


def render(df):
    st.subheader("Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Workouts", f"{len(df):,}")
    c2.metric("Total time", fmt_dur(df["duration_min"].sum()))
    c3.metric("Total distance", fmt_dist(df["distance_km"].sum()))
    c4.metric("Total calories", f"{df['calories'].sum():,.0f} kcal")

    st.divider()

    # Weekly volume by activity
    weekly = (
        df.groupby(["week", "activity"])["duration_min"]
        .sum()
        .reset_index()
    )
    weekly["week_label"] = weekly["week"].apply(week_label)
    weekly["week_ts"] = weekly["week"].apply(lambda p: p.start_time)
    weekly = weekly.sort_values("week_ts")

    fig = px.bar(
        weekly,
        x="week_label",
        y="duration_min",
        color="activity",
        title="Weekly training volume",
        labels={"duration_min": "Minutes", "week_label": "Week", "activity": "Activity"},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(xaxis_tickangle=-45, legend_title="Activity", bargap=0.15)
    st.plotly_chart(fig, use_container_width=True)

    col_l, col_r = st.columns(2)

    with col_l:
        counts = df["activity"].value_counts().reset_index()
        counts.columns = ["activity", "count"]
        fig_pie = px.pie(
            counts,
            names="activity",
            values="count",
            title="Workout type distribution",
            color_discrete_sequence=px.colors.qualitative.Set2,
            hole=0.4,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(showlegend=False)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_r:
        fig_hour = px.histogram(
            df,
            x="hour",
            nbins=24,
            title="Workout start time",
            labels={"hour": "Hour of day"},
            color_discrete_sequence=["#6366f1"],
        )
        fig_hour.update_layout(bargap=0.05, xaxis=dict(tickmode="linear", dtick=2))
        st.plotly_chart(fig_hour, use_container_width=True)

    st.subheader("Recent workouts")
    recent = df.sort_values("start", ascending=False).head(20).copy()
    recent["Date"] = recent["start"].dt.strftime("%Y-%m-%d")
    recent["Time"] = recent["start"].dt.strftime("%H:%M")
    recent["Duration"] = recent["duration_min"].apply(fmt_dur)
    recent["Distance"] = recent["distance_km"].apply(lambda x: fmt_dist(x) if x > 0 else "—")
    recent["Calories"] = recent["calories"].apply(lambda x: f"{x:.0f} kcal" if x > 0 else "—")
    recent["Avg HR"] = recent["hr_avg"].apply(lambda x: f"{x:.0f} bpm" if x and x > 0 else "—")
    st.dataframe(
        recent[["Date", "Time", "activity", "Duration", "Distance", "Calories", "Avg HR"]].rename(
            columns={"activity": "Activity"}
        ),
        use_container_width=True,
        hide_index=True,
    )
