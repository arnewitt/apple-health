"""
Recovery & Readiness view.

Sections:
  1. Today's Readiness — composite score gauge (HRV + Sleep + Resting HR)
  2. HRV Trend — rolling baseline with personal status band
  3. Sleep Quality — nightly stage breakdown + duration trend
  4. Sleep → Next-day Run Performance — correlation analysis
  5. Apple Watch VO2max Trend — long-term aerobic fitness estimate
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from recovery_analytics import (
    correlation_summary,
    hrv_trend,
    readiness_score,
    sleep_performance_correlation,
)


def render(
    hrv_df: pd.DataFrame,
    sleep_df: pd.DataFrame,
    rhr_df: pd.DataFrame,
    vo2max_df: pd.DataFrame,
    runs_df: pd.DataFrame,
):
    st.subheader("Recovery & Readiness")

    has_hrv   = not hrv_df.empty
    has_sleep = not sleep_df.empty
    has_rhr   = not rhr_df.empty
    has_vo2   = not vo2max_df.empty
    has_runs  = not runs_df.empty

    if not has_hrv and not has_sleep and not has_rhr:
        st.info(
            "No recovery data found in your export. "
            "Recovery metrics require Apple Watch sleep tracking and heart-rate data. "
            "Make sure 'Heart Rate' and 'Sleep' are enabled on your Apple Watch."
        )
        return

    _section_readiness(hrv_df, sleep_df, rhr_df)
    st.divider()

    if has_hrv:
        _section_hrv(hrv_df)
        st.divider()

    if has_sleep:
        _section_sleep(sleep_df)
        st.divider()

    if has_sleep and has_runs:
        _section_sleep_performance(sleep_df, runs_df)
        st.divider()

    if has_vo2:
        _section_vo2max(vo2max_df)


# ── Section 1: Today's Readiness ─────────────────────────────────────────────

def _section_readiness(hrv_df, sleep_df, rhr_df):
    st.markdown("### 🟢 Today's Readiness")
    st.caption(
        "Composite score: **HRV** (40 pts) + **Sleep** (40 pts) + **Resting HR** (20 pts). "
        "≥ 75 = ready to train hard · 50–74 = moderate effort only · < 50 = prioritise recovery."
    )

    score_df = readiness_score(hrv_df, sleep_df, rhr_df)
    if score_df.empty:
        st.info("Not enough data to compute readiness score.")
        return

    latest = score_df.iloc[-1]
    score  = latest.get("readiness")
    label  = latest.get("readiness_label", "Unknown")
    color  = latest.get("readiness_color", "#9ca3af")

    col_gauge, col_metrics = st.columns([1, 2])

    with col_gauge:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score if pd.notna(score) else 0,
            title={"text": "Readiness Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0,  50], "color": "rgba(239,68,68,0.12)"},
                    {"range": [50, 75], "color": "rgba(245,158,11,0.12)"},
                    {"range": [75, 100], "color": "rgba(34,197,94,0.12)"},
                ],
                "threshold": {
                    "line": {"color": color, "width": 3},
                    "value": score if pd.notna(score) else 0,
                },
            },
            number={"font": {"size": 42, "color": color}},
        ))
        fig_gauge.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown(
            f"<div style='text-align:center;font-size:1.2em;font-weight:600;color:{color}'>{label}</div>",
            unsafe_allow_html=True,
        )

    with col_metrics:
        hrv_score   = latest.get("hrv_score")
        sleep_score = latest.get("sleep_score")
        rhr_score   = latest.get("rhr_score")

        c1, c2, c3 = st.columns(3)
        c1.metric(
            "HRV score", f"{hrv_score:.1f} / 40" if pd.notna(hrv_score) else "—",
            help="HRV today vs your 7-day mean. Above 20 = good recovery.",
        )
        c2.metric(
            "Sleep score", f"{sleep_score:.1f} / 40" if pd.notna(sleep_score) else "—",
            help="Total sleep hours vs 8 h target.",
        )
        c3.metric(
            "RHR score", f"{rhr_score:.1f} / 20" if pd.notna(rhr_score) else "—",
            help="Resting HR today vs your personal baseline. Lower RHR = better recovery.",
        )

        recent = score_df.dropna(subset=["readiness"]).tail(14)
        if len(recent) >= 2:
            fig_trend = go.Figure()
            fig_trend.add_scatter(
                x=recent["date"], y=recent["readiness"],
                mode="lines+markers",
                line=dict(color="#3b82f6", width=2),
                marker=dict(color=recent["readiness_color"].tolist(), size=8),
                name="Readiness",
            )
            for y0, y1, fc, label_txt in [
                (75, 100, "rgba(34,197,94,0.08)",  "High"),
                (50, 75,  "rgba(245,158,11,0.08)", "Moderate"),
                (0,  50,  "rgba(239,68,68,0.08)",  "Low"),
            ]:
                fig_trend.add_hrect(y0=y0, y1=y1, fillcolor=fc, line_width=0,
                                    annotation_text=label_txt, annotation_position="right")
            fig_trend.update_layout(
                title="Readiness — last 14 days",
                yaxis=dict(range=[0, 100], title="Score"),
                xaxis_title="Date", height=200,
                margin=dict(t=30, b=20, l=0, r=60),
            )
            st.plotly_chart(fig_trend, use_container_width=True)


# ── Section 2: HRV Trend ──────────────────────────────────────────────────────

def _section_hrv(hrv_df: pd.DataFrame):
    st.markdown("### 💓 HRV Trend")
    st.caption(
        "**HRV SDNN** is the gold-standard recovery biomarker — higher = better-recovered nervous system. "
        "The shaded band is your personal ±1 SD baseline. "
        "Points **above** the band → ready for intensity; **below** → prioritise rest (Plews et al. 2013)."
    )

    hrv = hrv_trend(hrv_df)

    col_l, col_r = st.columns([3, 1])

    with col_l:
        fig_hrv = go.Figure()

        # ±1 SD band (fill between)
        fig_hrv.add_traces([
            go.Scatter(
                x=hrv["date"], y=hrv["hrv_band_hi"],
                line=dict(color="rgba(0,0,0,0)"), showlegend=False, name="_hi",
            ),
            go.Scatter(
                x=hrv["date"], y=hrv["hrv_band_lo"],
                fill="tonexty", fillcolor="rgba(59,130,246,0.12)",
                line=dict(color="rgba(0,0,0,0)"), name="±1 SD band", showlegend=True,
            ),
        ])

        # 7-day rolling baseline
        fig_hrv.add_scatter(
            x=hrv["date"], y=hrv["hrv_7d_mean"],
            mode="lines", name="7-day baseline",
            line=dict(color="#3b82f6", width=1.5, dash="dash"),
        )

        # Daily points coloured by status
        status_colors = {"High": "#22c55e", "Normal": "#f59e0b", "Low": "#ef4444", "Unknown": "#9ca3af"}
        for status, color in status_colors.items():
            sub = hrv[hrv["hrv_status"] == status]
            if not sub.empty:
                fig_hrv.add_scatter(
                    x=sub["date"], y=sub["hrv_sdnn_ms"],
                    mode="markers", name=status,
                    marker=dict(color=color, size=7),
                )

        fig_hrv.update_layout(
            title="Daily HRV with personal baseline",
            yaxis_title="HRV SDNN (ms)", xaxis_title="Date",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_hrv, use_container_width=True)

    with col_r:
        status_counts = hrv["hrv_status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Days"]
        fig_pie = px.pie(
            status_counts, names="Status", values="Days",
            title="HRV status breakdown",
            color="Status",
            color_discrete_map={"High": "#22c55e", "Normal": "#f59e0b", "Low": "#ef4444", "Unknown": "#9ca3af"},
            hole=0.4,
        )
        fig_pie.update_layout(showlegend=True, height=280, margin=dict(t=40, b=0))
        st.plotly_chart(fig_pie, use_container_width=True)

        latest_hrv = hrv.iloc[-1]
        z = latest_hrv.get("hrv_z")
        status = latest_hrv.get("hrv_status", "Unknown")
        color = latest_hrv.get("hrv_color", "#9ca3af")
        interp = {
            "High":    "Above baseline — nervous system well recovered. Good day for intensity.",
            "Normal":  "Within normal range — train as planned.",
            "Low":     "Below baseline — consider easy or rest day.",
            "Unknown": "Insufficient baseline data yet.",
        }.get(status, "")

        z_str = f" (z = {z:.2f})" if pd.notna(z) else ""
        st.markdown("**Today's status:**")
        st.markdown(
            f"<span style='color:{color};font-weight:700;font-size:1.1em'>{status}</span>{z_str}",
            unsafe_allow_html=True,
        )
        st.caption(interp)


# ── Section 3: Sleep Quality ──────────────────────────────────────────────────

def _section_sleep(sleep_df: pd.DataFrame):
    st.markdown("### 😴 Sleep Quality")
    st.caption(
        "**Deep sleep** (N3) drives physical recovery and growth hormone release. "
        "**REM sleep** consolidates learning and emotional regulation. "
        "Targets: ≥ 8 h total · ≥ 15 % deep · ≥ 20 % REM."
    )

    col_l, col_r = st.columns([3, 1])

    with col_l:
        recent = sleep_df.tail(60).copy()
        recent["date_str"] = recent["sleep_date"].dt.strftime("%b %d")
        stage_cols = [c for c in ["Deep", "REM", "Core", "Awake"] if c in recent.columns]
        melted = recent.melt(
            id_vars=["sleep_date", "date_str"],
            value_vars=stage_cols,
            var_name="Stage", value_name="minutes",
        )
        stage_colors = {"Deep": "#1d4ed8", "REM": "#7c3aed", "Core": "#93c5fd", "Awake": "#fca5a5"}
        fig_stages = px.bar(
            melted, x="date_str", y="minutes", color="Stage",
            title="Nightly sleep stages (last 60 nights)",
            labels={"date_str": "Night", "minutes": "Duration (min)"},
            color_discrete_map=stage_colors,
            barmode="stack",
            category_orders={"Stage": ["Deep", "REM", "Core", "Awake"]},
        )
        fig_stages.update_layout(xaxis_tickangle=-45, legend_title="Stage")
        st.plotly_chart(fig_stages, use_container_width=True)

    with col_r:
        avg_h    = sleep_df["total_sleep_h"].mean()
        avg_deep = sleep_df["deep_pct"].mean()
        avg_rem  = sleep_df["rem_pct"].mean()

        st.metric("Avg sleep", f"{avg_h:.1f} h",
                  delta=f"{avg_h - 8:+.1f} h vs 8 h target",
                  delta_color="normal" if avg_h >= 7 else "inverse")
        st.metric("Avg deep", f"{avg_deep:.1f} %",
                  delta="✅ Good" if avg_deep >= 15 else "⚠️ Low",
                  delta_color="off")
        st.metric("Avg REM", f"{avg_rem:.1f} %",
                  delta="✅ Good" if avg_rem >= 20 else "⚠️ Low",
                  delta_color="off")

        if len(sleep_df) >= 8:
            rolling_h = sleep_df["total_sleep_h"].rolling(7, min_periods=3).mean()
            delta_h = rolling_h.iloc[-1] - rolling_h.iloc[-8]
            emoji = "📈" if delta_h > 0.2 else ("📉" if delta_h < -0.2 else "➡️")
            st.caption(f"7-day trend: {emoji} {delta_h:+.1f} h")

    # Duration line chart
    fig_dur = go.Figure()
    fig_dur.add_bar(
        x=sleep_df["sleep_date"], y=sleep_df["total_sleep_h"],
        name="Sleep", marker_color="#93c5fd", opacity=0.5,
    )
    rolling = sleep_df["total_sleep_h"].rolling(7, min_periods=3).mean()
    fig_dur.add_scatter(
        x=sleep_df["sleep_date"], y=rolling,
        name="7-day avg", line=dict(color="#1d4ed8", width=2.5), mode="lines",
    )
    fig_dur.add_hline(y=8, line=dict(color="#22c55e", dash="dot", width=1.5),
                      annotation_text="8 h target", annotation_position="right")
    fig_dur.add_hline(y=7, line=dict(color="#f59e0b", dash="dot", width=1),
                      annotation_text="7 h minimum", annotation_position="right")
    fig_dur.update_layout(
        title="Sleep duration over time",
        yaxis_title="Hours", xaxis_title="Date",
        hovermode="x unified",
    )
    st.plotly_chart(fig_dur, use_container_width=True)


# ── Section 4: Sleep → Performance correlation ────────────────────────────────

def _section_sleep_performance(sleep_df: pd.DataFrame, runs_df: pd.DataFrame):
    st.markdown("### 🔗 Sleep → Next-Day Run Performance")
    st.caption(
        "Does more sleep make you run faster the next day? "
        "Each point = one run; the night before is used as sleep input. "
        "A downward trend (lower pace = faster) with more sleep confirms the relationship."
    )

    corr_df = sleep_performance_correlation(sleep_df, runs_df)
    if corr_df.empty or len(corr_df) < 5:
        st.info("Need at least 5 runs with sleep data the night before. Keep collecting data!")
        return

    col_l, col_r = st.columns(2)

    with col_l:
        fig_sc = px.scatter(
            corr_df, x="total_sleep_h", y="pace_min_per_km",
            title="Sleep hours vs next-day pace",
            labels={"total_sleep_h": "Sleep (h)", "pace_min_per_km": "Pace (min/km)"},
            trendline="ols",
            trendline_color_override="#1d4ed8",
            color_discrete_sequence=["#3b82f6"],
            opacity=0.7,
        )
        fig_sc.update_yaxes(autorange="reversed",
                            title_text="Pace (min/km) — lower = faster")
        fig_sc.update_layout(height=330)
        st.plotly_chart(fig_sc, use_container_width=True)

        s = correlation_summary(corr_df, "total_sleep_h", "pace_min_per_km")
        if s:
            sig = "significant ✅" if s["p"] < 0.05 else "not significant"
            st.caption(
                f"Pearson r = **{s['r']:.2f}**, p = {s['p']:.3f} (n = {s['n']}) — {sig}. "
                "Negative r = more sleep → faster pace."
            )

    with col_r:
        deep_df = corr_df.dropna(subset=["deep_pct"])
        if len(deep_df) >= 5:
            fig_deep = px.scatter(
                deep_df, x="deep_pct", y="pace_min_per_km",
                title="Deep sleep % vs next-day pace",
                labels={"deep_pct": "Deep sleep (%)", "pace_min_per_km": "Pace (min/km)"},
                trendline="ols",
                trendline_color_override="#1d4ed8",
                color_discrete_sequence=["#7c3aed"],
                opacity=0.7,
            )
            fig_deep.update_yaxes(autorange="reversed",
                                  title_text="Pace (min/km) — lower = faster")
            fig_deep.update_layout(height=330)
            st.plotly_chart(fig_deep, use_container_width=True)

            s2 = correlation_summary(deep_df, "deep_pct", "pace_min_per_km")
            if s2:
                sig = "significant ✅" if s2["p"] < 0.05 else "not significant"
                st.caption(
                    f"Deep sleep ↔ pace: r = **{s2['r']:.2f}**, p = {s2['p']:.3f} (n = {s2['n']}) — {sig}."
                )
        else:
            st.info("Not enough deep-sleep data points for correlation.")


# ── Section 5: VO2max Trend ───────────────────────────────────────────────────

def _section_vo2max(vo2max_df: pd.DataFrame):
    st.markdown("### 🫁 Apple Watch VO2max Trend")
    st.caption(
        "VO2max is the maximum oxygen uptake per kg body weight — "
        "the single best predictor of long-term cardiovascular health and longevity (Myers et al. 2002). "
        "Apple Watch estimates it from outdoor runs using GPS speed + HR. "
        "Focus on the **30-day trend**, not individual measurements."
    )

    fig = go.Figure()
    fig.add_scatter(
        x=vo2max_df["date"], y=vo2max_df["vo2max_ml_kg_min"],
        mode="markers", name="Daily estimate",
        marker=dict(color="#0891b2", size=5, opacity=0.6),
    )
    rolling = vo2max_df["vo2max_ml_kg_min"].rolling(30, min_periods=5).mean()
    fig.add_scatter(
        x=vo2max_df["date"], y=rolling,
        mode="lines", name="30-day avg",
        line=dict(color="#164e63", width=2.5),
    )

    # Reference bands (ACSM fitness classifications, approximate for 30–40-year-olds)
    for lo, hi, label, fill in [
        (55, 75, "Elite",      "rgba(124,58,237,0.06)"),
        (45, 55, "Excellent",  "rgba(34,197,94,0.06)"),
        (38, 45, "Good",       "rgba(59,130,246,0.06)"),
        (30, 38, "Average",    "rgba(245,158,11,0.06)"),
        (0,  30, "Below avg",  "rgba(239,68,68,0.06)"),
    ]:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=fill, line_width=0,
                      annotation_text=label, annotation_position="right")

    fig.update_layout(
        title="VO2max trend (Apple Watch estimate)",
        yaxis_title="VO2max (ml/kg/min)", xaxis_title="Date",
        hovermode="x unified",
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True)

    latest = float(vo2max_df["vo2max_ml_kg_min"].iloc[-1])
    peak   = float(vo2max_df["vo2max_ml_kg_min"].max())
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest VO2max", f"{latest:.1f} ml/kg/min")
    c2.metric("All-time peak", f"{peak:.1f} ml/kg/min")
    if len(vo2max_df) >= 30:
        ago = float(vo2max_df["vo2max_ml_kg_min"].iloc[-30])
        c3.metric("Change (30 days)", f"{latest - ago:+.1f}")
    else:
        c3.metric("Change (30 days)", "—", help="Need at least 30 days of data.")
