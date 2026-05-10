"""
Running analytics view.

Sections (each answers a specific athlete question):
  1. Runner Profile — settings & HR parameter configuration
  2. Current Status — where am I today? (CTL / ATL / TSB / ACWR / VDOT)
  3. Fitness & Fatigue — the Performance Management Chart over time
  4. Injury Risk Monitor — ACWR, ramp rate, monotony
  5. Aerobic Fitness — efficiency factor trend, HR zone distribution
  6. Zone 2 Tracking — weekly low-intensity aerobic base hours
  7. Biomechanics — cadence, ground contact, vertical oscillation, power
  8. Race Performance — VDOT trend, race time predictions, personal records
  9. Training Habits — effort distribution, weekly volume, pace spread
  10. Run Log — full sortable run table
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import running_analytics as ra
from utils.formatters import fmt_dist, fmt_dur, fmt_pace, fmt_race_time, week_label

# ── colour constants ──────────────────────────────────────────────────────────
_C_CTL = "#3b82f6"   # blue
_C_ATL = "#ef4444"   # red
_C_TSB_POS = "rgba(34,197,94,0.35)"
_C_TSB_NEG = "rgba(239,68,68,0.35)"
_C_ACWR = "#1e293b"


def _hr_data_pct(runs: pd.DataFrame) -> float:
    return runs["hr_avg"].notna().mean() * 100


# ── Runner Profile settings ───────────────────────────────────────────────────

def _settings(runs_all: pd.DataFrame) -> tuple[int, str, float, float, float]:
    """Render settings expander; return (age, gender, hr_max, hr_rest, threshold_pace)."""
    params = ra.auto_hr_params(runs_all)

    # Initialise session state defaults only once
    defaults = {
        "ra_age":      30,
        "ra_gender":   "male",
        "ra_hr_max":   int(round(params["hr_max"])),
        "ra_hr_rest":  int(round(params["hr_rest"])),
        "ra_lt_pace":  round(params["threshold_pace"], 1),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    with st.expander("⚙️ Runner Profile — click to configure", expanded=False):
        st.caption(
            "These values drive the TRIMP, CTL/ATL, and HR zone calculations. "
            "Auto-estimated from your data — adjust if you know your exact numbers."
        )
        col1, col2, col3, col4, col5 = st.columns(5)
        age = col1.number_input("Age", 15, 80, st.session_state["ra_age"],
                                key="ra_age", help="Used for Tanaka HRmax estimate (208 − 0.7 × age).")
        gender = col2.selectbox("Gender", ["male", "female"],
                                index=0 if st.session_state["ra_gender"] == "male" else 1,
                                key="ra_gender",
                                help="Affects the TRIMP gender coefficient (Banister 1991).")
        hr_max = col3.number_input("Max HR (bpm)", 140, 220, st.session_state["ra_hr_max"],
                                   key="ra_hr_max",
                                   help="Measured max HR from an all-out effort. Auto-estimated from your highest recorded HR.")
        hr_rest = col4.number_input("Resting HR (bpm)", 30, 90, st.session_state["ra_hr_rest"],
                                    key="ra_hr_rest",
                                    help="Morning resting HR. Lower = better aerobic fitness. Auto-estimated from your data.")
        lt_pace = col5.number_input("LT Pace (min/km)", 3.0, 10.0, st.session_state["ra_lt_pace"],
                                    step=0.1, key="ra_lt_pace",
                                    help="Lactate Threshold pace ≈ your best ~60-min race pace. Used for effort classification when HR is absent.")

        if st.button("↺ Reset to auto-estimates"):
            for k, v in defaults.items():
                st.session_state[k] = v
            st.rerun()

        st.caption(
            f"Auto-estimates from your data — "
            f"HRmax: {params['hr_max']:.0f} bpm · "
            f"HRrest: {params['hr_rest']:.0f} bpm · "
            f"LT pace: {fmt_pace(params['threshold_pace'])}"
        )

    return (
        st.session_state["ra_age"],
        st.session_state["ra_gender"],
        float(st.session_state["ra_hr_max"]),
        float(st.session_state["ra_hr_rest"]),
        float(st.session_state["ra_lt_pace"]),
    )


# ── Section renderers ─────────────────────────────────────────────────────────

def _section_current_status(pmc: pd.DataFrame, vdot_series: pd.DataFrame):
    st.markdown("### 📊 Current Status")
    st.caption("A snapshot of your fitness, fatigue, and form right now.")

    today = pmc.iloc[-1]
    ctl = today["ctl"]
    atl = today["atl"]
    tsb = today["tsb"]
    acwr = today["acwr"]

    tsb_color = "normal" if abs(tsb) < 15 else ("inverse" if tsb < -30 else "off")
    acwr_label = (
        "🟢 Optimal" if 0.8 <= acwr <= 1.3
        else ("🟡 Caution" if acwr <= 1.5
        else ("🔴 High risk" if acwr > 1.5
        else "⚪ Low load"))
    ) if pd.notna(acwr) else "—"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Fitness (CTL)", f"{ctl:.1f}",
              help="Chronic Training Load — 42-day rolling average of daily training stress. Think of it as your fitness bank balance.")
    c2.metric("Fatigue (ATL)", f"{atl:.1f}",
              help="Acute Training Load — 7-day rolling average. How tired are you from recent training?")

    delta_tsb = f"{tsb:+.1f}"
    c3.metric("Form (TSB)", f"{tsb:.1f}", delta=delta_tsb,
              delta_color=tsb_color,
              help="Training Stress Balance = CTL − ATL. Positive = fresh, negative = fatigued. Race sweet spot: +5 to +25.")
    c4.metric("Injury Risk (ACWR)", acwr_label,
              help="Acute:Chronic Workload Ratio. Green zone 0.8–1.3 = train safely. Above 1.5 = high injury risk (Gabbett 2016).")

    if not vdot_series.empty:
        recent_vdot = vdot_series["vdot_peak_90d"].iloc[-1]
        cat_label, cat_color = ra.fitness_category(recent_vdot)
        c5.metric("VDOT (90-day)", f"{recent_vdot:.1f}",
                  help=f"Jack Daniels VDOT — your aerobic fitness score. Category: {cat_label}. Ranges: Novice <30, Beginner 30–40, Intermediate 40–50, Advanced 50–60, Sub-Elite 60–70, Elite 70+.")
    else:
        c5.metric("VDOT", "—", help="Need ≥3 km runs with pace data.")

    # TSB interpretation
    if tsb < -30:
        st.warning("**Overreaching zone** — TSB below −30. Consider mandatory rest or easy days to avoid overtraining.")
    elif tsb < -10:
        st.info("**Building phase** — healthy training fatigue. You're accumulating fitness.")
    elif tsb > 25:
        st.success("**Peak form** — TSB above +25. Ideal time to race or run a time trial.")


def _section_pmc(pmc: pd.DataFrame):
    st.markdown("### 📈 Fitness & Fatigue Over Time")
    st.caption(
        "**CTL (blue)** = fitness built over 6 weeks. "
        "**ATL (red)** = fatigue from the last 7 days. "
        "**TSB (green/red area)** = form = CTL − ATL. "
        "Green area → fresh, red area → fatigued."
    )

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.60, 0.40],
        vertical_spacing=0.06,
        subplot_titles=("Fitness (CTL) vs Fatigue (ATL)", "Form (TSB)"),
    )

    fig.add_trace(go.Scatter(
        x=pmc["date"], y=pmc["ctl"], name="Fitness (CTL)",
        line=dict(color=_C_CTL, width=2.5), mode="lines",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=pmc["date"], y=pmc["atl"], name="Fatigue (ATL)",
        line=dict(color=_C_ATL, width=2, dash="dot"), mode="lines",
    ), row=1, col=1)

    # TSB filled area — split positive / negative
    pos = pmc["tsb"].clip(lower=0)
    neg = pmc["tsb"].clip(upper=0)
    fig.add_trace(go.Scatter(
        x=pmc["date"], y=pos, fill="tozeroy",
        fillcolor=_C_TSB_POS, line=dict(color="rgba(0,0,0,0)"),
        name="Fresh", showlegend=True,
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=pmc["date"], y=neg, fill="tozeroy",
        fillcolor=_C_TSB_NEG, line=dict(color="rgba(0,0,0,0)"),
        name="Fatigued", showlegend=True,
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=pmc["date"], y=pmc["tsb"], name="Form (TSB)",
        line=dict(color="#374151", width=1.5), mode="lines", showlegend=False,
    ), row=2, col=1)

    # Reference lines on TSB
    for y_val, color, label in [(-30, "#ef4444", "Overreaching"), (0, "#9ca3af", ""), (25, "#22c55e", "Peak form")]:
        fig.add_hline(y=y_val, line=dict(color=color, dash="dot", width=1),
                      annotation_text=label, annotation_position="right",
                      row=2, col=1)

    fig.update_layout(height=480, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_yaxes(title_text="Load (TRIMP)", row=1, col=1)
    fig.update_yaxes(title_text="TSB", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)


def _section_injury_risk(pmc: pd.DataFrame, weekly: pd.DataFrame, mono: pd.DataFrame):
    st.markdown("### 🚦 Injury Risk Monitor")
    st.caption(
        "Three independent risk signals. "
        "**ACWR** tracks whether you're ramping load too quickly week over week. "
        "**Ramp rate** shows the raw weekly km change. "
        "**Monotony** flags whether all your runs feel the same (variety prevents overuse)."
    )

    col_l, col_r = st.columns(2)

    with col_l:
        fig_acwr = go.Figure()
        # Coloured reference bands
        fig_acwr.add_hrect(y0=0, y1=0.8, fillcolor="rgba(156,163,175,0.15)", line_width=0,
                           annotation_text="Under-trained", annotation_position="right")
        fig_acwr.add_hrect(y0=0.8, y1=1.3, fillcolor="rgba(34,197,94,0.15)", line_width=0,
                           annotation_text="Sweet spot", annotation_position="right")
        fig_acwr.add_hrect(y0=1.3, y1=1.5, fillcolor="rgba(251,191,36,0.20)", line_width=0,
                           annotation_text="Caution", annotation_position="right")
        fig_acwr.add_hrect(y0=1.5, y1=3.0, fillcolor="rgba(239,68,68,0.20)", line_width=0,
                           annotation_text="High risk", annotation_position="right")

        fig_acwr.add_scatter(x=pmc["date"], y=pmc["acwr"], mode="lines",
                              line=dict(color=_C_ACWR, width=2), name="ACWR")
        fig_acwr.update_layout(title="Acute:Chronic Workload Ratio",
                                yaxis=dict(range=[0, min(pmc["acwr"].dropna().max() * 1.2, 3.0)],
                                           title="ACWR"),
                                xaxis_title="Date", hovermode="x")
        st.plotly_chart(fig_acwr, use_container_width=True)

    with col_r:
        ramp = weekly.dropna(subset=["km_ramp_pct"]).copy()
        ramp["color"] = ramp["km_ramp_pct"].apply(
            lambda x: "#ef4444" if x > 30 else ("#fbbf24" if x > 10 else "#4ade80")
        )
        fig_ramp = go.Figure(go.Bar(
            x=ramp["week_label"],
            y=ramp["km_ramp_pct"],
            marker_color=ramp["color"],
            name="Weekly km change %",
        ))
        fig_ramp.add_hline(y=10, line=dict(color="#fbbf24", dash="dash", width=1.5),
                            annotation_text="+10% guideline", annotation_position="right")
        fig_ramp.add_hline(y=30, line=dict(color="#ef4444", dash="dash", width=1.5),
                            annotation_text="+30% danger", annotation_position="right")
        fig_ramp.update_layout(title="Weekly km ramp rate",
                                yaxis_title="Change (%)", xaxis_tickangle=-45)
        st.plotly_chart(fig_ramp, use_container_width=True)

    # Monotony
    mono_valid = mono.dropna(subset=["monotony"])
    if not mono_valid.empty:
        fig_mono = go.Figure(go.Bar(
            x=mono_valid["week_label"],
            y=mono_valid["monotony"],
            marker_color=mono_valid["monotony"].apply(
                lambda x: "#ef4444" if x > 2.0 else ("#fbbf24" if x > 1.5 else "#4ade80")
            ),
        ))
        fig_mono.add_hline(y=2.0, line=dict(color="#ef4444", dash="dot", width=1.5),
                            annotation_text="Overtraining risk (> 2.0)", annotation_position="right")
        fig_mono.update_layout(
            title="Training Monotony — variety in your week",
            yaxis_title="Monotony index",
            xaxis_tickangle=-45,
        )
        with st.expander("Monotony index (click to expand)", expanded=False):
            st.caption("Monotony = mean daily load ÷ std dev. A value above 2.0 means your training is too uniform — add variation or rest days.")
            st.plotly_chart(fig_mono, use_container_width=True)


def _section_aerobic_fitness(ef_df: pd.DataFrame, runs: pd.DataFrame, hr_max: float):
    st.markdown("### 💚 Aerobic Fitness Trend")

    hr_pct = _hr_data_pct(runs)
    if hr_pct < 30:
        st.warning(f"Only {hr_pct:.0f}% of runs have heart rate data. "
                   "Enable 'Heart Rate' in your Apple Watch workout settings for richer analysis.")

    col_l, col_r = st.columns(2)

    with col_l:
        st.caption(
            "**Aerobic Efficiency Factor (EF)** = speed (m/min) ÷ avg HR. "
            "A rising trend means you're running faster at the same heart rate — "
            "a direct sign of improving aerobic fitness."
        )
        ef_valid = ef_df.dropna(subset=["ef"])
        if not ef_valid.empty:
            trend = ra.ef_trend(ef_valid)
            direction = trend["direction"] if trend else "Insufficient data"
            color_map = {"Improving": "#22c55e", "Declining": "#ef4444", "Stable": "#f59e0b"}
            badge_color = color_map.get(direction, "#9ca3af")

            st.markdown(
                f"Trend: **:{badge_color.lstrip('#')}[{direction}]**" if False
                else f"**EF trend: {direction}**"
            )

            fig_ef = px.scatter(
                ef_valid, x="start", y="ef", color="effort",
                title="Efficiency Factor over time",
                labels={"start": "Date", "ef": "EF (m/min per bpm)", "effort": "Effort"},
                trendline="lowess",
                trendline_color_override="#1e293b",
                color_discrete_map=ra.EFFORT_COLORS,
                opacity=0.7,
            )
            fig_ef.update_layout(legend_title="Effort")
            st.plotly_chart(fig_ef, use_container_width=True)
        else:
            st.info("No heart rate data available for Efficiency Factor analysis.")

    with col_r:
        st.caption(
            "**HR Zone Distribution** — the ideal training split is ~80% easy (Z1–Z2) "
            "and ~20% hard (Z4–Z5). Heavy Z3 training is the 'grey zone' — "
            "too hard for easy-day benefits, too easy for adaptation."
        )
        hr_runs = runs.dropna(subset=["hr_avg"])
        if not hr_runs.empty:
            hr_runs = hr_runs.copy()
            hr_runs["zone"] = hr_runs["hr_avg"].apply(lambda h: ra.assign_zone(h, hr_max))
            zone_stats = (
                hr_runs.groupby("zone")
                .agg(runs=("duration_min", "count"), total_min=("duration_min", "sum"))
                .reset_index()
            )
            zone_order = [z[0] for z in ra.ZONE_DEFS] + ["Unknown"]
            zone_stats["zone"] = pd.Categorical(zone_stats["zone"], categories=zone_order, ordered=True)
            zone_stats = zone_stats.sort_values("zone")
            zone_color_map = {z[0]: z[3] for z in ra.ZONE_DEFS}

            fig_zones = px.bar(
                zone_stats, x="zone", y="runs",
                title="Runs by HR Zone",
                labels={"zone": "Zone", "runs": "Number of runs"},
                color="zone",
                color_discrete_map=zone_color_map,
            )
            fig_zones.update_layout(showlegend=False)
            st.plotly_chart(fig_zones, use_container_width=True)

            # Zone time share
            total_min = zone_stats["total_min"].sum()
            zone_stats["pct"] = zone_stats["total_min"] / total_min * 100
            easy_pct = zone_stats[zone_stats["zone"].isin(["Z1 Recovery", "Z2 Easy"])]["pct"].sum()
            hard_pct = zone_stats[zone_stats["zone"].isin(["Z4 Threshold", "Z5 VO2max"])]["pct"].sum()
            if easy_pct > 0:
                status = "✅ Good polarisation" if easy_pct >= 70 else "⚠️ Consider more easy running"
                st.caption(f"Easy (Z1–Z2): **{easy_pct:.0f}%** · Hard (Z4–Z5): **{hard_pct:.0f}%** — {status}")
        else:
            st.info("No heart rate data available for zone analysis.")


def _section_race_performance(vdot_series: pd.DataFrame, runs_all: pd.DataFrame):
    st.markdown("### 🏆 Race Performance & VDOT")

    if vdot_series.empty:
        st.info("Need runs ≥ 3 km with recorded pace to estimate VDOT.")
        return

    current_vdot = vdot_series["vdot_peak_90d"].iloc[-1]
    cat_label, _ = ra.fitness_category(current_vdot)

    st.caption(
        f"**VDOT** is Jack Daniels' aerobic fitness score derived from your race-equivalent paces. "
        f"Your current 90-day peak: **{current_vdot:.1f}** ({cat_label}). "
        "Use the race predictions to set targets — they're physiologically calibrated, not guesses."
    )

    # VDOT trend chart
    fig_vdot = go.Figure()
    fig_vdot.add_scatter(
        x=vdot_series["start"], y=vdot_series["vdot"],
        mode="markers", name="Run VDOT",
        marker=dict(color="#cbd5e1", size=5, opacity=0.6),
    )
    fig_vdot.add_scatter(
        x=vdot_series["start"], y=vdot_series["vdot_peak_90d"],
        mode="lines", name="90-day peak",
        line=dict(color=_C_CTL, width=2.5),
    )
    fig_vdot.add_scatter(
        x=vdot_series["start"], y=vdot_series["vdot_peak_alltime"],
        mode="lines", name="All-time peak",
        line=dict(color="#f59e0b", width=1.5, dash="dot"),
    )
    # Fitness category bands
    for thresh, label, color in ra.VDOT_CATEGORIES:
        fig_vdot.add_hline(y=thresh, line=dict(color=color, width=0.8, dash="dot"),
                            annotation_text=label, annotation_position="right")
    fig_vdot.update_layout(
        title="VDOT trend — aerobic fitness over time",
        yaxis_title="VDOT", xaxis_title="Date",
        hovermode="x unified", legend=dict(orientation="h"),
    )
    st.plotly_chart(fig_vdot, use_container_width=True)

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("**Predicted race times** (based on current VDOT)")
        pred_df = ra.race_predictions(current_vdot)
        st.dataframe(pred_df, use_container_width=True, hide_index=True)
        st.caption("These reflect your current fitness — not peak potential. Train smart to lower them.")

    with col_r:
        st.markdown("**Personal Records**")
        prs = ra.personal_records(runs_all)
        pr_rows = []

        if "5K" in prs:
            pr_rows.append({"Effort": "Best 5K", "Time": fmt_race_time(prs["5K"]["time_min"]),
                            "Pace": fmt_pace(prs["5K"]["pace"]), "Date": str(prs["5K"]["date"])})
        if "10K" in prs:
            pr_rows.append({"Effort": "Best 10K", "Time": fmt_race_time(prs["10K"]["time_min"]),
                            "Pace": fmt_pace(prs["10K"]["pace"]), "Date": str(prs["10K"]["date"])})
        if "HM" in prs:
            pr_rows.append({"Effort": "Best Half Marathon", "Time": fmt_race_time(prs["HM"]["time_min"]),
                            "Pace": fmt_pace(prs["HM"]["pace"]), "Date": str(prs["HM"]["date"])})
        if "Marathon" in prs:
            pr_rows.append({"Effort": "Best Marathon", "Time": fmt_race_time(prs["Marathon"]["time_min"]),
                            "Pace": fmt_pace(prs["Marathon"]["pace"]), "Date": str(prs["Marathon"]["date"])})
        if "best_pace" in prs:
            pr_rows.append({"Effort": "Fastest pace", "Time": "—",
                            "Pace": fmt_pace(prs["best_pace"]["pace"]),
                            "Date": str(prs["best_pace"]["date"])})
        if "longest" in prs:
            pr_rows.append({"Effort": "Longest run", "Time": fmt_dur(prs["longest"]["duration_min"]),
                            "Pace": fmt_dist(prs["longest"]["km"]), "Date": str(prs["longest"]["date"])})
        if "best_week" in prs:
            pr_rows.append({"Effort": "Best week", "Time": "—",
                            "Pace": fmt_dist(prs["best_week"]["km"]),
                            "Date": str(prs["best_week"]["week"])})
        if "max_streak" in prs:
            pr_rows.append({"Effort": "Longest streak", "Time": "—",
                            "Pace": f"{prs['max_streak']} days", "Date": "—"})

        if pr_rows:
            st.dataframe(pd.DataFrame(pr_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No personal records found yet.")


def _section_training_habits(weekly: pd.DataFrame, runs: pd.DataFrame):
    st.markdown("### 📅 Training Habits")
    st.caption(
        "How you distribute your effort determines long-term progress. "
        "Research supports **80/20 training**: ~80% easy, ~20% hard. "
        "The pace histogram reveals if your runs are truly easy or stuck in the 'grey zone'."
    )

    col_l, col_r = st.columns(2)

    with col_l:
        # Weekly km stacked by effort
        effort_weekly = weekly.melt(
            id_vars=["week_label"],
            value_vars=["easy", "moderate", "hard"],
            var_name="effort", value_name="n_runs",
        )
        effort_weekly["effort"] = effort_weekly["effort"].str.capitalize()
        fig_eff = px.bar(
            effort_weekly, x="week_label", y="n_runs", color="effort",
            title="Weekly runs by effort level",
            labels={"week_label": "Week", "n_runs": "Runs", "effort": "Effort"},
            color_discrete_map=ra.EFFORT_COLORS,
            barmode="stack",
        )
        fig_eff.update_layout(xaxis_tickangle=-45, legend_title="Effort")
        st.plotly_chart(fig_eff, use_container_width=True)

    with col_r:
        # Pace distribution histogram with zone shading
        pace_df = runs.dropna(subset=["pace_min_per_km"])
        pace_df = pace_df[pace_df["pace_min_per_km"].between(3, 12)]
        if not pace_df.empty:
            fig_pace_hist = px.histogram(
                pace_df, x="pace_min_per_km", nbins=30,
                title="Pace distribution",
                labels={"pace_min_per_km": "Pace (min/km)"},
                color_discrete_sequence=["#3b82f6"],
            )
            fig_pace_hist.update_layout(bargap=0.05)
            st.plotly_chart(fig_pace_hist, use_container_width=True)

    # Weekly km with rolling average
    fig_km = go.Figure()
    fig_km.add_bar(x=weekly["week_label"], y=weekly["total_km"],
                   name="Weekly km", marker_color="#3b82f6", opacity=0.6)
    rolling_km = weekly["total_km"].rolling(4, min_periods=1).mean()
    fig_km.add_scatter(x=weekly["week_label"], y=rolling_km,
                       name="4-week avg", line=dict(color="#1d4ed8", width=2), mode="lines")
    fig_km.update_layout(
        title="Weekly running distance with 4-week average",
        xaxis_title="Week", yaxis_title="km", xaxis_tickangle=-45,
    )
    st.plotly_chart(fig_km, use_container_width=True)


def _section_zone2(runs: pd.DataFrame, hr_max: float):
    st.markdown("### 💚 Zone 2 Training Base")
    st.caption(
        "Zone 2 (60–70 % HRmax) is the aerobic engine room — the intensity where mitochondrial "
        "density, fat oxidation, and cardiovascular efficiency are maximised. "
        "**Research target: ≥ 3 h per week** for meaningful adaptation (Seiler 2010). "
        "80 % of elite runners' training volume sits here."
    )

    hr_runs = runs.dropna(subset=["hr_avg"])
    if hr_runs.empty:
        st.info("No heart rate data available for Zone 2 tracking. Enable HR recording on Apple Watch.")
        return

    hr_runs = hr_runs.copy()
    z2_lo = hr_max * 0.60
    z2_hi = hr_max * 0.70
    hr_runs["in_z2"] = (hr_runs["hr_avg"] >= z2_lo) & (hr_runs["hr_avg"] < z2_hi)
    hr_runs["week"] = hr_runs["start"].dt.to_period("W")
    hr_runs["week_label"] = hr_runs["week"].apply(lambda p: p.start_time.strftime("%b %d"))

    weekly_z2 = (
        hr_runs.groupby(["week", "week_label"])
        .apply(lambda g: g.loc[g["in_z2"], "duration_min"].sum() / 60, include_groups=False)
        .reset_index(name="z2_hours")
        .sort_values("week")
    )

    col_l, col_r = st.columns([3, 1])

    with col_l:
        colors = weekly_z2["z2_hours"].apply(
            lambda h: "#22c55e" if h >= 3 else ("#f59e0b" if h >= 1.5 else "#ef4444")
        )
        fig_z2 = go.Figure(go.Bar(
            x=weekly_z2["week_label"],
            y=weekly_z2["z2_hours"],
            marker_color=colors.tolist(),
            name="Zone 2 hours",
        ))
        fig_z2.add_hline(y=3, line=dict(color="#22c55e", dash="dot", width=2),
                         annotation_text="3 h target", annotation_position="right")
        fig_z2.add_hline(y=1.5, line=dict(color="#f59e0b", dash="dot", width=1),
                         annotation_text="1.5 h minimum", annotation_position="right")
        fig_z2.update_layout(
            title="Weekly Zone 2 hours",
            yaxis_title="Hours in Z2", xaxis_tickangle=-45,
        )
        st.plotly_chart(fig_z2, use_container_width=True)

    with col_r:
        avg_z2 = weekly_z2["z2_hours"].mean()
        weeks_at_target = (weekly_z2["z2_hours"] >= 3).sum()
        pct_target = weeks_at_target / len(weekly_z2) * 100 if len(weekly_z2) > 0 else 0

        st.metric("Avg Z2/week", f"{avg_z2:.1f} h",
                  delta="✅ On target" if avg_z2 >= 3 else f"{3 - avg_z2:.1f} h below target",
                  delta_color="off")
        st.metric("Weeks at target", f"{weeks_at_target} / {len(weekly_z2)}",
                  delta=f"{pct_target:.0f}% of weeks ≥ 3 h",
                  delta_color="off")
        st.caption(
            "Zone 2 = HR between "
            f"{z2_lo:.0f}–{z2_hi:.0f} bpm "
            f"({hr_max:.0f} bpm HRmax × 60–70%)"
        )


def _section_biomechanics(runs: pd.DataFrame):
    st.markdown("### 🦿 Running Biomechanics")
    st.caption(
        "Apple Watch tracks running form mechanics from watchOS 9+. "
        "These metrics reveal **how** you run, not just how far or fast. "
        "Improving form reduces injury risk and improves economy."
    )

    bio_cols = ["cadence_spm", "gct_ms", "vo_cm", "stride_m", "power_w"]
    has_bio = {c: (c in runs.columns and runs[c].notna().any()) for c in bio_cols}

    if not any(has_bio.values()):
        st.info(
            "No biomechanics data found. This requires Apple Watch Series 8+ or Ultra "
            "with watchOS 9+ running outdoors."
        )
        return

    bio_runs = runs.dropna(subset=[c for c in bio_cols if has_bio[c]], how="all").copy()
    if bio_runs.empty:
        st.info("No biomechanics data in the selected range.")
        return

    # Layout: cadence + GCT on top, VO + stride on bottom
    metrics_to_show = [
        ("cadence_spm", "Cadence (steps/min)", "#3b82f6",
         "Target: 170–180 spm. Low cadence → overstriding → higher injury risk."),
        ("gct_ms", "Ground Contact Time (ms)", "#ef4444",
         "Target: 160–200 ms. Lower = faster turnover, better economy. Elite runners: ~160–180 ms."),
        ("vo_cm", "Vertical Oscillation (cm)", "#f59e0b",
         "Target: 6–8 cm. Less bounce = more energy going forward. High VO wastes metabolic cost."),
        ("stride_m", "Stride Length (m)", "#22c55e",
         "Longer strides at the same cadence = more speed. Increases naturally as fitness improves."),
    ]

    if has_bio["power_w"]:
        metrics_to_show.append((
            "power_w", "Running Power (W)", "#7c3aed",
            "Running power (Stryd model approximation). Consistent power at lower HR over time = improving efficiency.",
        ))

    cols = st.columns(2)
    for i, (col_name, label, color, caption) in enumerate(metrics_to_show):
        if not has_bio.get(col_name):
            continue
        chart_col = cols[i % 2]
        with chart_col:
            sub = bio_runs.dropna(subset=[col_name])
            if sub.empty:
                continue
            fig = go.Figure()
            fig.add_scatter(
                x=sub["start"], y=sub[col_name],
                mode="markers", name=label,
                marker=dict(color=color, size=5, opacity=0.6),
            )
            # LOWESS trend line if enough points
            if len(sub) >= 8:
                tl_fig = px.scatter(sub, x="start", y=col_name, trendline="lowess")
                tl = tl_fig.data[-1]
                fig.add_scatter(x=tl.x, y=tl.y, mode="lines",
                                line=dict(color="#1e293b", width=2), name="trend", showlegend=False)
            fig.update_layout(
                title=label, yaxis_title=label,
                xaxis_title="Date", height=280,
                margin=dict(t=40, b=20),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(caption)


def _section_run_log(runs: pd.DataFrame, hr_max: float, threshold_pace: float):
    st.markdown("### 📋 Run Log")

    ef_df = ra.compute_ef(runs, hr_max, threshold_pace)

    display = ef_df.sort_values("start", ascending=False).copy()
    display["Date"] = display["start"].dt.strftime("%Y-%m-%d")
    display["Distance"] = display["distance_km"].apply(fmt_dist)
    display["Duration"] = display["duration_min"].apply(fmt_dur)
    display["Pace"] = display["pace_min_per_km"].apply(fmt_pace)
    display["Avg HR"] = display["hr_avg"].apply(lambda x: f"{x:.0f} bpm" if pd.notna(x) else "—")
    display["Zone"] = display["hr_avg"].apply(lambda x: ra.assign_zone(x, hr_max))
    display["Effort"] = display["effort"]
    display["Elevation"] = display["elevation_m"].apply(lambda x: f"{x:.0f} m" if pd.notna(x) else "—")
    display["EF"] = display["ef"].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "—")
    display["Calories"] = display["calories"].apply(lambda x: f"{x:.0f}" if x > 0 else "—")

    st.dataframe(
        display[["Date", "Distance", "Duration", "Pace", "Avg HR", "Zone",
                 "Effort", "Elevation", "EF", "Calories"]],
        use_container_width=True,
        hide_index=True,
    )


# ── Main entry point ──────────────────────────────────────────────────────────

def render(df: pd.DataFrame, df_all: pd.DataFrame):
    """Render the full running analytics tab.

    df      — workouts filtered by sidebar date/activity filters
    df_all  — all workouts (used for all-time PMC and PRs)
    """
    runs = df[df["activity"] == "Running"].copy()
    runs_all = df_all[df_all["activity"] == "Running"].copy()

    if runs.empty:
        st.info("No running workouts in the selected range.")
        return

    st.subheader("Running Analytics")

    # 1. Settings
    age, gender, hr_max, hr_rest, threshold_pace = _settings(runs_all)

    # 2. Compute analytics from full history (PMC needs all data to stabilise)
    pmc_all = ra.compute_pmc(runs_all, hr_rest, hr_max, gender, threshold_pace)
    mono = ra.weekly_monotony(pmc_all)
    vdot_series = ra.compute_vdot_series(runs_all)
    ef_df = ra.compute_ef(runs, hr_max, threshold_pace)
    weekly = ra.weekly_run_stats(runs, hr_max, threshold_pace)

    # Filter PMC display to selected date range
    pmc_display = pmc_all[
        (pmc_all["date"] >= runs["date"].min()) & (pmc_all["date"] <= runs["date"].max())
    ]
    # Also filter vdot_series if we have it
    vdot_display = (
        vdot_series[vdot_series["start"] <= runs["start"].max()]
        if not vdot_series.empty else vdot_series
    )

    # Data quality note
    hr_pct = _hr_data_pct(runs)
    if hr_pct < 50:
        st.caption(
            f"ℹ️ {hr_pct:.0f}% of runs have HR data — TRIMP / CTL / ATL are partially "
            "pace-estimated. For full accuracy, ensure HR recording is enabled on Apple Watch."
        )

    st.divider()

    # 3. Render sections
    if not pmc_display.empty:
        _section_current_status(pmc_display, vdot_display)
        st.divider()
        _section_pmc(pmc_display)
        st.divider()
        _section_injury_risk(pmc_display, weekly, mono)
        st.divider()

    _section_aerobic_fitness(ef_df, runs, hr_max)
    st.divider()
    _section_zone2(runs, hr_max)
    st.divider()
    _section_biomechanics(runs)
    st.divider()
    _section_race_performance(vdot_display, runs_all)
    st.divider()
    _section_training_habits(weekly, runs)
    st.divider()
    _section_run_log(runs, hr_max, threshold_pace)
