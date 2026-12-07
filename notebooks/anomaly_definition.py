import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import seaborn as sns
    from pathlib import Path

    sns.set_theme(style="whitegrid", context="notebook")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Defining Anomalies on `master_wide.csv`

    This report characterizes the anomalies in the bottle-filler dataset (`master_wide.csv`) and evaluates how they affect production. Simple global thresholds fail here because pooling idle and running states inflates variance, `INVALID` rows inject zeros, and state transitions create isolated spikes even during normal operation.

    By cleaning invalid states, anchoring baselines to the known clean window on Nov 4 (10:50 to 15:00), and inspecting both running and idle regimes, we find eight distinct fault modes injected on a repeating four-hour schedule. Five of them affect machine performance or product quality; the other three are sensor-only faults. Because each episode lasts about 10 minutes and resets cleanly, aggregate run-level metrics barely move even when local defect rates jump past 30%.
    """)
    return


@app.cell
def _():
    CLEAN_START = pd.Timestamp("2026-11-04 10:50:00")
    CLEAN_END = pd.Timestamp("2026-11-04 15:00:00")

    SENSOR_COLS = {
        "Power": "Sim/Global/M7_Power",
        "CompAir": "Sim/Global/M7_CompAir",
        "FillWeight": "Sim/Global/M7_FillWeight",
    }

    STATE_COL = "Sim/Global/M7.Status.StateCurrent"
    WS_STATE_COL = "M07.WS_Cur_State"
    SPEED_COL = "Sim/Global/M7.Status.CurMachSpeed"
    PROC_COL = "Sim/Global/M7.Admin.ProductData_ProcessedCount"
    DEF_COL = "Sim/Global/M7.Admin.ProductData_DefectiveCount"
    GOOD_COL = "M07.WS_Good_packages"
    ENERGY_INC_COL = "Sim/Global/M7_Energy_incremental"
    AIR_INC_COL = "Sim/Global/M7_CompAir_incremental"
    EQ_FAILURE_BIT = 1024
    IDLE_STATES = (5, 11, 17)
    return (
        AIR_INC_COL,
        CLEAN_END,
        CLEAN_START,
        DEF_COL,
        ENERGY_INC_COL,
        EQ_FAILURE_BIT,
        GOOD_COL,
        IDLE_STATES,
        PROC_COL,
        SENSOR_COLS,
        SPEED_COL,
        STATE_COL,
        WS_STATE_COL,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Data Preparation and Baselines

    We drop rows where `StateCurrent` is missing or `0` (matching the 272 cyclic `INVALID` timestamps between 15:00:10 and 15:45:20 on Nov 4). We then compute within-run package deltas (`d_proc`, `d_def`) and isolate three views of the timeline:

    - **Stable `Execute` (`speed > 0`)**: `StateCurrent == 6` with positive speed and a one-sample margin on both sides, used for continuous sensor baselines and defect rates.
    - **Stable `Execute` (any speed)**: includes `CurMachSpeed == 0` samples inside `StateCurrent == 6` so micro-stop bursts are preserved.
    - **Idle states**: `Suspended` (5), `Held` (11), and `Complete` (17) with zero speed, used to detect compressed air leaks while the filler is stopped.

    Because the logging cadence shifts from roughly 3 seconds to 10 seconds at Nov 4 15:00, all rolling mean z-scores scale by $\sigma / \sqrt{n_w}$ using the actual sample count in each window, and the rolling defective score uses a binomial standard error based on bottles produced.
    """)
    return


@app.function
def drop_invalid_rows(df: pd.DataFrame, state_col: str) -> pd.DataFrame:
    """Remove rows with missing or Comm. Error (0) machine state."""
    valid = df[state_col].notna() & (df[state_col] != 0)
    return df.loc[valid].reset_index(drop=True)


@app.function
def add_package_deltas(
    df: pd.DataFrame,
    proc_col: str,
    def_col: str,
    run_col: str = "run_id",
    time_col: str = "datetime",
    max_dt_s: float = 15.0,
) -> pd.DataFrame:
    """Add valid within-run processed and defective bottle deltas."""
    out = df.copy()
    dt_s = out[time_col].diff().dt.total_seconds()
    d_proc = out.groupby(run_col)[proc_col].diff()
    d_def = out.groupby(run_col)[def_col].diff()

    valid = (d_proc > 0) & (d_def >= 0) & (dt_s <= max_dt_s)
    out["dt_s"] = dt_s
    out["d_proc"] = d_proc.where(valid, np.nan)
    out["d_def"] = d_def.where(valid, np.nan)
    return out


@app.function
def filter_stable_execute(
    df: pd.DataFrame,
    state_col: str,
    speed_col: str | None = None,
    margin: int = 1,
    time_col: str = "datetime",
) -> pd.DataFrame:
    """Extract interior Execute (state 6) rows, optionally requiring positive speed."""
    st = df[state_col]
    mask = st == 6
    if speed_col is not None:
        mask &= df[speed_col] > 0
    for k in range(1, margin + 1):
        mask &= (st.shift(k) == 6) & (st.shift(-k) == 6)
    return df.loc[mask].set_index(time_col)


@app.function
def filter_idle_states(
    df: pd.DataFrame,
    state_col: str,
    speed_col: str,
    idle_states: tuple[int, ...] = (5, 11, 17),
    time_col: str = "datetime",
) -> pd.DataFrame:
    """Extract stopped non-Execute states (Suspended, Held, Complete) with zero speed."""
    mask = df[state_col].isin(idle_states) & (df[speed_col] == 0)
    return df.loc[mask].set_index(time_col)


@app.function
def get_run_bounds(
    df: pd.DataFrame, run_col: str = "run_id", time_col: str = "datetime"
) -> pd.DataFrame:
    """Return start and end timestamps for each production run."""
    return df.groupby(run_col)[time_col].agg(start="min", end="max").reset_index()


@app.function
def fit_clean_baselines(
    exec_df: pd.DataFrame,
    idle_df: pd.DataFrame,
    sensor_cols: dict[str, str],
    air_col: str,
    clean_start: pd.Timestamp,
    clean_end: pd.Timestamp,
) -> tuple[pd.DataFrame, float]:
    """Estimate normal sensor stats and defective rate from the clean window."""
    cw_exec = exec_df.loc[clean_start:clean_end]
    cw_idle = idle_df.loc[clean_start:clean_end]

    rows = {}
    for name, col in sensor_cols.items():
        s = cw_exec[col].dropna()
        rows[name] = {
            "regime": "Execute",
            "mean": s.mean(),
            "std": s.std(),
            "min": s.min(),
            "max": s.max(),
        }

    s_idle = cw_idle[air_col].dropna()
    rows["CompAir (Idle)"] = {
        "regime": "Idle (5/11/17)",
        "mean": s_idle.mean(),
        "std": s_idle.std(),
        "min": s_idle.min(),
        "max": s_idle.max(),
    }

    p0 = float(cw_exec["d_def"].sum() / cw_exec["d_proc"].sum())
    return pd.DataFrame(rows).T, p0


@app.cell
def _(
    CLEAN_END,
    CLEAN_START,
    DEF_COL,
    IDLE_STATES,
    PROC_COL,
    SENSOR_COLS,
    SPEED_COL,
    STATE_COL,
):
    raw_df = (
        pd.read_csv("./data/master_wide.csv", parse_dates=["datetime"])
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    clean_df = add_package_deltas(
        drop_invalid_rows(raw_df, STATE_COL), PROC_COL, DEF_COL
    )
    exec_df = filter_stable_execute(clean_df, STATE_COL, SPEED_COL, margin=1)
    exec_any_df = filter_stable_execute(clean_df, STATE_COL, speed_col=None, margin=1)
    idle_df = filter_idle_states(clean_df, STATE_COL, SPEED_COL, IDLE_STATES)
    run_bounds = get_run_bounds(clean_df)

    baseline_df, baseline_def_rate = fit_clean_baselines(
        exec_df,
        idle_df,
        SENSOR_COLS,
        SENSOR_COLS["CompAir"],
        CLEAN_START,
        CLEAN_END,
    )

    _cw_n = len(exec_df.loc[CLEAN_START:CLEAN_END])
    mo.vstack([
        mo.md(
            f"Loaded **{len(raw_df):,}** rows and kept **{len(clean_df):,}** valid rows "
            f"across **{len(run_bounds)}** runs (`{len(exec_df):,}` stable `Execute` samples, "
            f"`{_cw_n:,}` inside the clean window). Clean-window baseline defective rate: **{baseline_def_rate:.3%}**.\n\n"
            "In the clean window, `Power` (`[8.8, 10.8]`) and `CompAir` (`[25.8, 31.5]` running, `[1.8, 2.2]` idle) "
            "behave like bounded uniform ±10% noise around fixed setpoints (their standard deviations match $(b - a)/\\sqrt{12}$), "
            "so their observed min/max reflects the actual normal operating support. `FillWeight` is approximately normal "
            "(`mean 500.0 g`, `std 1.47 g`), so we use $\\mu \\pm 3\\sigma$ (`[495.6, 504.4] g`) as its visual reference band below. "
            "All detectors score rolling statistics rather than hard min/max cutoffs."
        ),
        baseline_df.assign(
            mean=lambda d: d["mean"].astype(float).round(3),
            std=lambda d: d["std"].astype(float).round(3),
            min=lambda d: d["min"].astype(float).round(2),
            max=lambda d: d["max"].astype(float).round(2),
        ),
    ])
    return (
        baseline_def_rate,
        baseline_df,
        clean_df,
        exec_any_df,
        exec_df,
        idle_df,
        run_bounds,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Overview Timeline and Period Summary

    We run seven anomaly detectors across the full 22-day timeline (Oct 29 to Nov 20). Each detector compares a rolling window against the Nov 4 clean-window baseline:

    | Detector | Regime Scored | Statistic | Trigger Condition | Faults Targeted |
    |---|---|---|---|---|
    | **CompAir Leak** | `Execute` (`speed > 0`) & Idle (`5, 11, 17`) | Rolling mean z-score vs clean `CompAir` baseline | `z > threshold` (plus idle mean `> 2.25`) | Compressed air leaks while running or stopped |
    | **Power Ramp** | `Execute` (`speed > 0`) | Rolling mean z-score vs clean `Power` baseline | `z > threshold` | Upward power consumption ramps |
    | **Execute Micro-Stops** | `Execute` (any speed) | Rolling share of `CurMachSpeed == 0` samples | `>= 4%` zero-speed and `>= 2` samples | Repeated 3 to 5s stops inside `Execute` |
    | **FillWeight (mean z)** | `Execute` (`speed > 0`) | Rolling mean z-score vs clean `FillWeight` baseline | `z > threshold` | Upward drift, calibration offsets, off-center freezes |
    | **FillWeight (std ratio)** | `Execute` (`speed > 0`) | Rolling std divided by clean `FillWeight` sigma | `std ratio > threshold` | Spike noise and variance bursts |
    | **FillWeight (frozen)** | `Execute` (`speed > 0`) | 3-minute rolling std of `FillWeight` | `std < 0.05 g` (min 5 samples) | Stuck sensor readings, even near `500 g` |
    | **DefectiveRate (z)** | `Execute` (`speed > 0`) | One-sided binomial z-score vs `4.02%` baseline | `z > threshold` | Process faults that increase rejected bottles |

    We also include `Equipment Failure` (`M07.WS_Cur_State` bit `1024`) in the overview timeline and period table for comparison only. As the table confirms, it fires throughout the clean window too, so we treat it as baseline machine downtime rather than an injected anomaly and exclude it from the anomaly episode explorer later.

    Use the controls below to adjust window size and thresholds. Click and drag on the Plotly timeline to zoom into any stretch, and double-click to reset.
    """)
    return


@app.function
def rolling_mean_zscore(
    series: pd.Series, mu: float, sigma: float, window: str = "5min", min_periods: int = 5
) -> pd.Series:
    """Two-sided rolling mean z-score normalized by window sample count."""
    roll = series.rolling(window, min_periods=min_periods)
    se = sigma / np.sqrt(roll.count())
    return (roll.mean() - mu).abs() / se


@app.function
def rolling_std_ratio(
    series: pd.Series, sigma: float, window: str = "5min", min_periods: int = 10
) -> pd.Series:
    """Ratio of rolling sample standard deviation to baseline sigma."""
    return series.rolling(window, min_periods=min_periods).std() / sigma


@app.function
def rolling_defective_zscore(
    d_def: pd.Series,
    d_proc: pd.Series,
    p0: float,
    window: str = "5min",
    min_periods: int = 5,
) -> pd.Series:
    """One-sided binomial z-score for local defective bottle rate."""
    r_proc = d_proc.rolling(window, min_periods=min_periods).sum()
    r_def = d_def.rolling(window, min_periods=min_periods).sum()
    se = np.sqrt(p0 * (1.0 - p0) / r_proc)
    return ((r_def / r_proc) - p0) / se


@app.function
def detect_micro_stops(
    exec_any_df: pd.DataFrame,
    speed_col: str,
    window: str = "5min",
    min_zero_rate: float = 0.04,
    min_zero_count: int = 2,
) -> pd.Series:
    """Flag sustained bursts of zero-speed micro-stops inside Execute."""
    is_zero = (exec_any_df[speed_col] == 0).astype(float)
    roll = is_zero.rolling(window, min_periods=5)
    return (roll.sum() >= min_zero_count) & (roll.mean() >= min_zero_rate)


@app.function
def detect_frozen_sensor(
    series: pd.Series, window: str = "3min", min_periods: int = 5, std_eps: float = 0.05
) -> pd.Series:
    """Flag periods where a running sensor stays locked at a constant reading."""
    return series.rolling(window, min_periods=min_periods).std() < std_eps


@app.function
def compute_anomaly_flags(
    clean_df: pd.DataFrame,
    exec_df: pd.DataFrame,
    exec_any_df: pd.DataFrame,
    idle_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    baseline_def_rate: float,
    sensor_cols: dict[str, str],
    speed_col: str,
    ws_state_col: str,
    eq_failure_bit: int = 1024,
    window: str = "5min",
    z_thresh: float = 4.0,
    std_ratio_thresh: float = 1.5,
) -> pd.DataFrame:
    """Compute all boolean anomaly flags aligned to the full valid timeline."""
    idx = clean_df["datetime"]
    air_col = sensor_cols["CompAir"]
    pwr_col = sensor_cols["Power"]
    fw_col = sensor_cols["FillWeight"]

    air_exec = (
        rolling_mean_zscore(
            exec_df[air_col],
            float(baseline_df.loc["CompAir", "mean"]),
            float(baseline_df.loc["CompAir", "std"]),
            window,
        )
        > z_thresh
    )
    air_idle_z = rolling_mean_zscore(
        idle_df[air_col],
        float(baseline_df.loc["CompAir (Idle)", "mean"]),
        float(baseline_df.loc["CompAir (Idle)", "std"]),
        window="3min",
        min_periods=3,
    )
    air_idle = (air_idle_z > z_thresh) & (
        idle_df[air_col].rolling("3min", min_periods=3).mean() > 2.25
    )

    pwr_flag = (
        rolling_mean_zscore(
            exec_df[pwr_col],
            float(baseline_df.loc["Power", "mean"]),
            float(baseline_df.loc["Power", "std"]),
            window,
        )
        > z_thresh
    )
    micro_flag = detect_micro_stops(exec_any_df, speed_col, window=window)

    fw_mean_flag = (
        rolling_mean_zscore(
            exec_df[fw_col],
            float(baseline_df.loc["FillWeight", "mean"]),
            float(baseline_df.loc["FillWeight", "std"]),
            window,
        )
        > z_thresh
    )
    fw_std_flag = (
        rolling_std_ratio(
            exec_df[fw_col], float(baseline_df.loc["FillWeight", "std"]), window
        )
        > std_ratio_thresh
    )
    fw_frozen_flag = detect_frozen_sensor(exec_df[fw_col])
    def_flag = (
        rolling_defective_zscore(
            exec_df["d_def"], exec_df["d_proc"], baseline_def_rate, window
        )
        > z_thresh
    )

    eq_flag = (clean_df[ws_state_col].fillna(0).astype(int) & eq_failure_bit) != 0
    eq_flag.index = idx

    flags = pd.DataFrame(index=idx)
    flags["CompAir Leak"] = air_exec.reindex(idx, fill_value=False) | air_idle.reindex(
        idx, fill_value=False
    )
    flags["Power Ramp"] = pwr_flag.reindex(idx, fill_value=False)
    flags["Execute Micro-Stops"] = micro_flag.reindex(idx, fill_value=False)
    flags["FillWeight (mean z)"] = fw_mean_flag.reindex(idx, fill_value=False)
    flags["FillWeight (std ratio)"] = fw_std_flag.reindex(idx, fill_value=False)
    flags["FillWeight (frozen)"] = fw_frozen_flag.reindex(idx, fill_value=False)
    flags["DefectiveRate (z)"] = def_flag.reindex(idx, fill_value=False)
    flags["Equipment Failure"] = eq_flag
    return flags


@app.function
def extract_episodes(flag_series: pd.Series, max_gap: str = "2min") -> pd.DataFrame:
    """Group flagged timestamps into discrete episodes separated by > max_gap."""
    hits = flag_series[flag_series].index
    if len(hits) == 0:
        return pd.DataFrame(columns=["start", "end", "duration_min", "n_samples"])
    gap = hits.to_series().diff() > pd.Timedelta(max_gap)
    episodes = (
        hits.to_series()
        .groupby(gap.cumsum())
        .agg(start="min", end="max", n_samples="size")
        .reset_index(drop=True)
    )
    episodes["duration_min"] = (
        (episodes["end"] - episodes["start"]).dt.total_seconds() / 60.0
    ).round(2)
    return episodes[["start", "end", "duration_min", "n_samples"]]


@app.function
def build_period_summary(
    flags_df: pd.DataFrame, clean_start: pd.Timestamp, clean_end: pd.Timestamp
) -> pd.DataFrame:
    """Summarize % of valid timestamps flagged and episode counts across the three time periods."""
    period_specs = [
        ("pre_clean", "Pre-Clean (3s)"),
        ("clean", "Clean Window (3s)"),
        ("post_clean", "Post-Clean (10s)"),
    ]
    periods = np.where(
        flags_df.index < clean_start,
        "pre_clean",
        np.where(flags_df.index <= clean_end, "clean", "post_clean"),
    )
    rows = []
    for col in flags_df.columns:
        row = {"Detector": col}
        for key, label in period_specs:
            sub = flags_df.loc[periods == key, col]
            row[f"{label} % Time"] = round(float(sub.mean() * 100), 2)
            row[f"{label} Episodes"] = len(extract_episodes(sub))
        rows.append(row)
    return pd.DataFrame(rows)


@app.function
def plot_interactive_timeline(
    flags_df: pd.DataFrame,
    run_bounds: pd.DataFrame,
    clean_start: pd.Timestamp,
    clean_end: pd.Timestamp,
    show_runs: bool = True,
) -> go.Figure:
    """Build a multi-panel interactive Plotly timeline of hourly % flagged."""
    hourly = flags_df.resample("1h").mean() * 100.0
    signals = list(hourly.columns)
    fig = make_subplots(
        rows=len(signals),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        subplot_titles=signals,
    )

    palette = sns.color_palette("tab10", len(signals)).as_hex()
    for i, col in enumerate(signals, start=1):
        fig.add_trace(
            go.Scatter(
                x=hourly.index,
                y=hourly[col],
                name=col,
                mode="lines",
                fill="tozeroy",
                line={"width": 1.4, "color": palette[i - 1]},
                hovertemplate="%{x|%b %d %H:%M}<br>%{y:.1f}% of hr<extra>"
                + col
                + "</extra>",
            ),
            row=i,
            col=1,
        )
        fig.update_yaxes(title_text="% hr", rangemode="tozero", row=i, col=1)

    x_ref = f"x{len(signals)}" if len(signals) > 1 else "x"
    shapes = []
    if show_runs:
        shaded = run_bounds[run_bounds["run_id"] % 2 == 1]
        for row in shaded.itertuples(index=False):
            shapes.append({
                "type": "rect",
                "xref": x_ref,
                "yref": "paper",
                "x0": row.start,
                "x1": row.end,
                "y0": 0,
                "y1": 1,
                "fillcolor": "rgba(148, 163, 184, 0.16)",
                "line": {"width": 0},
                "layer": "below",
            })

    shapes.append({
        "type": "rect",
        "xref": x_ref,
        "yref": "paper",
        "x0": clean_start,
        "x1": clean_end,
        "y0": 0,
        "y1": 1,
        "fillcolor": "rgba(250, 204, 21, 0.45)",
        "line": {"width": 0},
        "layer": "below",
    })

    fig.update_layout(
        shapes=shapes,
        height=135 * len(signals) + 80,
        showlegend=False,
        title_text="Hourly % of Time Flagged (Alternating Gray = Runs | Gold = Clean Window)",
        margin={"l": 55, "r": 20, "t": 60, "b": 30},
        template="plotly_white",
    )
    return fig


@app.cell
def _():
    window_ui = mo.ui.dropdown(
        options=["1min", "2min", "5min", "10min"],
        value="5min",
        label="Rolling Window",
    )
    z_thresh_ui = mo.ui.number(
        value=4.0, start=1.0, stop=10.0, step=0.5, label="Z-Score Threshold"
    )
    std_ratio_ui = mo.ui.number(
        value=1.5, start=1.0, stop=4.0, step=0.1, label="Std-Ratio Threshold"
    )
    show_runs_ui = mo.ui.checkbox(value=True, label="Shade alternating runs")
    mo.hstack([window_ui, z_thresh_ui, std_ratio_ui, show_runs_ui])
    return show_runs_ui, std_ratio_ui, window_ui, z_thresh_ui


@app.cell
def _(
    CLEAN_END,
    CLEAN_START,
    EQ_FAILURE_BIT,
    SENSOR_COLS,
    SPEED_COL,
    WS_STATE_COL,
    baseline_def_rate,
    baseline_df,
    clean_df,
    exec_any_df,
    exec_df,
    idle_df,
    std_ratio_ui,
    window_ui,
    z_thresh_ui,
):
    flags_df = compute_anomaly_flags(
        clean_df=clean_df,
        exec_df=exec_df,
        exec_any_df=exec_any_df,
        idle_df=idle_df,
        baseline_df=baseline_df,
        baseline_def_rate=baseline_def_rate,
        sensor_cols=SENSOR_COLS,
        speed_col=SPEED_COL,
        ws_state_col=WS_STATE_COL,
        eq_failure_bit=EQ_FAILURE_BIT,
        window=window_ui.value,
        z_thresh=z_thresh_ui.value,
        std_ratio_thresh=std_ratio_ui.value,
    )
    period_summary = build_period_summary(flags_df, CLEAN_START, CLEAN_END)
    return flags_df, period_summary


@app.cell
def _(CLEAN_END, CLEAN_START, flags_df, run_bounds, show_runs_ui):
    mo.ui.plotly(
        plot_interactive_timeline(
            flags_df, run_bounds, CLEAN_START, CLEAN_END, show_runs=show_runs_ui.value
        )
    )
    return


@app.cell
def _(period_summary):
    mo.vstack([
        mo.md(
            "The table below splits the 22-day timeline into three periods based on the Nov 4 clean window "
            "and the known logging cadence change from 3-second (`3s`) to 10-second (`10s`) sampling at Nov 4 15:00:\n\n"
            "- **% Time**: share of all valid logged timestamps in that period where the detector was active.\n"
            "- **Episodes**: number of distinct anomaly events (contiguous flagged bursts separated by more than 2 minutes).\n\n"
            "All seven anomaly detectors stay at **0.00%** during the clean window and resume at the same rate after Nov 4 15:45 "
            "(the README note about an anomaly-free ending only covered the first archive export ending at 15:00). "
            "`Equipment Failure` stays near 9% to 12% in every period, including 9 episodes inside the clean window."
        ),
        period_summary,
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The Repeating Anomaly Schedule Across All 22 Days

    Looking closely at the timestamps of detected episodes shows that the simulator does not inject faults at random. Instead, it steps through eight distinct 10-minute faults in a fixed order, firing one every 30 minutes (so a full cycle takes 4.0 hours at normal speed, or ~4.38 hours during the slowdown periods):

    `1. CompAir Leak -> 2. Power Ramp -> 3. Execute Micro-Stops -> 4. FillWeight Spike Noise -> 5. FillWeight Drift + Defects -> 6. FillWeight Offset Only -> 7. Frozen FillWeight -> 8. FillWeight Variance + Defects`

    Use the date picker below to inspect any 12-hour stretch across the entire Oct 29 to Nov 20 dataset. On Oct 30 you can see three consecutive cycles repeat cleanly; on Nov 4 you can watch the schedule pause during the 10:50 to 15:00 clean window; and on later dates you can verify the exact same sequence continuing in the 10-second archive. Because the seven detectors do not map one-to-one to the eight fault modes (`FillWeight (mean z)` fires on steps 5, 6, and off-center step 7; `FillWeight (std ratio)` and `DefectiveRate (z)` each fire twice per cycle) and routine machine stops can split a 10-minute window into shorter pieces, the strip looks jagged even though the underlying 8-step order stays fixed. The scatter plot underneath tracks the hours between consecutive `CompAir Leak` and `Power Ramp` episodes across all 22 days.
    """)
    return


@app.function
def plot_schedule_strip(
    flags_df: pd.DataFrame, start_dt: pd.Timestamp, hours: int = 12
) -> go.Figure:
    """Plot detected anomaly episodes across a 12-hour window as an interactive event strip."""
    end_dt = start_dt + pd.Timedelta(hours=hours)
    sub = flags_df.loc[start_dt:end_dt].drop(columns=["Equipment Failure"], errors="ignore")
    detectors = list(sub.columns)
    palette = sns.color_palette("tab10", len(detectors)).as_hex()

    fig = go.Figure()
    for y_idx, col in enumerate(detectors):
        eps = extract_episodes(sub[col], max_gap="2min")
        if len(eps) == 0:
            fig.add_trace(
                go.Scatter(x=[start_dt], y=[col], mode="markers", marker={"opacity": 0}, showlegend=False, hoverinfo="skip")
            )
            continue
        for row in eps.itertuples(index=False):
            # Ensure short events remain visible as a bar
            x1 = max(row.end, row.start + pd.Timedelta(minutes=1))
            fig.add_trace(
                go.Scatter(
                    x=[row.start, x1],
                    y=[col, col],
                    mode="lines",
                    line={"width": 14, "color": palette[y_idx]},
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{col}</b><br>"
                        f"{row.start:%Y-%m-%d %H:%M} to {row.end:%H:%M} "
                        f"({row.duration_min:.1f} min)<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        height=320,
        title_text=f"Detected Anomaly Episodes: {start_dt:%Y-%m-%d %H:%M} to {end_dt:%H:%M}",
        xaxis={"range": [start_dt, end_dt], "title": ""},
        yaxis={"categoryorder": "array", "categoryarray": list(reversed(detectors)), "title": ""},
        margin={"l": 145, "r": 20, "t": 50, "b": 30},
        template="plotly_white",
    )
    return fig


@app.function
def compute_inter_arrival_hours(
    flags_df: pd.DataFrame, signals: tuple[str, ...] = ("CompAir Leak", "Power Ramp")
) -> pd.DataFrame:
    """Compute time gap (hours) between consecutive episodes across the full dataset."""
    rows = []
    for sig in signals:
        eps = extract_episodes(flags_df[sig], max_gap="3min")
        eps = eps[eps["duration_min"] >= 1.0].reset_index(drop=True)
        if len(eps) < 2:
            continue
        gaps = eps["start"].diff().dt.total_seconds() / 3600.0
        for ts, gap_h in zip(eps["start"], gaps):
            # Ignore multi-cycle gaps caused by clean window or missed idle runs
            if pd.notna(gap_h) and 2.5 <= gap_h <= 6.0:
                rows.append({"datetime": ts, "Detector": sig, "gap_hours": gap_h})
    return pd.DataFrame(rows)


@app.cell
def _(clean_df):
    schedule_date_ui = mo.ui.date(
        value=pd.Timestamp("2026-10-30").date(),
        start=clean_df["datetime"].min().date(),
        stop=clean_df["datetime"].max().date(),
        label="Date",
    )
    schedule_half_ui = mo.ui.dropdown(
        options={"00:00 to 12:00": 0, "12:00 to 24:00": 12},
        value="00:00 to 12:00",
        label="12-Hour Window",
    )
    mo.hstack([schedule_date_ui, schedule_half_ui])
    return schedule_date_ui, schedule_half_ui


@app.cell
def _(flags_df, schedule_date_ui, schedule_half_ui):
    _start = pd.Timestamp(schedule_date_ui.value) + pd.Timedelta(hours=schedule_half_ui.value)
    mo.ui.plotly(plot_schedule_strip(flags_df, _start, hours=12))
    return


@app.cell
def _(CLEAN_END, CLEAN_START, flags_df):
    _gaps = compute_inter_arrival_hours(flags_df, ("CompAir Leak", "Power Ramp"))
    _fig, _ax = plt.subplots(figsize=(9.5, 3.0))
    sns.scatterplot(
        data=_gaps,
        x="datetime",
        y="gap_hours",
        hue="Detector",
        s=28,
        alpha=0.8,
        ax=_ax,
    )
    _ax.axhline(4.0, color="#64748b", ls="--", lw=1.0, label="4.0 h (normal speed)")
    _ax.axhline(4.38, color="#ea580c", ls=":", lw=1.1, label="4.38 h (~9% slowdown)")
    _ax.axvspan(CLEAN_START, CLEAN_END, color="#fde68a", alpha=0.6, lw=0, zorder=0)
    _ax.set_ylabel("Hours Between Episodes")
    _ax.set_xlabel("")
    _ax.set_ylim(3.5, 5.0)
    _ax.set_title("Cycle Period Across All 22 Days (Consecutive CompAir Leak & Power Ramp Gaps)")
    _ax.legend(loc="upper right", ncol=2, fontsize="small")
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Process-Impacting Anomalies

    Five of the eight injected faults directly increase energy use, compressed air consumption, runtime, or scrap bottles. Each subsection below shows a representative 10-minute episode alongside its baseline behavior.
    """)
    return


@app.function
def slice_window(
    df: pd.DataFrame, start: str, end: str, time_col: str = "datetime"
) -> pd.DataFrame:
    """Slice a DataFrame between two timestamp strings."""
    return df[(df[time_col] >= pd.Timestamp(start)) & (df[time_col] <= pd.Timestamp(end))].copy()


@app.function
def add_local_defect_rate(
    df: pd.DataFrame, window: str = "2min", time_col: str = "datetime"
) -> pd.DataFrame:
    """Attach a rolling percentage defective rate column to a sliced dataframe."""
    out = df.set_index(time_col)
    r_proc = out["d_proc"].rolling(window, min_periods=2).sum()
    r_def = out["d_def"].rolling(window, min_periods=2).sum()
    out["def_rate_pct"] = (r_def / r_proc) * 100.0
    return out.reset_index()


@app.function
def plot_sensor_episode(
    df: pd.DataFrame,
    start: str,
    end: str,
    y_col: str,
    y_label: str,
    title: str,
    ref_band: tuple[float, float] | None = None,
    hue_col: str | None = None,
    use_scatter: bool = False,
) -> plt.Figure:
    """Plot a single sensor time series over a short episode using seaborn."""
    sl = slice_window(df, start, end)
    fig, ax = plt.subplots(figsize=(9.5, 2.7))

    if ref_band is not None:
        ax.axhspan(
            ref_band[0],
            ref_band[1],
            color="#fef08a",
            alpha=0.45,
            zorder=0,
            label=f"Clean range [{ref_band[0]}, {ref_band[1]}]",
        )

    if use_scatter:
        sns.scatterplot(data=sl, x="datetime", y=y_col, hue=hue_col, s=16, alpha=0.85, ax=ax)
    else:
        sns.lineplot(data=sl, x="datetime", y=y_col, hue=hue_col, linewidth=1.3, ax=ax)

    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(y_label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    if ref_band is not None or hue_col is not None:
        ax.legend(loc="upper left", fontsize="small", frameon=True)
    plt.tight_layout()
    return fig


@app.function
def plot_fillweight_and_defects(
    df: pd.DataFrame,
    start: str,
    end: str,
    fw_col: str,
    state_col: str,
    speed_col: str,
    title: str,
    baseline_def_pct: float = 4.02,
) -> plt.Figure:
    """Plot FillWeight samples alongside rolling 2-min defective rate for an episode."""
    sl = add_local_defect_rate(slice_window(df, start, end), window="2min")
    sl_exec = sl[(sl[state_col] == 6) & (sl[speed_col] > 0)]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.5, 4.3), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]}
    )

    ax1.axhspan(495.6, 504.4, color="#fef08a", alpha=0.45, zorder=0, label="Clean μ ± 3σ [495.6, 504.4]")
    sns.scatterplot(data=sl_exec, x="datetime", y=fw_col, s=15, alpha=0.8, ax=ax1)
    ax1.axhline(500.0, color="#64748b", ls="--", lw=1.0)
    ax1.set_ylabel("FillWeight (g)")
    ax1.set_title(title)
    ax1.legend(loc="upper left", fontsize="small")

    sns.lineplot(data=sl_exec, x="datetime", y="def_rate_pct", color="#dc2626", lw=1.5, ax=ax2)
    ax2.axhline(
        baseline_def_pct,
        color="#64748b",
        ls="--",
        lw=1.0,
        label=f"Clean baseline ({baseline_def_pct:.1f}%)",
    )
    ax2.set_ylabel("2-min Defect %")
    ax2.set_xlabel("")
    ax2.set_ylim(bottom=0)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.legend(loc="upper left", fontsize="small")
    plt.tight_layout()
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Compressed Air Leaks

    In each cycle (step 1 of 8), compressed air ramps linearly upward for about 10 minutes before resetting instantaneously. The leak follows wall-clock time regardless of machine state: during `Suspended`, `Held`, or `Complete` it rises above the clean `[1.8, 2.2]` idle band up to `9.4`, and during `Execute` it rides above the clean `[25.8, 31.5]` running band up to `38.6`.

    The yellow reference bands below mark those clean-window min/max ranges (which match bounded ±10% uniform noise); the detector itself uses rolling mean z-scores. Scoring only `Execute` misses every idle portion of the leak, whereas combining `Execute` and idle detectors catches all 38 leaks in `pre_clean` and 105 in `post_clean` with zero clean-window hits.
    """)
    return


@app.cell
def _(SENSOR_COLS, STATE_COL, clean_df):
    _sl = slice_window(clean_df, "2026-11-04 08:22:00", "2026-11-04 08:38:00")
    _sl["regime"] = np.where(_sl[STATE_COL] == 6, "Execute", "Stopped / Held")

    _fig, (_ax1, _ax2) = plt.subplots(
        2, 1, figsize=(9.5, 4.0), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0]}
    )
    _exec_part = _sl[_sl["regime"] == "Execute"]
    _idle_part = _sl[_sl["regime"] != "Execute"]

    _ax1.axhspan(25.8, 31.5, color="#fef08a", alpha=0.45, label="Clean Execute [25.8, 31.5]")
    sns.scatterplot(data=_exec_part, x="datetime", y=SENSOR_COLS["CompAir"], s=16, ax=_ax1)
    _ax1.set_ylabel("CompAir (Execute)")
    _ax1.set_title("Example Compressed Air Leak Spanning Idle and Execute (Nov 4 08:25 to 08:35)")
    _ax1.legend(loc="upper left", fontsize="small")

    _ax2.axhspan(1.8, 2.2, color="#fef08a", alpha=0.45, label="Clean Idle [1.8, 2.2]")
    sns.scatterplot(
        data=_idle_part, x="datetime", y=SENSOR_COLS["CompAir"], color="#ea580c", s=18, ax=_ax2
    )
    _ax2.set_ylabel("CompAir (Idle)")
    _ax2.set_xlabel("")
    _ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    _ax2.legend(loc="upper left", fontsize="small")
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Power Consumption Ramps

    In each cycle (step 2 of 8), `M7_Power` ramps linearly above the clean `[8.8, 10.8]` kW band to `11.5 to 12.7` kW over roughly 10 minutes, then drops back to baseline. Unlike compressed air, power stays strictly inside `[3.6, 4.4]` kW when the machine is stopped, and other sensors stay untouched.
    """)
    return


@app.cell
def _(SENSOR_COLS, SPEED_COL, STATE_COL, clean_df):
    _sl = clean_df[(clean_df[STATE_COL] == 6) & (clean_df[SPEED_COL] > 0)]
    plot_sensor_episode(
        _sl,
        start="2026-10-30 04:39:00",
        end="2026-10-30 04:55:00",
        y_col=SENSOR_COLS["Power"],
        y_label="Power (kW)",
        title="Example Power Consumption Ramp (Oct 30 04:42 to 04:52)",
        ref_band=(8.8, 10.8),
        use_scatter=True,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Execute Micro-Stops

    In each cycle (step 3 of 8), the machine experiences repeated 3 to 5 second stops roughly every 20 seconds for 10 minutes while `StateCurrent` remains `6` (`Execute`). During each micro-stop, `CurMachSpeed` drops from `990` to `0`, power and air fall to idle levels, and bottle output pauses, cutting local throughput by 10% to 25%.

    Filtering `Execute` to `CurMachSpeed > 0` hides this anomaly completely. Monitoring the rolling fraction of zero-speed samples inside `StateCurrent == 6` recovers these bursts with zero false positives in the clean window.
    """)
    return


@app.cell
def _(SPEED_COL, STATE_COL, clean_df):
    _sl = slice_window(clean_df, "2026-10-30 05:09:00", "2026-10-30 05:24:00")
    _sl = _sl[_sl[STATE_COL] == 6].set_index("datetime")
    _bpm = _sl["d_proc"].resample("1min").sum().reset_index(name="bottles_per_min")

    _fig, (_ax1, _ax2) = plt.subplots(
        2, 1, figsize=(9.5, 4.0), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0]}
    )
    sns.lineplot(
        data=_sl.reset_index(), x="datetime", y=SPEED_COL, drawstyle="steps-post", lw=1.2, ax=_ax1
    )
    _ax1.set_ylabel("CurMachSpeed")
    _ax1.set_title("Example Execute Micro-Stops (Oct 30 05:11 to 05:21)")

    sns.lineplot(data=_bpm, x="datetime", y="bottles_per_min", marker="o", color="#0f766e", ax=_ax2)
    _ax2.axhline(990, color="#64748b", ls="--", lw=1.0, label="Nominal 990 bpm")
    _ax2.set_ylabel("Bottles / min")
    _ax2.set_xlabel("")
    _ax2.set_ylim(600, 1050)
    _ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    _ax2.legend(loc="lower right", fontsize="small")
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Fill Weight Drift with Defective Bursts

    In each cycle (step 5 of 8), `FillWeight` drifts steadily upward from `500 g` toward `502 to 503 g` over 10 minutes. The dataset does not include an explicit weight specification column, but a 4.0% baseline defect rate at `std = 1.47 g` implies a rejection band near `500 ± 3 g`. As fill weight drifts upward, the share of overfilled rejects climbs in lockstep from 4% to 20% to 45%.
    """)
    return


@app.cell
def _(SENSOR_COLS, SPEED_COL, STATE_COL, baseline_def_rate, clean_df):
    plot_fillweight_and_defects(
        clean_df,
        start="2026-11-01 06:10:00",
        end="2026-11-01 06:25:00",
        fw_col=SENSOR_COLS["FillWeight"],
        state_col=STATE_COL,
        speed_col=SPEED_COL,
        title="Example FillWeight Upward Drift with Defective Burst (Nov 1 06:13 to 06:23)",
        baseline_def_pct=baseline_def_rate * 100,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Fill Weight Variance Bursts with Defective Bursts

    In each cycle (step 8 of 8), `FillWeight` stays centered at `500 g` while its standard deviation roughly doubles from `1.47 g` to `2.4 to 3.5 g`. Because mean z-scores remain near zero, this mode requires the rolling standard deviation ratio or the rolling defective rate, which jumps to 20% to 35%.
    """)
    return


@app.cell
def _(SENSOR_COLS, SPEED_COL, STATE_COL, baseline_def_rate, clean_df):
    plot_fillweight_and_defects(
        clean_df,
        start="2026-10-30 03:39:00",
        end="2026-10-30 03:54:00",
        fw_col=SENSOR_COLS["FillWeight"],
        state_col=STATE_COL,
        speed_col=SPEED_COL,
        title="Example FillWeight Variance Burst with Defective Burst (Oct 30 03:41 to 03:51)",
        baseline_def_pct=baseline_def_rate * 100,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Sensor-Only Anomalies

    Three of the five `FillWeight` fault modes alter the logged weight readings without changing the defective bottle count at all. Distinguishing these from the process-impacting faults above avoids misattributing sensor glitches to actual product scrap.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Fill Weight Spike Noise

    In each cycle (step 4 of 8), isolated `FillWeight` samples jump by roughly ±15 g (`482 to 518 g`), inflating rolling standard deviation to `3.5 to 6.2 g`. Most readings stay near `500 g` and the defective rate stays flat at 4%, pointing to measurement spikes rather than physical mis-fills.
    """)
    return


@app.cell
def _(SENSOR_COLS, SPEED_COL, STATE_COL, baseline_def_rate, clean_df):
    plot_fillweight_and_defects(
        clean_df,
        start="2026-10-30 05:39:00",
        end="2026-10-30 05:54:00",
        fw_col=SENSOR_COLS["FillWeight"],
        state_col=STATE_COL,
        speed_col=SPEED_COL,
        title="Example FillWeight Spike Noise Without Defective Increase (Oct 30 05:41 to 05:52)",
        baseline_def_pct=baseline_def_rate * 100,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Fill Weight Offset Without Defects

    In each cycle (step 6 of 8), `FillWeight` shifts upward by `1.5 to 2.7 g` for 10 minutes while the defective rate remains at 4%. This resembles a temporary scale calibration offset: it fires `FillWeight (mean z)` without triggering `DefectiveRate (z)`.
    """)
    return


@app.cell
def _(SENSOR_COLS, SPEED_COL, STATE_COL, baseline_def_rate, clean_df):
    plot_fillweight_and_defects(
        clean_df,
        start="2026-10-30 18:39:00",
        end="2026-10-30 18:54:00",
        fw_col=SENSOR_COLS["FillWeight"],
        state_col=STATE_COL,
        speed_col=SPEED_COL,
        title="Example FillWeight Bias Offset Without Defective Increase (Oct 30 18:42 to 18:52)",
        baseline_def_pct=baseline_def_rate * 100,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Frozen Fill Weight Sensor

    In each cycle (step 7 of 8), the `FillWeight` reading locks onto a single constant value (`std == 0.00`) for up to 10 minutes while production continues normally and defect rates stay at 4%. Checking only upper standard deviation spikes misses this fault; roughly half of all frozen episodes lock inside `[499, 501] g` where mean z-scores also stay quiet.
    """)
    return


@app.cell
def _(SENSOR_COLS, SPEED_COL, STATE_COL, baseline_def_rate, clean_df):
    plot_fillweight_and_defects(
        clean_df,
        start="2026-10-31 03:09:00",
        end="2026-10-31 03:24:00",
        fw_col=SENSOR_COLS["FillWeight"],
        state_col=STATE_COL,
        speed_col=SPEED_COL,
        title="Example Frozen FillWeight Sensor Locked at 501.2 g (Oct 31 03:11 to 03:21)",
        baseline_def_pct=baseline_def_rate * 100,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Interactive Episode Explorer

    Use **Detector** below to pick one of the seven anomaly detectors and list its 15 longest detected episodes across the full dataset. Use **Inspect Episode** to select a specific row from that table and view all five raw signals around it, with the detected episode window shaded in red. (`Equipment Failure` is excluded here because it represents baseline downtime rather than an injected anomaly.)
    """)
    return


@app.function
def plot_episode_inspector(
    clean_df: pd.DataFrame,
    ep_start: pd.Timestamp,
    ep_end: pd.Timestamp,
    sensor_cols: dict[str, str],
    speed_col: str,
    pad_min: int = 4,
) -> go.Figure:
    """Interactive Plotly drill-down across all key signals for a single episode."""
    t0 = ep_start - pd.Timedelta(minutes=pad_min)
    t1 = ep_end + pd.Timedelta(minutes=pad_min)
    sl = add_local_defect_rate(
        clean_df[(clean_df["datetime"] >= t0) & (clean_df["datetime"] <= t1)].copy(),
        window="2min",
    )

    panels = [
        (sensor_cols["CompAir"], "CompAir", "#2563eb"),
        (sensor_cols["Power"], "Power (kW)", "#7c3aed"),
        (speed_col, "Speed (bpm)", "#0f766e"),
        (sensor_cols["FillWeight"], "FillWeight (g)", "#d97706"),
        ("def_rate_pct", "2m Defect %", "#dc2626"),
    ]
    fig = make_subplots(
        rows=len(panels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=[p[1] for p in panels],
    )
    for i, (col, label, color) in enumerate(panels, start=1):
        fig.add_trace(
            go.Scatter(
                x=sl["datetime"],
                y=sl[col],
                mode="lines+markers" if len(sl) < 250 else "lines",
                marker={"size": 3.5},
                line={"width": 1.3, "color": color},
                name=label,
            ),
            row=i,
            col=1,
        )
        fig.update_yaxes(title_text=label, row=i, col=1)

    fig.add_vrect(
        x0=ep_start,
        x1=ep_end,
        fillcolor="rgba(239, 68, 68, 0.14)",
        line_width=1,
        line_color="rgba(239, 68, 68, 0.5)",
        layer="below",
    )
    fig.update_layout(
        height=640,
        showlegend=False,
        title_text=f"Episode Detail: {ep_start:%Y-%m-%d %H:%M} to {ep_end:%H:%M}",
        margin={"l": 60, "r": 20, "t": 55, "b": 30},
        template="plotly_white",
    )
    return fig


@app.cell
def _(flags_df):
    _anomaly_detectors = [c for c in flags_df.columns if c != "Equipment Failure"]
    inspect_signal_ui = mo.ui.dropdown(
        options=_anomaly_detectors,
        value="CompAir Leak",
        label="Detector",
    )
    inspect_signal_ui
    return (inspect_signal_ui,)


@app.cell
def _(flags_df, inspect_signal_ui):
    top_episodes = (
        extract_episodes(flags_df[inspect_signal_ui.value])
        .sort_values("duration_min", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    _ep_options = {
        f"#{i + 1}: {r.start:%Y-%m-%d %H:%M} ({r.duration_min:.1f} min)": i
        for i, r in enumerate(top_episodes.itertuples(index=False))
    }
    episode_picker_ui = mo.ui.dropdown(
        options=_ep_options,
        value=next(iter(_ep_options)) if _ep_options else None,
        label="Inspect Episode",
    )
    mo.vstack([episode_picker_ui, top_episodes])
    return episode_picker_ui, top_episodes


@app.cell
def _(SENSOR_COLS, SPEED_COL, clean_df, episode_picker_ui, top_episodes):
    if episode_picker_ui.value is None or len(top_episodes) == 0:
        _out = mo.md("No episodes detected for the selected signal and thresholds.")
    else:
        _row = top_episodes.iloc[episode_picker_ui.value]
        _out = mo.ui.plotly(
            plot_episode_inspector(
                clean_df, _row["start"], _row["end"], SENSOR_COLS, SPEED_COL
            )
        )
    _out
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Aggregate Impact Across Runs

    Even though individual anomalies are clear at the 5-minute scale, their aggregate footprint is modest. Each fault runs for roughly 10 minutes once every four hours (~4% duty cycle), resets cleanly, and three of the eight faults are sensor-only.

    - **Energy and air**: overall `Execute` power rises by only `+0.36%` (`9.78` to `9.82 kW`) and `Execute` air by `+0.29%` (`28.62` to `28.70`), though idle air consumption climbs `+6.7%` (`2.00` to `2.13`).
    - **Scrap**: the two defect-inducing `FillWeight` faults (steps 5 and 8) lift the overall defective rate from `4.02%` to `5.01%`. That +0.98 percentage point shift looks small on a 0 to 100% axis, but represents **+24% more scrap bottles** (~55k extra rejects over the first six days). Because each order targets roughly 62k good bottles, troubled runs simply run a few minutes longer, hiding the 20% to 45% bursts inside whole-run averages.
    """)
    return


@app.function
def summarize_run_defects(
    clean_df: pd.DataFrame,
    exec_df: pd.DataFrame,
    proc_col: str,
    def_col: str,
    window: str = "5min",
) -> pd.DataFrame:
    """Compare whole-run defective % against peak rolling defective % per run."""
    totals = clean_df.groupby("run_id").agg(
        processed=(proc_col, "max"),
        defective=(def_col, "max"),
    )
    totals["run_def_pct"] = totals["defective"] / totals["processed"] * 100.0

    r_proc = exec_df["d_proc"].rolling(window, min_periods=5).sum()
    r_def = exec_df["d_def"].rolling(window, min_periods=5).sum()
    peak_rate = (r_def / r_proc * 100.0).groupby(exec_df["run_id"]).max()
    return totals.join(peak_rate.rename("peak_rolling_def_pct")).dropna()


@app.cell
def _(DEF_COL, PROC_COL, baseline_def_rate, clean_df, exec_df, window_ui):
    _run_def = summarize_run_defects(
        clean_df, exec_df, PROC_COL, DEF_COL, window=window_ui.value
    )
    _fig, _ax = plt.subplots(figsize=(8.5, 4.0))
    sns.scatterplot(
        data=_run_def,
        x="run_def_pct",
        y="peak_rolling_def_pct",
        alpha=0.7,
        ax=_ax,
    )
    _ax.axvline(
        baseline_def_rate * 100,
        color="#eab308",
        ls="--",
        lw=1.5,
        label=f"Clean baseline ({baseline_def_rate * 100:.2f}%)",
    )
    _ax.set_xlabel("Whole-Run Defective %")
    _ax.set_ylabel(f"Peak {window_ui.value} Rolling Defective %")
    _ax.set_title("Whole-Run Defective % Masks Short High-Scrap Bursts")
    _ax.legend()
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Non-Anomaly Patterns and Data Artifacts

    Three patterns stand out when viewing all 22 days across runs, but none of them are injected process anomalies. Documenting them keeps them from contaminating anomaly models or trend analyses.

    ### Equipment Failure Micro-Stoppages

    `M07.WS_Cur_State` bit `1024` (`Equipment Failure`) occurs 9% to 12% of the time in every period, including 9 episodes inside the clean window, and shows no link to the four-hour anomaly cycle. We treat it as baseline stochastic machine downtime.

    ### Simulator Clock Slowdown and Cumulative Counter Quantization

    Daily medians of `Power` (`9.8 kW`), `CompAir` (`28.7`), and `FillWeight` (`500.1 g`) remain flat from Oct 29 to Nov 20, showing no physical wear-out across runs. Two non-process artifacts create apparent multi-day shifts instead:

    - **Simulator clock slowdown (separate from the 3s to 10s logging change)**: the known logging cadence change from 3s to 10s happens once on Nov 4 at 15:00 (between Run 91 and Run 92). Independently of that, actual bottle throughput drops by ~9% (from ~985 to ~895 bottles/min) during Runs 61 to 105 (Nov 2 07:40 to Nov 5 16:23, spanning both 3s and 10s logging) and again during Runs 219 to 313 (Nov 13 08:44 to Nov 20 11:00). Because `CurMachSpeed` stays fixed at `990` throughout while both bottle output and the anomaly schedule stretch by the exact same ~9% (4.0 h to ~4.38 h), this points to the simulation lagging behind wall-clock time during those two stretches.
    - **Incremental counter drift**: `M7_Energy_incremental` and `M7_CompAir_incremental` accumulate across runs (resetting only once at the Nov 4 15:45 restart). When they cross powers of two (`1024`, `2048`, `4096`), per-run counter deltas diverge sharply from time-integrated `Power * dt` and `CompAir * dt`.
    """)
    return


@app.function
def compute_run_artifact_metrics(
    clean_df: pd.DataFrame,
    state_col: str,
    speed_col: str,
    pwr_col: str,
    air_col: str,
    e_inc_col: str,
    a_inc_col: str,
    good_col: str,
) -> pd.DataFrame:
    """Compute per-run throughput and incremental-counter vs integral ratios."""
    rows = []
    for rid, g in clean_df.groupby("run_id"):
        if g[good_col].max() < 50_000:
            continue
        dt = g["datetime"].diff().dt.total_seconds().clip(upper=15.0).fillna(0.0)
        ex_mask = (g[state_col] == 6) & (g[speed_col] > 0)
        valid_p = ex_mask & g["d_proc"].notna()
        bpm = (
            g.loc[valid_p, "d_proc"].sum() / (dt.loc[valid_p].sum() / 60.0)
            if valid_p.any()
            else np.nan
        )
        e_int = (g[pwr_col] * dt).sum() / 3600.0
        a_int = (g[air_col] * dt).sum() / 3600.0
        e_delta = g[e_inc_col].max() - g[e_inc_col].min()
        a_delta = g[a_inc_col].max() - g[a_inc_col].min()
        rows.append({
            "run_id": rid,
            "bpm": bpm,
            "Energy ratio (inc / integral)": e_delta / e_int if e_int > 0 else np.nan,
            "CompAir ratio (inc / integral)": a_delta / a_int if a_int > 0 else np.nan,
        })
    return pd.DataFrame(rows)


@app.cell
def _(
    AIR_INC_COL,
    ENERGY_INC_COL,
    GOOD_COL,
    SENSOR_COLS,
    SPEED_COL,
    STATE_COL,
    clean_df,
):
    _art = compute_run_artifact_metrics(
        clean_df,
        STATE_COL,
        SPEED_COL,
        SENSOR_COLS["Power"],
        SENSOR_COLS["CompAir"],
        ENERGY_INC_COL,
        AIR_INC_COL,
        GOOD_COL,
    )
    _ratios_long = _art.melt(
        id_vars="run_id",
        value_vars=["Energy ratio (inc / integral)", "CompAir ratio (inc / integral)"],
        var_name="counter",
        value_name="ratio",
    )

    _fig, (_ax1, _ax2) = plt.subplots(2, 1, figsize=(9.5, 4.6), sharex=True)
    sns.lineplot(data=_art, x="run_id", y="bpm", color="#0284c7", lw=1.4, ax=_ax1)
    _ax1.axvline(92, color="#64748b", ls=":", lw=1.2, label="Nov 4 15:45 restart")
    _ax1.set_ylabel("Actual Bottles / min")
    _ax1.set_title("Multi-Day Simulator Artifacts Across Complete Runs")
    _ax1.legend(loc="lower left", fontsize="small")

    sns.lineplot(data=_ratios_long, x="run_id", y="ratio", hue="counter", lw=1.4, ax=_ax2)
    _ax2.axhline(1.0, color="#64748b", ls="--", lw=1.0)
    _ax2.axvline(92, color="#64748b", ls=":", lw=1.2)
    _ax2.set_ylabel("Counter / Integral")
    _ax2.set_xlabel("Production Run ID")
    _ax2.legend(loc="lower left", fontsize="small")
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Exporting Labeled Data for Modeling

    To give downstream modeling notebooks a consistent target set, we combine the cleaned dataset with canonical default detector flags (`5min` window, `z > 4.0`, `std_ratio > 1.5`) and derive three label columns:

    - `is_anomaly`: `True` when any of the seven anomaly detectors fire (`Equipment Failure` is excluded).
    - `fault_type`: mutually exclusive fault label mapping the detector combinations to the eight fault modes (plus `defective_rate_only` when `DefectiveRate (z)` triggers before either `FillWeight` detector crosses threshold, and `normal`).
    - `fault_category`: groups `fault_type` into `process_impacting`, `sensor_only`, or `normal`.

    The cell below writes `./data/master_wide_labeled.csv` only if the file does not already exist, and otherwise loads it from disk. Because labels come from trailing 5-minute rolling windows, expect 1 to 3 minutes of lag after an episode ends.
    """)
    return


@app.function
def classify_fault_labels(flags_df: pd.DataFrame) -> pd.DataFrame:
    """Map the seven boolean anomaly detectors to mutually exclusive fault_type and fault_category labels."""
    anomaly_cols = [c for c in flags_df.columns if c != "Equipment Failure"]
    is_anomaly = flags_df[anomaly_cols].any(axis=1)

    conditions = [
        flags_df["CompAir Leak"],
        flags_df["Power Ramp"],
        flags_df["Execute Micro-Stops"],
        flags_df["FillWeight (frozen)"],
        flags_df["FillWeight (mean z)"] & flags_df["DefectiveRate (z)"],
        flags_df["FillWeight (std ratio)"] & flags_df["DefectiveRate (z)"],
        flags_df["DefectiveRate (z)"],
        flags_df["FillWeight (std ratio)"],
        flags_df["FillWeight (mean z)"],
    ]
    choices = [
        "compair_leak",
        "power_ramp",
        "micro_stops",
        "fw_frozen",
        "fw_drift_defects",
        "fw_variance_defects",
        "defective_rate_only",
        "fw_spike_noise",
        "fw_offset_only",
    ]
    fault_type = pd.Series(
        np.select(conditions, choices, default="normal"), index=flags_df.index
    )

    sensor_only = {"fw_spike_noise", "fw_offset_only", "fw_frozen"}
    fault_category = np.where(
        fault_type == "normal",
        "normal",
        np.where(fault_type.isin(sensor_only), "sensor_only", "process_impacting"),
    )
    return pd.DataFrame(
        {
            "is_anomaly": is_anomaly.values,
            "fault_type": fault_type.values,
            "fault_category": fault_category,
        },
        index=flags_df.index,
    )


@app.function
def build_labeled_dataset(
    clean_df: pd.DataFrame, flags_df: pd.DataFrame
) -> pd.DataFrame:
    """Attach standardized detector flag columns and fault labels to clean_df."""
    rename_map = {
        "CompAir Leak": "flag_compair_leak",
        "Power Ramp": "flag_power_ramp",
        "Execute Micro-Stops": "flag_micro_stops",
        "FillWeight (mean z)": "flag_fw_mean",
        "FillWeight (std ratio)": "flag_fw_std",
        "FillWeight (frozen)": "flag_fw_frozen",
        "DefectiveRate (z)": "flag_defective_rate",
        "Equipment Failure": "flag_equipment_failure",
    }
    flag_block = flags_df.rename(columns=rename_map).reset_index(drop=True)
    label_block = classify_fault_labels(flags_df).reset_index(drop=True)
    return pd.concat([clean_df.reset_index(drop=True), flag_block, label_block], axis=1)


@app.function
def load_or_write_labeled_csv(
    path: Path, build_fn, overwrite: bool = False
) -> tuple[pd.DataFrame, str]:
    """Load an existing labeled CSV from disk, or build and save it if missing or overwrite=True."""
    if path.exists() and not overwrite:
        return pd.read_csv(path, parse_dates=["datetime"]), "loaded"
    labeled_df = build_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    labeled_df.to_csv(path, index=False)
    return labeled_df, "written"


@app.cell
def _():
    overwrite_csv_ui = mo.ui.run_button(label="Regenerate master_wide_labeled.csv")
    overwrite_csv_ui
    return (overwrite_csv_ui,)


@app.cell
def _(
    EQ_FAILURE_BIT,
    SENSOR_COLS,
    SPEED_COL,
    WS_STATE_COL,
    baseline_def_rate,
    baseline_df,
    clean_df,
    exec_any_df,
    exec_df,
    idle_df,
    overwrite_csv_ui,
):
    _out_path = Path("./data/master_wide_labeled.csv")

    def _build():
        _default_flags = compute_anomaly_flags(
            clean_df=clean_df,
            exec_df=exec_df,
            exec_any_df=exec_any_df,
            idle_df=idle_df,
            baseline_df=baseline_df,
            baseline_def_rate=baseline_def_rate,
            sensor_cols=SENSOR_COLS,
            speed_col=SPEED_COL,
            ws_state_col=WS_STATE_COL,
            eq_failure_bit=EQ_FAILURE_BIT,
            window="5min",
            z_thresh=4.0,
            std_ratio_thresh=1.5,
        )
        return build_labeled_dataset(clean_df, _default_flags)

    labeled_df, _action = load_or_write_labeled_csv(
        _out_path, _build, overwrite=overwrite_csv_ui.value
    )
    _dist = (
        labeled_df.groupby(["fault_category", "fault_type"])
        .size()
        .reset_index(name="rows")
        .assign(pct_rows=lambda d: (d["rows"] / len(labeled_df) * 100.0).round(2))
        .sort_values("rows", ascending=False)
        .reset_index(drop=True)
    )
    _verb = "Wrote" if _action == "written" else "Loaded existing"
    mo.vstack([
        mo.md(
            f"{_verb} `{_out_path}` (**{len(labeled_df):,}** rows, **{len(labeled_df.columns)}** columns)."
        ),
        _dist,
    ])
    return


if __name__ == "__main__":
    app.run()
